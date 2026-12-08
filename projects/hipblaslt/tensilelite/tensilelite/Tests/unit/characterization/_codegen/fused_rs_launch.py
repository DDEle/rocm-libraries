# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Executes the store-pass gate and epilogue handshake of an emitted gfx1250 FusedA2A=GemmRS kernel.

Every work-group of every rank runs, as wave 0 of the work-group, from the store-pass gate through its
handshake against one shared memory, after the emitted FusedRSWgRemap has given it its tile.  An SDMA
model executes the packets the work-groups put on their queues.  Tile runs every wave of one work-group
from the start of a store code tree to its handshake: the RECV wait, the receive-slot reduce and the D
stores, against modelled flags and receive buffers.  Loads and global_inv count on LOADcnt until an
s_wait_loadcnt retires them; reading or overwriting the destination of an outstanding load fails.  Not a
test module.
"""

import functools
import os
import pathlib
import re
import struct
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field

import pytest
import yaml

from config_harness import emit_kernels_from_config
from tensilelite.Components.SdmaPacketEmitter import (
    ATOMIC_PACKET_DWORDS, COPY_DW_DST, COPY_DW_RECT, COPY_DW_SRC, COPY_PACKET_DWORDS,
    SDMA_OP_ATOMIC, SDMA_OP_COPY_SUBWIN, SIGNAL_DW_ADDR)
from tensilelite.Components.SdmaRingEmitter import SDMA_QUEUE_SIZE
from tensilelite.Components.Signature import (
    FUSED_A2A_COUNTER1_OFFSET, FUSED_A2A_COUNTER2_OFFSET, FUSED_A2A_COUNTER3_OFFSET,
    FUSED_A2A_OUTBOUND_OFFSET, fusedA2AKernArgLayout)

ARCH = "gfx1250"
_COMM = os.path.normpath(os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, "common", "comm", "gfx1250"))

# Comments on the remap's own instructions.
REMAP_COMMENTS = {
    "FusedMyRank, FusedW", "counter_ptr", "wait FusedMyRank, FusedW and counter_ptr",
    "R = N0 / Cs (dispatch units per band)", "bands = N1 / Ck", "cy", "cx", "u = cy*R ...",
    "... + cx (cluster dispatch index)", "peer x", "peer y", "u = wg1*N0 ...", "... + wg0 (dispatch index)",
    "FusedRSDst = dst if PUSH else -1", "FusedAGSrc = -1 if local else source",
    "WorkGroup0 = m * Cs + peer x", "WorkGroup1 = band * Ck + peer y",
}
TOTAL_WGS = "FusedTotalWGs = NumWorkGroups0 * NumWorkGroups1 (counter3 election target)"
RANK_W = "FusedMyRank, FusedW"

GATE = "FusedRSDst < 0? (own segment)"
HANDSHAKE_START = "fused-RS: full exec before wave-0 election"
HANDSHAKE_END = "fused-RS: restore full exec after the handshake"
POLL = "fused-RS: poll flag[lane]"
SEND_POLL = "fused-RS: poll the outbound counter"
FLAG_CLEAR = "fused-RS: clear flag[lane]"
DRAIN_START = "fused-RS: W == 1?"
RECV_WAIT = "fused-RS RECV wait: own segment?"
RECV_WAIT_END = r"label_fusedRS_recv_wait_end\w*"
RECV_POLL = "fused-RS RECV: poll flag[lane]"
RECV_RELOAD = "fused-RS RECV: reload flag[lane] after global_inv"
RECV_LOAD = "fused-RS RECV: load slot src"

M32 = 0xFFFFFFFF
LANES = 32
PACKET_BYTES = 16
# (name, width) of the SGPRs the handshake reads on entry.
REMAPPED = ("WorkGroup0", "WorkGroup1", "FusedRSDst", "FusedTokenTiles", "FusedNShard", "FusedTotalWGs",
            "NumWorkGroups0", "NumWorkGroups1")
HANDSHAKE_SGPRS = (("WorkGroup0", 1), ("WorkGroup1", 1), ("FusedRSDst", 1), ("FusedTokenTiles", 1),
                   ("FusedNShard", 1), ("FusedTotalWGs", 1), ("KernArgAddress", 2), ("FusedCounterPtr", 2),
                   ("AddressD", 2), ("SizesFree", 2), ("StrideD1J", 1), ("FusedPeerGroupPtr", 1))
_SKIPPED = ("s_wait", "s_set_vgpr_msb", "s_nop", "s_sleep", "s_prefetch_inst", "s_barrier", "s_delay_alu")
_SPIN_LIMIT = 10000


def rs_config(tmp_path, cluster_dim, wait=0):
    with open(os.path.join(_COMM, "gemm_a2a.yaml")) as f:
        config = yaml.safe_load(f)
    problem_type, *groups = config["BenchmarkProblems"][0]
    group = groups[1 if cluster_dim else 0]
    config["BenchmarkProblems"][0] = [problem_type, group]
    problem_type.update(FusedA2A="GemmRS", UseBeta=False)
    forks = [p for p in group["ForkParameters"]
             if not {"ClusterDim", "ClusterAIDMapping"} & set(p)] + [{"FusedRSWait": [wait]}]
    if cluster_dim:
        forks += [{"ClusterDim": [list(cluster_dim)]}, {"ClusterAIDMapping": [-1]}]
    group["ForkParameters"] = forks
    group["BenchmarkFinalParameters"] = [{"ProblemSizes": [
        {"Exact": {"sizes": [4096, 2048, 1, 2048], "world": 2}}]}]
    path = pathlib.Path(tmp_path) / "fused_rs.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


@functools.lru_cache(maxsize=None)
def emit(cluster_dim=None, wait=0):
    """[(base, src, err)] of the GemmRS kernels with FusedRSWait=wait; cluster_dim is a tuple or None."""
    with tempfile.TemporaryDirectory() as tmp:
        return emit_kernels_from_config(rs_config(tmp, cluster_dim, wait), limit=8, arch=ARCH,
                                        cluster_dim=list(cluster_dim) if cluster_dim else None)


ENQUEUE_BEGIN = "fused-AG enqueue: begin"
ENQUEUE_END = "fused-AG enqueue: end"
ENQUEUE_SGPRS = ("WorkGroup0", "WorkGroup1", "FusedAGSrc", "FusedTokenTiles", "FusedNShard")
WAIT_BEGIN = "fused-AG wait: begin"
WAIT_END = "fused-AG wait: end"
EXIT_BEGIN = "fused-AG exit: begin"
EXIT_END = "fused-AG exit: end"
DRAIN_BEGIN = "fused-AG drain: begin"
DRAIN_END = "fused-AG drain: end"


def f32(b):
    return struct.unpack("<f", struct.pack("<I", b & M32))[0]


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f64(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def f64_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def bf16(b):
    """Round-to-nearest-even of the FP32 bit pattern b to BF16 bits."""
    return (b + 0x7FFF + (b >> 16 & 1)) >> 16 & 0xFFFF


def _split(line):
    code, _, comment = line.partition("//")
    return code.strip(), comment.strip()


def remap_window(lines):
    """(first, last) index into `lines`, (code, comment) pairs: the first remap instruction and the
    FusedTotalWGs latch after it."""
    idx = [i for i, (code, comment) in enumerate(lines) if code and comment in REMAP_COMMENTS | {TOTAL_WGS}]
    assert idx, "no fused-RS remap in the kernel"
    return idx[0], idx[-1]


class Kernel:
    """Parsed .s of one GemmRS kernel, or with gated=False of any fused kernel with a remap."""

    def __init__(self, src, cluster_dim, gated=True):
        self.src = src
        self.cs, self.ck = cluster_dim or (1, 1)
        self.mt0, self.mt1 = (int(x) for x in re.search(r"_MT(\d+)x(\d+)x", src).groups())
        self.lines = [_split(ln) for ln in src.splitlines()]
        self.sets = {}
        self.first_sets = {}
        for code, _c in self.lines:
            m = re.fullmatch(r"\.set (\w+), (.+)", code)
            if m:
                self.sets[m.group(1)] = m.group(2).strip()
                self.first_sets.setdefault(m.group(1), m.group(2).strip())
        self.labels = {}
        for i, (code, _c) in enumerate(self.lines):
            m = re.fullmatch(r"([\w.]+):", code)
            if m:
                self.labels[m.group(1)] = i
        self.gates = [i for i, (code, c) in enumerate(self.lines) if code and c == GATE]
        assert self.gates or not gated, "no GemmRS store-pass gate"
        self.waits = [i for i, (code, c) in enumerate(self.lines) if code and c == RECV_WAIT]
        self.waves = int(re.search(r"\.max_flat_workgroup_size:\s+(\d+)", src).group(1)) // LANES
        self.num_acc = self.mt0 * self.mt1 // (self.waves * LANES)
        # Store code trees: the line of each Summation_End label.
        self.trees = {c[:-1]: i for i, (c, _x) in enumerate(self.lines)
                      if re.fullmatch(r"label_Summation_End(_OptNLL|_\d+):", c)}
        self.remap = remap_window(self.lines)
        layout = fusedA2AKernArgLayout()
        rank_w = next(code for code, c in self.lines if c == "FusedMyRank, FusedW")
        self.fused_base = int(rank_w.split(",")[-1], 0) - layout["FusedMyRank"]
        self._decoded = {}

    def eval(self, expr):
        total = 0
        for sign, term in re.findall(r"([+-]?)\s*([\w]+)", expr):
            if term.isdigit():
                value = int(term)
            else:
                value = self.eval(self.first_sets[term] if self.sets[term] == "UNDEF" else self.sets[term])
            total += -value if sign == "-" else value
        return total

    def sreg(self, name):
        return self.eval(name)

    def window(self, begin, end):
        """(first, last) index into `lines` of the instructions commented `begin` and `end`."""
        first = next(i for i, (code, c) in enumerate(self.lines) if code and c == begin)
        last = next(i for i, (code, c) in enumerate(self.lines) if code and c.lstrip("/ ") == end)
        return first, last

    def wait_end(self, wait):
        """Line of the end label of the RECV wait at line `wait`."""
        return self.labels[next(m.group(0) for code, _c in self.lines[wait:]
                                for m in [re.fullmatch(RECV_WAIT_END + ":", code)] if m)[:-1]]

    def passes(self, gate):
        """(PUSH lines, RECV lines) of the two store passes behind the gate at line `gate`."""
        recv_label = self.lines[gate + 1][0].split()[1]
        assert self.lines[gate + 1][0].startswith("s_cbranch_scc1") and "fusedRS_hoist_recv" in recv_label
        recv = self.labels[recv_label]
        branch = self.lines[recv - 1][0].split()
        assert branch[0] == "s_branch" and "fusedRS_hoist_after" in branch[1], self.lines[recv - 1]
        after = self.labels[branch[1]]
        return self.lines[gate + 2:recv], self.lines[recv + 1:after]

    def decode(self, i):
        if i not in self._decoded:
            self._decoded[i] = self._decode(self.lines[i][0])
        return self._decoded[i]

    def _decode(self, code):
        if not code or code.startswith((".", "/*")) or code.endswith(":"):
            return None
        op, _, rest = code.partition(" ")
        if op == "s_wait_loadcnt":
            return op, [("imm", int(rest, 0))], {}
        if op.startswith(_SKIPPED) and not op.startswith("s_wait_loadcnt"):
            return None
        parts = [p.strip() for p in rest.split(",")] if rest else []
        mods = {}
        if op == "global_inv":
            parts, mods = [], dict(m.partition(":")[::2] for m in rest.split())
        if parts:
            last = parts[-1].split()
            parts[-1] = last[0]
            for m in last[1:]:
                k, _, v = m.partition(":")
                mods[k] = v
        return op, [self._operand(p) for p in parts], mods

    def _operand(self, tok):
        half = re.fullmatch(r"(v.+)\.([lh])", tok)
        if half:
            return self._operand(half.group(1)) + (half.group(2),)
        if tok in ("exec_lo", "vcc_lo", "off", "null"):
            return (tok,)
        m = re.fullmatch(r"([sv])(\d+)", tok)
        if m:
            return (m.group(1), int(m.group(2)), 1)
        m = re.fullmatch(r"([sv])\[([^\]:]+)(?::([^\]]+))?\]", tok)
        if m:
            # A VGPR above 255 is written as its number minus the s_set_vgpr_msb offset.
            unmsb = lambda e: re.sub(r"-(256|512|768)$", "", e) if m.group(1) == "v" else e
            lo = self.eval(unmsb(m.group(2)))
            hi = self.eval(unmsb(m.group(3))) if m.group(3) else lo
            return (m.group(1), lo, hi - lo + 1)
        if re.fullmatch(r"label_\S+", tok):
            return ("label", tok)
        return ("imm", int(tok, 0) & M32)


class Hang(Exception):
    pass


_VALU_U32 = {
    "v_lshrrev_b32": lambda a, b: b >> (a & 31),
    "v_and_b32": lambda a, b: a & b,
    "v_add_lshl_u32": lambda a, b, c: (a + b) << (c & 31) & M32,
    "v_mul_lo_u32": lambda a, b: a * b & M32,
    "v_sub_nc_u32": lambda a, b: a - b & M32,
    "v_mul_u32_u24": lambda a, b: (a & 0xFFFFFF) * (b & 0xFFFFFF) & M32,
    "v_mul_hi_u32": lambda a, b: a * b >> 32,
}
_VALU_F32 = {
    "v_mul_f32": lambda a, b: f32_bits(f32(a) * f32(b)),
    "v_add_f32": lambda a, b: f32_bits(f32(a) + f32(b)),
    "v_cvt_f32_bf16": lambda a: a << 16,
    "v_cvt_pk_bf16_f32": lambda a, b: bf16(a) | bf16(b) << 16,
}


@dataclass
class Launch:
    copies: list = field(default_factory=list)          # (rank, queue, fields)
    # (rank, queue) -> [("COPY", fields) | ("ATOMIC", addr, addend)]
    queues: dict = field(default_factory=lambda: defaultdict(list))
    incs: list = field(default_factory=list)            # (rank, addr, limit)
    polls: list = field(default_factory=list)           # (rank, comment, exec)
    inbound: dict = field(default_factory=dict)         # rank -> its flag slots when its DRAIN clears them
    drains: list = field(default_factory=list)          # rank
    passes: list = field(default_factory=list)          # (rank, wg, "PUSH"|"RECV")
    events: list = field(default_factory=list)          # (wave, "inv")
    stores: list = field(default_factory=list)          # (rank, addr, value) of every global store
    log: list = field(default_factory=list)             # ("ready", rank, wg) | ("drain", rank, None)
    inv_pending: int = 0
    inv_done: int = 0


class World:
    """The memory of W ranks and their SDMA queues."""

    def __init__(self, kernel, world, r_units, seg_bands, drain, ag_k=0):
        self.k, self.w, self.drain, self.ag_k = kernel, world, drain, ag_k
        self.n0, self.n1 = r_units * kernel.cs, world * seg_bands * kernel.ck
        self.m, self.n = self.n0 * kernel.mt0, self.n1 * kernel.mt1
        self.seg_bands, self.seg_n = seg_bands, self.n // world
        self.mem = {}
        self.polled = []
        self.read = {}
        self._wgs = {}
        self._starts = defaultdict(list)
        layout = fusedA2AKernArgLayout()
        for r in range(world):
            for slot in range(2):
                ka = self.kernarg(r, slot) + kernel.fused_base
                for j in range(world):
                    for name, addr in (("flagPtr", self.flags(j, slot)),
                                       ("bufPtr", self.b(j, slot) if ag_k and j != r else self.recv(j, slot)),
                                       ("queueBuf", self.queue(r, j)), ("rptr", self.rptr(r, j)),
                                       ("wptr", self.rptr(r, j) + 8), ("doorbell", self.rptr(r, j) + 16)):
                        self.store64(ka + layout["peer_%d_%s" % (j, name)], addr)
                    self.read[(r, j)] = 0
                self.store64(ka + layout["counter_ptr"], self.counters(r, 0 if ag_k else slot))
                for name, value in (("FusedMyRank", r), ("FusedW", world), ("FusedDrain", drain),
                                    ("FusedAM", self.m), ("FusedNumCu", 256)):
                    self.mem[ka + layout[name]] = value

    # Rotating slot `s` (kernarg, D, receive buffer, counters) and flag channel `s`; launch n uses n % 2.
    kernarg = staticmethod(lambda r, s=0: 0x10_0000_0000 + r * 0x1_0000_0000 + s * 0x1000_0000)
    d = staticmethod(lambda r, s=0: 0x20_0000_0000 + r * 0x1_0000_0000 + s * 0x8000_0000)
    b = staticmethod(lambda r, s=0: 0x80_0000_0000 + r * 0x1_0000_0000 + s * 0x8000_0000)
    recv = staticmethod(lambda r, s=0: 0x30_0000_0000 + r * 0x1_0000_0000 + s * 0x8000_0000)
    flags = staticmethod(lambda r, s=0: 0x40_0000_0000 + r * 0x1_0000 + s * 0x1000)
    counters = staticmethod(lambda r, s=0: 0x50_0000_0000 + r * 0x10_0000 + s * 0x8_0000)
    queue = staticmethod(lambda r, j: 0x60_0000_0000 + (r * 8 + j) * 0x100_0000)
    rptr = staticmethod(lambda r, j: 0x70_0000_0000 + (r * 8 + j) * 0x100)

    def load64(self, a):
        return self.mem.get(a, 0) | self.mem.get(a + 4, 0) << 32

    def store64(self, a, v):
        self.mem[a], self.mem[a + 4] = v & M32, v >> 32

    def pump(self, launch):
        """The SDMA engines execute every packet up to their queue's wptr."""
        for (r, j), done in list(self.read.items()):
            wptr = self.load64(self.rptr(r, j) + 8)
            while done < wptr:
                at = self.queue(r, j) + done % SDMA_QUEUE_SIZE
                dw = [self.mem.get(at + 4 * i, 0) for i in range(COPY_PACKET_DWORDS)]
                op = dw[0] & 0xFF
                size = {SDMA_OP_COPY_SUBWIN: COPY_PACKET_DWORDS, SDMA_OP_ATOMIC: ATOMIC_PACKET_DWORDS}.get(op, 1) * 4
                assert done % SDMA_QUEUE_SIZE + size <= SDMA_QUEUE_SIZE, f"queue {(r, j)}: packet across the ring end"
                if op == 0:
                    done += 4
                elif op == SDMA_OP_COPY_SUBWIN:
                    fields = dict(
                        src=dw[COPY_DW_SRC] | dw[COPY_DW_SRC + 1] << 32,
                        dst=dw[COPY_DW_DST] | dw[COPY_DW_DST + 1] << 32,
                        src_pitch=(dw[4] >> 16) + 1, src_slice=dw[5] + 1,
                        dst_pitch=(dw[9] >> 16) + 1, dst_slice=dw[10] + 1,
                        rect_x=(dw[COPY_DW_RECT] & 0xFFFF) + 1, rect_y=(dw[COPY_DW_RECT] >> 16) + 1)
                    launch.copies.append((r, j, fields))
                    launch.queues[(r, j)].append(("COPY", fields))
                    launch.log.append(("copy", r, (self._launch_of(r, j, done), fields["dst"])))
                    done += 4 * COPY_PACKET_DWORDS
                elif op == SDMA_OP_ATOMIC:
                    addr = dw[SIGNAL_DW_ADDR] | dw[SIGNAL_DW_ADDR + 1] << 32
                    self.mem[addr] = (self.mem.get(addr, 0) + dw[3]) & M32
                    launch.queues[(r, j)].append(("ATOMIC", addr, dw[3]))
                    launch.log.append(("atomic", r, (self._launch_of(r, j, done), addr)))
                    done += 4 * ATOMIC_PACKET_DWORDS
                else:
                    pytest.fail(f"queue {(r, j)}: unknown SDMA packet {dw[0]:#x}")
            self.read[(r, j)] = done
            self.store64(self.rptr(r, j), done)

    def _launch_of(self, r, j, pos):
        """The launch of rank r that queued the packet at byte `pos` of its queue to j, under launch_streams."""
        return max((n for start, n in self._starts[(r, j)] if start <= pos), default=None)

    def remap(self, rank, wg0, wg1, names=REMAPPED):
        """{"s[sgpr<name>]": value} for every name in `names` after the remap of work-group (wg0, wg1), run
        on lane 0 only."""
        k = self.k
        s = {}
        for name, value in (("NumWorkGroups0", self.n0), ("NumWorkGroups1", self.n1), ("WorkGroup0", wg0),
                            ("WorkGroup1", wg1)):
            s[k.sreg("sgpr" + name)] = value
        ka = self.kernarg(rank)
        s[k.sreg("sgprKernArgAddress")], s[k.sreg("sgprKernArgAddress") + 1] = ka & M32, ka >> 32
        st = dict(s=s, v={}, scc=None, exec=M32, vcc=0, wave=0, pending=[], busy={}, lanes=1)
        first, last = k.remap
        for pc in range(first, last + 1):
            assert self._step(None, rank, st, pc) == pc + 1, f"line {pc}: branch inside the remap"
        return {"s[sgpr%s]" % name: s[k.sreg("sgpr" + name)] for name in names}

    def run_window(self, launch, rank, reg, window, seed=None, states=None, limit=_SPIN_LIMIT, slot=0):
        """Every wave of one work-group of `rank` on launch slot `slot`, one after another, from line
        window[0] to window[1] of the AGGemm kernel, from the remap's registers `reg`; the executed
        opcodes.  seed(wave, s, v) adds registers; states collects the final state of each wave.  Fails
        unless EXEC is full on reaching the last line."""
        k = self.k
        ops = []
        for wave in range(k.waves):
            s = {k.sreg("sgpr" + name): reg["s[sgpr%s]" % name] for name in ENQUEUE_SGPRS}
            s[k.sreg("sgprSizeJ")], s[k.sreg("sgprStrideB1J")] = self.n, self.ag_k
            s[k.sreg("sgprNumWorkGroups0")], s[k.sreg("sgprNumWorkGroups1")] = self.n0, self.n1
            for name, value in (("KernArgAddress", self.kernarg(rank, slot)),
                                ("FusedCounterPtr", self.counters(rank)), ("AddressB", self.b(rank, slot))):
                s[k.sreg("sgpr" + name)], s[k.sreg("sgpr" + name) + 1] = value & M32, value >> 32
            v = {k.sreg("vgprSerial"): [wave * LANES + i for i in range(LANES)]}
            if seed:
                seed(wave, s, v)
            st = dict(s=s, v=v, scc=None, exec=M32, vcc=0, wave=wave, pending=[], busy={})
            for _ in self.walk(launch, rank, st, window, limit, ops):
                pass
            if states is not None:
                states.append(st)
        return ops

    def walk(self, launch, rank, st, window, limit, ops):
        """Generator: one wave from line window[0] to window[1], yielding on every taken backward branch."""
        k = self.k
        pc, steps = window[0], 0
        while True:
            steps += 1
            if steps > limit:
                raise Hang(f"rank {rank} wave {st['wave']}: {steps} instructions")
            ins = k.decode(pc)
            if ins:
                ops.append(ins[0])
            if pc == window[1]:
                assert st["exec"] == M32, f"rank {rank} wave {st['wave']}: EXEC {st['exec']:#x} at the exit"
                return
            nxt = self._step(launch, rank, st, pc)
            if nxt <= pc:
                yield
            pc = nxt

    def exit_wg(self, launch, rank, reg, slot):
        """Generator: every wave of one work-group through the exit tally, then through the drain wait,
        yielding once in between and on every spin; returns the AGDrainMask of each wave after the tally."""
        k = self.k
        states = []
        self.run_window(launch, rank, reg, k.window(EXIT_BEGIN, EXIT_END), states=states, slot=slot)
        yield
        drain, masks = k.window(DRAIN_BEGIN, DRAIN_END), []
        for st in states:
            masks.append(st["s"][k.sreg("sgprAGDrainMask")])
            yield from self.walk(launch, rank, st, drain, _SPIN_LIMIT * 50, [])
        return masks

    def work_groups(self, rank):
        """[(u, wg0, wg1, registers after the remap)] in dispatch order."""
        if rank not in self._wgs:
            k = self.k
            out = []
            for wg1 in range(self.n1):
                for wg0 in range(self.n0):
                    u = wg0 // k.cs + (self.n0 // k.cs) * (wg1 // k.ck)
                    out.append((u, wg0, wg1, self.remap(rank, wg0, wg1)))
            self._wgs[rank] = sorted(out, key=lambda t: t[:3])
        return list(self._wgs[rank])

    def run_wg(self, launch, rank, reg, gate, wait=None, slot=0):
        """Generator: wave 0 of one work-group from the gate to the end of its handshake; yields on
        every taken backward branch.  With `wait` (line of a RECV wait), from the start of its store code
        tree to the end of the wait, then from the gate."""
        k = self.k
        s = {}
        for name in ("WorkGroup0", "WorkGroup1", "FusedRSDst", "FusedTokenTiles", "FusedNShard",
                     "FusedTotalWGs"):
            s[k.sreg("sgpr" + name)] = reg["s[sgpr%s]" % name]
        for name, value in (("KernArgAddress", self.kernarg(rank, slot)),
                            ("FusedCounterPtr", self.counters(rank, slot)), ("AddressD", self.d(rank, slot))):
            s[k.sreg("sgpr" + name)], s[k.sreg("sgpr" + name) + 1] = value & M32, value >> 32
        s[k.sreg("sgprSizesFree+0")] = self.m
        s[k.sreg("sgprSizesFree+1")] = self.n
        s[k.sreg("sgprStrideD1J")] = self.m
        s[k.sreg("sgprFusedPeerGroupPtr")] = 0
        if wait is not None:
            s.update(self._store_sgprs(rank, reg, 0, 1.0, slot))
        v = {k.sreg("vgprSerial"): list(range(LANES))}
        st = dict(s=s, v=v, scc=None, exec=M32, vcc=0, wave=0, pending=[], busy={})

        pc = gate if wait is None else max(t for t in k.trees.values() if t < wait)
        wait_end = None if wait is None else k.wait_end(wait)
        wg = (reg["s[sgprWorkGroup0]"], reg["s[sgprWorkGroup1]"])
        recv_label = k.lines[gate + 1][0].split()[1]
        steps = 0
        started = False
        while True:
            if pc == wait_end:
                launch.log.append(("ready", rank, wg))
                pc = gate
            code, comment = k.lines[pc]
            if not started and comment == HANDSHAKE_START:
                started = True
                launch.passes.append((rank, wg, "RECV" if pc > k.labels[recv_label] else "PUSH"))
            if not started and pc > gate + 1:
                pc += 1
                continue
            steps += 1
            if steps > _SPIN_LIMIT * 50:
                raise Hang(f"rank {rank}: {steps} instructions")
            if comment in (POLL, SEND_POLL):
                launch.polls.append((rank, comment, st["exec"]))
            if comment == DRAIN_START and started:
                launch.drains.append(rank)
                launch.log.append(("drain", rank, None))
            if comment == FLAG_CLEAR:
                launch.inbound[rank] = [self.mem.get(self.flags(rank, slot) + 4 * j, 0) for j in range(self.w)]
            nxt = self._step(launch, rank, st, pc)
            if comment == HANDSHAKE_END:
                return
            if nxt <= pc:
                yield rank, pc, k.lines[pc][0]
            pc = nxt

    def _step(self, launch, rank, st, pc):
        k = self.k
        ins = k.decode(pc)
        if ins is None:
            return pc + 1
        op, a, mods = ins
        s, v, busy = st["s"], st["v"], st["busy"]

        def rd(o, lane=0, i=0):
            kind = o[0]
            if kind == "imm":
                return o[1]
            if kind == "s":
                assert o[1] + i in s, f"line {pc} {k.lines[pc][0]!r} reads unset s{o[1] + i}"
                return s[o[1] + i]
            if kind == "v":
                assert not busy.get(o[1] + i), f"line {pc} {k.lines[pc][0]!r} reads v{o[1] + i} before its load"
                val = v.get(o[1] + i, [None] * LANES)[lane]
                assert val is not None, f"line {pc} {k.lines[pc][0]!r} reads unset v{o[1] + i} lane {lane}"
                return val >> 16 if o[3:] == ("h",) else val & 0xFFFF if o[3:] == ("l",) else val
            if kind == "exec_lo":
                return st["exec"]
            if kind == "vcc_lo":
                return st["vcc"]
            pytest.fail(f"line {pc}: cannot read {o}")

        def rd64(o):
            return rd(o) | rd(o, i=1) << 32

        def ws(o, val, i=0):
            if o[0] == "exec_lo":
                st["exec"] = val & M32
            else:
                assert o[0] == "s", (pc, o)
                s[o[1] + i] = val & M32

        def ws64(o, val):
            ws(o, val), ws(o, val >> 32, 1)

        def rd64v(o, lane):
            return rd(o, lane) | rd(o, lane, 1) << 32

        def wv64(o, lane, val):
            wv(o, lane, val), wv(o, lane, val >> 32, 1)

        def wv(o, lane, val, i=0):
            assert o[1] + i != k.sreg("vgprSerial"), f"line {pc} writes Serial"
            assert loading or not busy.get(o[1] + i), f"line {pc} {k.lines[pc][0]!r} overwrites pending v{o[1] + i}"
            v.setdefault(o[1] + i, [None] * LANES)[lane] = val & M32

        lanes = [i for i in range(st.get("lanes", LANES)) if st["exec"] >> i & 1]
        label = lambda o: k.labels[o[1]]
        loading = op.startswith(("buffer_load", "global_load", "global_atomic"))

        if op == "s_branch":
            return label(a[0])
        if op in ("s_cbranch_scc0", "s_cbranch_scc1"):
            assert st["scc"] is not None, f"line {pc} reads SCC before any write"
            return label(a[0]) if st["scc"] == (op[-1] == "1") else pc + 1
        if op in ("s_cbranch_vccnz", "s_cbranch_vccz"):
            return label(a[0]) if (st["vcc"] != 0) == (op == "s_cbranch_vccnz") else pc + 1
        if op == "s_mov_b32":
            ws(a[0], rd(a[1]))
        elif op == "s_mov_b64":
            ws64(a[0], rd64(a[1]))
        elif op in ("s_add_u32", "s_addc_u32"):
            r = rd(a[1]) + rd(a[2]) + (st["scc"] if op == "s_addc_u32" else 0)
            ws(a[0], r)
            st["scc"] = int(r > M32)
        elif op in ("s_sub_u32", "s_subb_u32"):
            x, b = rd(a[1]), rd(a[2]) + (st["scc"] if op == "s_subb_u32" else 0)
            ws(a[0], x - b)
            st["scc"] = int(b > x)
        elif op == "s_mul_i32":
            ws(a[0], rd(a[1]) * rd(a[2]))
        elif op == "s_max_u32":
            x, y = rd(a[1]), rd(a[2])
            ws(a[0], max(x, y))
            st["scc"] = int(x > y)
        elif op == "s_mul_hi_u32":
            ws(a[0], rd(a[1]) * rd(a[2]) >> 32)
        elif op in ("s_lshl_b32", "s_lshr_b32", "s_and_b32", "s_andn2_b32", "s_or_b32"):
            x, y = rd(a[1]), rd(a[2])
            r = {"s_lshl_b32": lambda: x << (y & 31), "s_lshr_b32": lambda: x >> (y & 31),
                 "s_and_b32": lambda: x & y, "s_andn2_b32": lambda: x & ~y & M32,
                 "s_or_b32": lambda: x | y}[op]() & M32
            ws(a[0], r)
            st["scc"] = int(r != 0)
        elif op == "s_lshl_b64":
            r = rd64(a[1]) << (rd(a[2]) & 63) & (2 ** 64 - 1)
            ws64(a[0], r)
            st["scc"] = int(r != 0)
        elif op == "s_add_u64":
            ws64(a[0], rd64(a[1]) + rd64(a[2]) & (2 ** 64 - 1))
        elif op == "s_bfm_b32":
            ws(a[0], ((1 << (rd(a[1]) & 31)) - 1) << (rd(a[2]) & 31))
        elif op in ("s_cmp_eq_u32", "s_cmp_lg_u32", "s_cmp_lt_u32", "s_cmp_le_u32", "s_cmp_ge_u32",
                    "s_cmp_gt_u32"):
            x, y = rd(a[0]), rd(a[1])
            st["scc"] = int({"eq": x == y, "lg": x != y, "lt": x < y, "le": x <= y, "ge": x >= y,
                             "gt": x > y}[op[6:8]])
        elif op == "s_cmp_lt_i32":
            sx = lambda x: x - (1 << 32) if x >> 31 else x
            st["scc"] = int(sx(rd(a[0])) < sx(rd(a[1])))
        elif op == "s_cmp_eq_u64":
            st["scc"] = int(rd64(a[0]) == rd64(a[1]))
        elif op == "s_bitcmp1_b32":
            st["scc"] = rd(a[0]) >> (rd(a[1]) & 31) & 1
        elif op == "s_cselect_b32":
            assert st["scc"] is not None, f"line {pc} reads SCC before any write"
            ws(a[0], rd(a[1]) if st["scc"] else rd(a[2]))
        elif op in ("s_load_b32", "s_load_b64", "s_load_b128"):
            addr = rd64(a[1]) + rd(a[2]) + int(mods.get("offset", "0"), 0)
            for i in range(a[0][2]):
                ws(a[0], self.mem.get(addr + 4 * i, 0), i)
        elif op == "v_readfirstlane_b32":
            ws(a[0], rd(a[1], lanes[0] if lanes else 0))
        elif op in ("v_cmp_ne_u32", "v_cmp_ge_u32", "v_cmp_gt_u32", "v_cmp_eq_u32"):
            cmp = {"v_cmp_ne_u32": lambda x, y: x != y, "v_cmp_ge_u32": lambda x, y: x >= y,
                   "v_cmp_gt_u32": lambda x, y: x > y, "v_cmp_eq_u32": lambda x, y: x == y}[op]
            mask = sum(1 << i for i in lanes if cmp(rd(a[1], i), rd(a[2], i)))
            if a[0][0] == "vcc_lo":
                st["vcc"] = mask
            else:
                ws(a[0], mask)
        elif op == "v_add_nc_u64":
            for i in lanes:
                wv64(a[0], i, rd64v(a[1], i) + rd64(a[2]) & (2 ** 64 - 1))
        elif op == "v_lshlrev_b64":
            for i in lanes:
                wv64(a[0], i, rd64v(a[2], i) << (rd(a[1], i) & 63))
        elif op == "s_min_u32":
            x, y = rd(a[1]), rd(a[2])
            ws(a[0], min(x, y))
            st["scc"] = int(x < y)
        elif op == "v_cvt_f64_u32":
            for i in lanes:
                wv64(a[0], i, f64_bits(float(rd(a[1], i))))
        elif op == "v_rcp_f64":
            for i in lanes:
                wv64(a[0], i, f64_bits(1.0 / f64(rd64v(a[1], i))))
        elif op == "v_mul_f64":
            for i in lanes:
                wv64(a[0], i, f64_bits(f64(rd64v(a[1], i)) * f64(rd64v(a[2], i))))
        elif op == "v_cvt_u32_f64":
            for i in lanes:
                wv(a[0], i, min(max(int(f64(rd64v(a[1], i))), 0), M32))
        elif op in _VALU_U32:
            for i in lanes:
                wv(a[0], i, _VALU_U32[op](*(rd(o, i) for o in a[1:])))
        elif op in ("v_mov_b32", "v_add_nc_u32", "v_lshlrev_b32", "v_lshl_or_b32", "v_add_co_u32",
                    "v_add_co_ci_u32"):
            vcc = 0
            for i in lanes:
                if op == "v_mov_b32":
                    r = rd(a[1], i)
                elif op == "v_add_nc_u32":
                    r = rd(a[1], i) + rd(a[2], i)
                elif op == "v_lshlrev_b32":
                    r = rd(a[2], i) << (rd(a[1], i) & 31)
                elif op == "v_lshl_or_b32":
                    r = (rd(a[1], i) << (rd(a[2], i) & 31)) | rd(a[3], i)
                else:
                    r = rd(a[2], i) + rd(a[3], i) + (st["vcc"] >> i & 1 if op == "v_add_co_ci_u32" else 0)
                    vcc |= int(r > M32) << i
                wv(a[0], i, r)
            if op in ("v_add_co_u32", "v_add_co_ci_u32"):
                st["vcc"] = vcc
        elif op == "v_swap_b32":
            for i in lanes:
                x, y = rd(a[0], i), rd(a[1], i)
                wv(a[0], i, y)
                wv(a[1], i, x)
        elif op in _VALU_F32:
            for i in lanes:
                wv(a[0], i, _VALU_F32[op](*(rd(o, i) for o in a[1:])))
        elif op == "s_wait_loadcnt":
            while len(st["pending"]) > a[0][1]:
                regs = st["pending"].pop(0)
                if regs is None:
                    launch.inv_pending -= 1
                    launch.inv_done += 1
                for r in regs or ():
                    busy[r] -= 1
        elif op == "global_inv":
            assert mods.get("scope") == "SCOPE_SYS", f"line {pc}: {k.lines[pc][0]!r}"
            launch.events.append((st["wave"], "inv"))
            launch.inv_pending += 1
            st["pending"].append(None)
        elif op.startswith("buffer_"):
            self._buffer(launch, st, op, a, mods, lanes, rd, wv)
        elif op.startswith("global_"):
            self._global(launch, rank, st, op, a, mods, lanes, rd, wv)
        else:
            pytest.fail(f"line {pc}: instruction not modelled: {k.lines[pc][0]!r}")
        if loading:
            regs = range(a[0][1], a[0][1] + a[0][2])
            st["pending"].append(regs)
            for r in regs:
                busy[r] = busy.get(r, 0) + 1
        return pc + 1

    def _global(self, launch, rank, st, op, a, mods, lanes, rd, wv):
        store = op.startswith("global_store")
        vaddr, saddr = (a[0], a[2]) if store else (a[1], a[3] if op.startswith("global_atomic") else a[2])
        off = int(mods.get("offset", "0"), 0)
        for i in lanes:
            if saddr[0] == "off":
                addr = rd(vaddr, i) | rd(vaddr, i, 1) << 32
            else:
                addr = (rd(saddr) | rd(saddr, 0, 1) << 32) + rd(vaddr, i)
            addr += off
            if store:
                for d in range(a[1][2]):
                    self.mem[addr + 4 * d] = rd(a[1], i, d)
                    launch.stores.append((rank, addr + 4 * d, self.mem[addr + 4 * d]))
            elif op == "global_load_b32":
                if mods.get("scope") == "SCOPE_SYS":
                    self.polled.append(addr)
                wv(a[0], i, self.mem.get(addr, 0))
            elif op == "global_atomic_inc_u32":
                old, limit = self.mem.get(addr, 0), rd(a[2], i)
                self.mem[addr] = 0 if old >= limit else old + 1
                launch.incs.append((rank, addr, limit))
                wv(a[0], i, old)
            elif op in ("global_atomic_max_u64", "global_atomic_cmpswap_b64"):
                old = self.load64(addr)
                data = rd(a[2], i) | rd(a[2], i, 1) << 32
                if op == "global_atomic_max_u64":
                    self.store64(addr, max(old, data))
                elif old == (rd(a[2], i, 2) | rd(a[2], i, 3) << 32):
                    self.store64(addr, data)
                wv(a[0], i, old & M32)
                wv(a[0], i, old >> 32, 1)
            else:
                pytest.fail(f"global instruction not modelled: {op}")

    def _buffer(self, tile, st, op, a, mods, lanes, rd, wv):
        assert "offen" in mods and a[3][0] == "null", f"buffer access form not modelled: {op} {a} {mods}"
        nbytes = {"b32": 4, "b64": 8, "b128": 16}[op.rsplit("_", 1)[1]]
        words = [rd(a[2], 0, i) for i in range(4)]
        base = words[0] | (words[1] & 0x1FFFFFF) << 32
        records = (words[1] >> 25 | words[2] << 7) & M32
        for i in lanes:
            off = rd(a[1], i) + int(mods.get("offset", "0"), 0)
            if off + nbytes > records:
                tile.oob.append((st["wave"], op, off))
                continue
            for d in range(nbytes // 4):
                addr = base + off + 4 * d
                if op.startswith("buffer_store"):
                    self.mem[addr] = rd(a[0], i, d)
                    tile.stores.append((st["wave"], addr))
                else:
                    wv(a[0], i, tile.read32(addr), d)

    def _store_sgprs(self, rank, reg, wave, alpha, slot=0):
        """{SGPR: value} on entry to a store code tree."""
        k = self.k
        s = {}
        for name in ("WorkGroup0", "WorkGroup1", "FusedRSDst", "FusedTokenTiles", "FusedNShard",
                     "FusedTotalWGs", "NumWorkGroups0", "NumWorkGroups1"):
            s[k.sreg("sgpr" + name)] = reg["s[sgpr%s]" % name]
        srd = self.d(rank, slot) + reg["s[sgprWorkGroup1]"] * k.mt1 * self.m * 2
        oob = int(k.sets["BufferOOB"], 0)
        for name, value in (("KernArgAddress", self.kernarg(rank, slot)),
                            ("FusedCounterPtr", self.counters(rank, slot)), ("AddressD", self.d(rank, slot)),
                            ("SrdD", srd & M32 | ((srd >> 32 & 0x1FFFFFF) | (oob & 127) << 25) << 32),
                            ("SrdD+2", oob >> 7 | int(k.sets["Srd127_96"], 0) << 32)):
            s[k.sreg("sgpr" + name)], s[k.sreg("sgpr" + name) + 1] = value & M32, value >> 32
        for name, value in (("SizesFree+0", self.m), ("SizesFree+1", self.n), ("StrideD1J", self.m),
                            ("StrideC1J", self.m), ("GSU", 1), ("Alpha", f32_bits(alpha)),
                            ("FusedPeerGroupPtr", 0)):
            s[k.sreg("sgpr" + name)] = value
        if k.sets.get("sgprWaveIdx", "UNDEF") != "UNDEF":
            s[k.sreg("sgprWaveIdx")] = wave
        return s

    def run_wave(self, tile, rank, reg, wave, start):
        """Generator: wave `wave` of one work-group from line `start` until it enters a handshake (returns
        "RECV") or the store-pass gate selects the PUSH pass (returns "PUSH"); yields "barrier" at every
        s_barrier_wait and "spin" on every taken backward branch."""
        k = self.k
        s = self._store_sgprs(rank, reg, wave, tile.alpha)
        v = {k.sreg("vgprSerial"): [wave * LANES + i for i in range(LANES)]}
        valu_c = k.sreg("vgprValuC")
        for r in range(k.num_acc):
            v[valu_c + r] = [f32_bits(tile.acc(wave, r, i)) for i in range(LANES)]
        st = dict(s=s, v=v, scc=None, exec=M32, vcc=0, wave=wave, pending=[], busy={})
        gate_branches = {g + 1 for g in k.gates}
        pc, steps = start, 0
        while True:
            code, comment = k.lines[pc]
            if comment == HANDSHAKE_START:
                return "RECV"
            if code.startswith("s_barrier_wait"):
                tile.events.append((wave, "barrier"))
                yield "barrier"
                pc += 1
                continue
            steps += 1
            if steps > _SPIN_LIMIT * 50:
                raise Hang(f"wave {wave}: {steps} instructions")
            if comment == RECV_POLL:
                tile.events.append((wave, "poll"))
            nxt = self._step(tile, rank, st, pc)
            if pc in gate_branches and nxt == pc + 1:
                return "PUSH"
            if nxt <= pc:
                yield "spin"
            pc = nxt

    def tile(self, rank, reg, start, acc, alpha, recv_value):
        return Tile(self, rank, reg, start, acc, alpha, recv_value)

    def launch(self, last="recv", gate=None):
        """One launch on every rank; `last` picks the final work-group of each rank: the last RECV
        unit, or the last PUSH unit."""
        k = self.k
        gate = k.gates[0] if gate is None else gate
        launch = Launch()
        finals = []
        for rank in range(self.w):
            wgs = self.work_groups(rank)
            if last == "push":
                push = [t for t in wgs if t[3]["s[sgprFusedRSDst]"] != M32]
                wgs.remove(push[-1])
                wgs.append(push[-1])
            for _u, _w0, _w1, reg in wgs[:-1]:
                self._finish([self.run_wg(launch, rank, reg, gate)], launch)
            finals.append(self.run_wg(launch, rank, wgs[-1][3], gate))
        self._finish(finals, launch)
        self.pump(launch)
        return launch

    def launch_all(self, order, gate=None):
        """One launch on every rank with every work-group live at once, each from the RECV wait of the
        store tree of `gate`, scheduled round-robin in `order`: [(rank, index in dispatch order)]."""
        k = self.k
        gate = k.gates[0] if gate is None else gate
        wait = max(i for i in k.waits if i < gate)
        regs = {(r, i): t[3] for r in range(self.w) for i, t in enumerate(self.work_groups(r))}
        assert sorted(order) == sorted(regs), order
        launch = Launch()
        self._finish([self.run_wg(launch, r, regs[(r, i)], gate, wait) for r, i in order], launch)
        self.pump(launch)
        return launch

    def launch_streams(self, launches, periods, gate=None):
        """`launches` launches in a row on every rank, launch n on slot and channel n % 2.  A rank starts
        launch n + 1 when its launch n has ended; within a launch every work-group is live at once (from
        the RECV wait of the store tree of `gate`, if the kernel has one).  Rank r takes a scheduling turn
        every periods[r] rounds.  launch.log gets ("start" | "end", rank, n) as well."""
        k = self.k
        gate = k.gates[0] if gate is None else gate
        waits = [i for i in k.waits if i < gate]
        wait = max(waits) if waits else None
        launch = Launch()

        def stream(rank):
            for n in range(launches):
                for j in range(self.w):
                    self._starts[(rank, j)].append((self.load64(self.rptr(rank, j) + 8), n))
                launch.log.append(("start", rank, n))
                live = [self.run_wg(launch, rank, t[3], gate, wait, n % 2) for t in self.work_groups(rank)]
                while live:
                    for g in list(live):
                        try:
                            next(g)
                        except StopIteration:
                            live.remove(g)
                    yield
                launch.log.append(("end", rank, n))

        live, rounds = {r: stream(r) for r in range(self.w)}, 0
        while live:
            rounds += 1
            if rounds > _SPIN_LIMIT * max(periods):
                raise Hang(f"ranks {sorted(live)} still running")
            for r, g in list(live.items()):
                if rounds % periods[r] == 0:
                    try:
                        next(g)
                    except StopIteration:
                        del live[r]
            self.pump(launch)
        return launch

    def _finish(self, gens, launch):
        live, rounds, at = list(gens), 0, {}
        while live:
            rounds += 1
            if rounds > _SPIN_LIMIT:
                raise Hang(f"work-groups still spinning at {list(at.values())}")
            for g in list(live):
                try:
                    at[id(g)] = next(g)
                except StopIteration:
                    live.remove(g)
                    at.pop(id(g), None)
            self.pump(launch)

    def counter_addrs(self, rank, slot=0):
        base = self.counters(rank, slot)
        return (base + FUSED_A2A_COUNTER1_OFFSET, base + FUSED_A2A_COUNTER2_OFFSET,
                base + FUSED_A2A_COUNTER3_OFFSET)

    def outbound(self, rank, slot=0):
        return self.flags(rank, slot) + FUSED_A2A_OUTBOUND_OFFSET


class Tile:
    """Every wave of one work-group of `rank`, from line `start` of the kernel, against `world`'s memory.
    acc(wave, register, lane) is the FP32 accumulator value; the receive buffer of `rank` reads as
    recv_value(src, m, n) in the {M, N/W, W} layout, its own slot as NaN."""

    def __init__(self, world, rank, reg, start, acc, alpha, recv_value):
        self.world, self.rank, self.acc, self.alpha, self.recv_value = world, rank, acc, alpha, recv_value
        self.events, self.stores, self.oob, self.incs = [], [], [], []
        self.recv_reads = []        # (src, m, n) per BF16 read from this rank's receive buffer
        self.unacquired = []        # receive reads with no retired global_inv, or one still outstanding
        self.inv_pending = self.inv_done = 0
        self.gens = {w: world.run_wave(self, rank, reg, w, start) for w in range(world.k.waves)}
        self.at, self.passes = {}, {}

    def read32(self, addr):
        w = self.world
        rel = addr - w.recv(self.rank)
        if not 0 <= rel < w.w * w.seg_n * w.m * 2:
            return w.mem.get(addr, 0)
        if self.inv_pending or not self.inv_done:
            self.unacquired.append(rel)
        row, byte = divmod(rel, w.m * 2)
        src, seg_row = divmod(row, w.seg_n)
        n = self.rank * w.seg_n + seg_row
        out = 0
        for h in range(2):
            m = byte // 2 + h
            self.recv_reads.append((src, m, n))
            out |= (0x7FC0 if src == self.rank else bf16(f32_bits(self.recv_value(src, m, n)))) << 16 * h
        return out

    def run(self, rounds):
        """Schedules the waves round-robin for at most `rounds` rounds; True once every wave is done."""
        for _ in range(rounds):
            for w, g in list(self.gens.items()):
                if self.at.get(w) == "barrier":
                    continue
                try:
                    self.at[w] = next(g)
                except StopIteration as e:
                    self.passes[w] = e.value
                    del self.gens[w]
                    self.at.pop(w, None)
            if not self.gens:
                return True
            if all(self.at.get(w) == "barrier" for w in self.gens):
                if self.passes:
                    raise Hang(f"waves {sorted(self.gens)} wait on a barrier waves {sorted(self.passes)} left")
                self.at.clear()
        return False
