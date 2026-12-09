# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 A2A+GEMM (FusedA2A: A2AGemm) codegen characterization.

Checks that a FusedA2A: A2AGemm solution emits the enqueuer election, the SDMA
ring instructions, the exit tally and the drain-send wait, one segment switch per
prefetch stage after the first, one after the unrolled loop and one at the first
loop copy's exit under ExpandPointerSwap or UnrollLoopSwapGlobalReadOrder, their
step-backs and branch targets, the A2ASubRounds-dependent round count, flag-slot
and sub-round instructions, no tail loop and no StaggerU wrap iteration, that the
segment switches touch no VGPR but lane 0 of Serial under EXEC=1 and restore it,
no LDS or barrier, that the drain-send wait runs right before s_endpgm, that no
instruction reads an SGPR written by v_readfirstlane or v_readlane fewer wait
states later than gfx950 requires, and that the result assembles for gfx950. UseSubtileImpl kernels switch before the PGR=2
batch-1 skip and after the loop exit label, never inside the loop body, leave
the fixed Srd+2 window alone, and count the work-group out after the loop. The
enqueuer's lanes stop at the group start, and a2aBatchSpan, run on a grid of
shapes, leaves the batch, the group's first block and the first gathered segment
in the A2A registers. The enqueuer's group seed and group loop head, run on a grid
of batches, visit each queue's peer groups in order. On gfx1250, over a grid of ClusterDim
and A2APeerGroups, the batch, group and flag slot instructions of the consumer and the
enqueuer are run as one protocol.
"""

import functools
import itertools
import math
import os
import re

import pytest
import yaml

from config_harness import assert_assembles, assert_no_sgpr_hazards, emit_kernels_from_config
from gl2_trace import kernel_info, sweep
from tensilelite.Components.Signature import fusedA2AKernArgLayout

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

_COMM = os.path.normpath(
    os.path.join(
        os.path.dirname(__file__),
        os.pardir,  # characterization/
        os.pardir,  # unit/
        os.pardir,  # tensilelite/Tests/
        "common", "comm", "gfx950",
    )
)
_CONFIG = os.path.join(_COMM, "a2a_gemm_loop.yaml")
_SUB_ROUNDS = re.compile(r"\.amdhsa_kernel \S*_AASR(\d+)_")
_PGR = re.compile(r"\.amdhsa_kernel \S*_PGR(\d+)_")
_EPS = re.compile(r"\.amdhsa_kernel \S*_EPS(\d+)_")
_ULSGRO = re.compile(r"\.amdhsa_kernel \S*_ULSGRO(\d+)_")
_USI = re.compile(r"\.amdhsa_kernel \S*_USI(\d+)_")
_DEPTHU = re.compile(r"\.amdhsa_kernel \S*_MT\d+x\d+x(\d+)_")
_PEER_GROUPS = re.compile(r"\.amdhsa_kernel \S*_AAPG(\d+)_")
_GROUPS = [0, 1, 2, 3, 4, 5, 6, 7]
_LIMIT = 24

_A2A_GEMM_MARKERS = (
    "label_A2AWaitFlag:",
    "label_A2ALastSegment:",
    "label_A2ASkipEnqueue:",
    "s_atomic_inc",
    "s_atomic_umax_x2",
    "label_a2a_exit_tally_end:",
    "label_a2a_drain_send_end:",
)


def _sub_round_lines(subRounds, switches):
    """Full-line patterns of the A2ASubRounds-dependent instructions -> expected count."""
    split = subRounds > 1
    lines = {
        r"s_mov_b32 s\[sgprA2AShardCounter\], s\[sgprA2AW\] +// rounds = W": int(not split),
        rf"s_lshl_b32 s\[sgprA2AShardCounter\], s\[sgprA2AShardCounter\], {int(math.log2(subRounds))} +// \(W-1\) \* S": int(split),
        r"s_add_u32 s\[sgprA2AShardCounter\], s\[sgprA2AShardCounter\], 1 +// rounds = 1 \+ \(W-1\) \* S": int(split),
        r"s_lshl_b32 (s\d+), \1, 2 +// flag slot byte offset": subRounds + switches,
        rf"s_lshl_b32 (s\d+), \1, {int(math.log2(subRounds))} +// \(gLo\*\(W-1\) \+ i\) \* S": subRounds if split else 0,
        rf"s_lshl_b32 (s\d+), \1, {int(math.log2(subRounds))} +// slot \* S": switches if split else 0,
        r"s_add_u32 (s\d+), \1, s\d+ +// \+ sub-round": switches if split else 0,
        rf"s_and_b32 (s\d+), \1, {subRounds - 1} +// sub-round = \(1 - rounds left\) mod S": switches if split else 0,
    }
    for h in range(1, subRounds):
        lines[rf"s_add_u32 (s\d+), \1, {h} +// \+ sub-round"] = 1
    return lines


def _switches(src):
    """Bodies of the segment switches, from the flag slot to the EXEC restore."""
    return re.findall(r"^s_add_u32 \S+, s\[sgprA2AFlagRow\], s\[sgprA2AShardIdx\].*?"
                      r"^label_A2AFlagReady\w*:\n[^\n]*\n^s_mov_b64 exec, -1\b[^\n]*",
                      src, re.M | re.S)


# The only VGPR accesses a segment switch may make: lane 0 of Serial carries the flag poll.
_SERIAL_LANE0 = re.compile(
    r"^(?:v_readfirstlane_b32 s\d+, v\[vgprSerial\]"
    r"|v_mov_b32 v\[vgprSerial\], s\d+"
    r"|global_load_dword v\[vgprSerial\], v\[vgprSerial\], s\[sgprFusedCounterPtr:sgprFusedCounterPtr\+1\] .*\bsc0 sc1\b)")

# SALU op -> (result, SCC) from (operands, SCC).
_SALU = {
    "s_mul_i32": lambda a, b, c: (a * b, c),
    "s_add_u32": lambda a, b, c: (a + b, a + b > 0xFFFFFFFF),
    "s_sub_u32": lambda a, b, c: (a - b, b > a),
    "s_subb_u32": lambda a, b, c: (a - b - c, b + c > a),
    "s_min_u32": lambda a, b, c: (min(a, b), a < b),
    "s_max_u32": lambda a, b, c: (max(a, b), a > b),
    "s_max_i32": lambda a, b, c: (max(_i32(a), _i32(b)), _i32(a) > _i32(b)),
    "s_cselect_b32": lambda a, b, c: (a if c else b, c),
    "s_and_b32": lambda a, b, c: (a & b, a & b != 0),
    "s_or_b32": lambda a, b, c: (a | b, a | b != 0),
    "s_lshl_b32": lambda a, b, c: (a << (b & 31) & 0xFFFFFFFF, a << (b & 31) & 0xFFFFFFFF != 0),
    "s_lshr_b32": lambda a, b, c: (a >> (b & 31), a >> (b & 31) != 0),
}
_SCMPS = {
    "s_cmp_eq_u32": lambda a, b: a == b,
    "s_cmp_gt_u32": lambda a, b: a > b,
    "s_cmp_ge_u32": lambda a, b: a >= b,
    "s_cmp_lg_u32": lambda a, b: a != b,
    "s_cmp_lt_u32": lambda a, b: a < b,
    "s_cmp_le_u32": lambda a, b: a <= b,
}
_SKIP = ("s_nop", "s_wait_alu", "s_set_vgpr_msb")
_LANE_ADDS = ("v_add_u32", "v_add_nc_u32")
_OPS = {
    "v_cvt_f64_u32": float,
    "v_rcp_f64": lambda a: 1.0 / a,
    "v_mul_f64": lambda a, b: a * b,
    "v_cvt_u32_f64": int,
    "v_mul_lo_u32": lambda a, b: a * b,
    "v_sub_u32": lambda a, b: a - b,
    "v_sub_nc_u32": lambda a, b: a - b,
    "v_add_u32": lambda a, b: a + b,
    "v_add_nc_u32": lambda a, b: a + b,
    "v_readfirstlane_b32": lambda a: a,
    "v_mov_b32": lambda a: a,
    "s_mov_b32": lambda a: a,
}


def _i32(x):
    return x - ((x & 0x80000000) << 1)


def _lane(v, L):
    return v if L == "0" else f"{v}@{L}"


def _insts(text):
    """(op, operands) of the instructions in text."""
    lines = [line.split("//")[0].strip() for line in text.splitlines()]
    return [(op, [re.sub(r"v\[(\d+)(?::\d+)?\]", r"v\1", a) for a in args.split(", ")])
            for op, _, args in (line.partition(" ") for line in lines if line)]


def _batch_span(src):
    """The FusedNumCu register and the (op, operands) of a2aBatchSpan from b * F through
    the first gathered segment."""
    layout = fusedA2AKernArgLayout()
    wOff = int(re.search(r"^s_load_dword s\[sgprA2AW\], \S+, (\w+)", src, re.M).group(1), 0)
    cuOff = wOff + layout["FusedNumCu"] - layout["FusedW"]
    [numCu] = re.findall(rf"^s_load_dword (s\d+), \S+, {cuOff:#x}\b", src, re.M)
    [first] = re.finditer(r"^.*// b \* F *$", src, re.M)
    start = first.start()
    end = src.index("\n", src.index("// first gathered segment = G + 1", start))
    return numCu, _insts(src[start:end])


def _run(insts, regs):
    """regs after running insts on one lane; key f"{v}@{L}" is lane L > 0 of VGPR v."""
    lane = True
    scc = None
    for op, args in insts:
        if op in _SKIP:
            continue
        vals = [regs[a] if a in regs else int(a, 0) for a in args[op not in _SCMPS:]]
        if op == "v_cmpx_ge_u32":
            lane = regs[args[1]] >= regs[args[2]]
        elif op == "v_cmp_ge_u32":
            regs[args[0]] = vals[0] >= vals[1]
        elif op == "s_mov_b32" and args[0] == "exec_lo":
            lane = bool(vals[0] & 1)
        elif op == "s_mov_b64":
            assert args == ["exec", "-1"], args
            lane = True
        elif op == "v_readlane_b32":
            regs[args[0]] = regs[_lane(args[1], args[2])]
        elif op == "v_writelane_b32":
            regs[_lane(args[0], args[2])] = vals[0]
        elif op in _SCMPS:
            scc = _SCMPS[op](*vals)
        elif op in _SALU:
            assert scc is not None or op not in ("s_subb_u32", "s_cselect_b32"), f"{op} before SCC is set"
            v, scc = _SALU[op](*vals, scc)
            regs[args[0]] = v & 0xFFFFFFFF
        elif op not in _LANE_ADDS or lane:
            v = _OPS[op](*vals)
            regs[args[0]] = v & 0xFFFFFFFF if isinstance(v, int) else v
            for key in [k for k in regs if k.startswith(args[0] + "@")]:
                del regs[key]
    return regs


def _group_sizes(n, W, cap=0):
    """Block counts of the peer groups of a batch of n blocks, in order; cap is A2APeerGroups."""
    if cap:
        ng = min(max(W - 1, 1), n, cap)
        gk = -(-n // ng)
    else:
        gk = -(-n // max(W - 1, 1))
        ng = -(-n // gk)
    s = ng * gk - n
    return [gk] * (ng - s) + [gk - 1] * s


@functools.cache
def _peer_group_kernels():
    """(A2APeerGroups, basename, source) of one A2ASubRounds 1 kernel per A2APeerGroups value."""
    [(base, src, _err)] = emit_kernels_from_config(_CONFIG, limit=1, arch=_ARCH,
                                                   size_group_index=_GROUPS[-2])
    kernels = [(0, base, src)]
    for base, src, _err in emit_kernels_from_config(_CONFIG, limit=_LIMIT, arch=_ARCH,
                                                    size_group_index=_GROUPS[-1]):
        if _SUB_ROUNDS.search(src).group(1) == "1":
            kernels.append((int(_PEER_GROUPS.search(src).group(1)), base, src))
    kernels.sort(key=lambda kernel: kernel[0])
    assert [k for k, _b, _s in kernels] == [0, 1, 2, 7], [b for _k, b, _s in kernels]
    return kernels


def _group_of(i, sizes):
    """(G, the group's first block offset) of block offset i."""
    lo = 0
    for g, d in enumerate(sizes):
        if i < lo + d:
            return g, lo
        lo += d
    raise AssertionError((i, sizes))



@pytest.mark.parametrize("group", _GROUPS)
def test_a2a_gemm_gfx950_emits_assembly(group):
    results = emit_kernels_from_config(_CONFIG, limit=_LIMIT, arch=_ARCH, size_group_index=group)
    assert len(results) >= 1, f"Expected >=1 kernel, got {len(results)}"
    assert all(err == 0 for (_b, _s, err) in results), [
        (b, e) for (b, _s, e) in results if e != 0
    ]
    for base, src, _err in results:
        assert_assembles(src, base)
        missing = [m for m in _A2A_GEMM_MARKERS if m not in src]
        assert not missing, f"Kernel {base!r}: missing A2AGemm markers {missing}"
        subRounds = _SUB_ROUNDS.search(src)
        assert subRounds, f"Kernel {base!r}: no AASR<n> in the kernel name"
        pgr = int(_PGR.search(src).group(1))
        eps = int(_EPS.search(src).group(1))
        ulsgro = int(_ULSGRO.search(src).group(1))
        subtile = int(_USI.search(src).group(1))
        if subtile:
            eps = ulsgro = 0
        switches = _switches(src)
        assert len(switches) == max(pgr - 1, 0) + 1 + eps + ulsgro, \
            f"Kernel {base!r}: {len(switches)} segment switches, PGR={pgr} EPS={eps} ULSGRO={ulsgro}"
        for switch in switches:
            touched = [line for line in switch.splitlines()
                       if re.match(r"(v_|ds_|buffer_|global_|s_barrier)", line) and not _SERIAL_LANE0.match(line)]
            assert not touched, f"Kernel {base!r}: segment switch emits {touched}"
            save = re.search(r"^s_mov_b64 exec, 1\b.*\n^v_readfirstlane_b32 (s\d+), v\[vgprSerial\]", switch, re.M)
            assert save and switch.index(save.group(0)) < switch.index("v_mov_b32 v[vgprSerial]"), \
                f"Kernel {base!r}: segment switch writes Serial before narrowing EXEC to lane 0"
            assert re.search(rf"^label_A2AFlagReady\w*:\n^v_mov_b32 v\[vgprSerial\], {save.group(1)}\b.*\n"
                             r"^s_mov_b64 exec, -1\b", switch, re.M), \
                f"Kernel {base!r}: segment switch does not restore Serial lane 0 and EXEC"
        if subtile:
            stepBack = rf"{2 * int(_DEPTHU.search(src).group(1))}"
            backs = [len(re.findall(rf"^s_sub_u32 s\[sgprSrd[AB]\+0\], s\[sgprSrd[AB]\+0\], {stepBack} +"
                                    r"// one DepthU back$", switch, re.M)) for switch in switches]
            assert backs == [0] * (pgr == 2) + [2 * (pgr >= 1)], \
                f"Kernel {base!r}: DepthU step-backs per switch {backs}, PGR={pgr}"
            assert not any(re.search(r"s\[sgpr(?:Srd[AB]\+2|ShadowLimit[AB]|GlobalReadIncs[AB])", switch)
                           for switch in switches), f"Kernel {base!r}: segment switch restores a read limit"
            exitLabel = "SkipToNGLL" if pgr == 2 else "SkipToNLL"
            assert re.search(rf"^label_{exitLabel}:\n^s_cmp_eq_u32 s\[sgprA2AShardCounter\], 1 +// last segment\?$",
                             src, re.M), f"Kernel {base!r}: no segment switch right after label_{exitLabel}"
            if pgr == 2:
                assert re.search(r"^label_A2APrefetch1:\n^s_cmp_le_u32 s\[sgprLoopCounterL\], 1\b", src, re.M), \
                    f"Kernel {base!r}: no segment switch right before the batch-1 skip"
            loop = re.search(r"^label_LoopBeginL:$.*?^s_cbranch_scc0 label_LoopBeginL\b", src, re.M | re.S)
            assert loop and "A2A" not in loop.group(0), f"Kernel {base!r}: A2A code inside the loop body"
            assert "sgprStaggerUIter" not in src, f"Kernel {base!r}: StaggerU code emitted"
            assert re.search(r"^label_SkipToEnd:$.*^label_a2a_exit_tally_end:$.*^label_Summation_End\w*:",
                             src, re.M | re.S), f"Kernel {base!r}: exit tally not between the loop exit and the store"
        else:
            stepBacks = len(re.findall(r"^s_sub_u32 s\[sgprSrd[AB]\+0\], s\[sgprSrd[AB]\+0\], s\[sgprGlobalReadIncs[AB]\+0\] +// one GlobalReadIncs back$",
                                       src, re.M))
            assert stepBacks == 2 * (pgr >= 2) * (1 + ulsgro), \
                f"Kernel {base!r}: {stepBacks} GlobalReadIncs step-backs, PGR={pgr} ULSGRO={ulsgro}"
            assert re.search(r"^s_mov_b32 s\[sgprStaggerUIter\], 0xffffffff\b", src, re.M), \
                f"Kernel {base!r}: StaggerUIter can still select a wrap iteration"
        targets = sorted(re.findall(r"^s_branch label_(\w+) +// read the next segment$", src, re.M))
        assert targets == sorted(["LoopBeginL"] + ["LoopCopy2L"] * (eps + ulsgro)), \
            f"Kernel {base!r}: segment switches branch to {targets}"
        expected = _sub_round_lines(int(subRounds.group(1)), len(switches))
        lines = src.splitlines()
        counts = {p: sum(1 for line in lines if re.fullmatch(p, line)) for p in expected}
        assert counts == expected, f"Kernel {base!r}: A2ASubRounds lines {counts} != {expected}"
        assert "label_SkipTailLoopL:" not in src, f"Kernel {base!r}: tail loop emitted"
        row = re.search(r"^s_add_u32 (\S+), \1, \S+ +// first block of group g$", src, re.M)
        bounds = set(re.findall(r"^v_cmp_le_i32 vcc, (\S+), v\d+ +// inside the group\?$", src, re.M))
        assert row and bounds == {row.group(1)}, \
            f"Kernel {base!r}: lanes bounded by {bounds}, not the group start"
        assert src.count("label_a2a_drain_send_end:") == 1 and \
            re.search(r"^label_a2a_drain_send_end:\n^s_endpgm\b", src, re.M), \
            f"Kernel {base!r}: drain-send wait does not end the kernel"
        assert_no_sgpr_hazards(src, base)


def test_a2a_gemm_gfx950_batch_span():
    assert _group_sizes(16, 8) == [3, 3, 3, 3, 2, 2] and _group_sizes(22, 4) == [8, 7, 7]
    assert _group_sizes(8, 8) == [2, 2, 2, 2] and _group_sizes(8, 4) == [3, 3, 2]
    assert _group_sizes(16, 8, 7) == [3, 3, 2, 2, 2, 2, 2] and _group_sizes(8, 8, 7) == [2, 1, 1, 1, 1, 1, 1]
    assert _group_sizes(16, 8, 1) == [16] and _group_sizes(5, 8, 2) == [3, 2]
    shapes = list(itertools.product((32, 256), range(2, 9), (2, 11, 12, 32, 44), (2, 7, 8, 44)))
    # F = 1, numCu = n: batches of exactly n blocks, then a short last batch.
    shapes += [(n, W, 1, 2 * n + max(n // 3, 1)) for W in range(1, 9) for n in range(1, 41)]
    for cap, base, src in _peer_group_kernels():
        numCuReg, insts = _batch_span(src)
        for numCu, W, F, T in shapes:
            for b in range(T):
                regs = _run(insts, {numCuReg: numCu, "s[sgprA2AW]": W,
                                    "s[sgprWorkGroup1]": b, "s[sgprNumWorkGroups0]": F,
                                    "s[sgprNumWorkGroups1]": T})
                iB = b * F // numCu
                bLo = -(-iB * numCu // F)
                bHi = min(-(-(iB + 1) * numCu // F), T)
                g, gLo = _group_of(b - bLo, _group_sizes(bHi - bLo, W, cap))
                got = [regs[f"s[sgpr{r}]"] for r in ("A2ABlockLo", "A2ABlockCount", "A2AShardIdx",
                                                     "A2AShardCounter")]
                assert got == [bLo, bHi - bLo, g + 1, bLo + gLo], \
                    f"Kernel {base!r}: numCu={numCu} W={W} F={F} T={T} b={b} -> {got}"


def test_a2a_gemm_gfx950_group_walk():
    for cap, base, src in _peer_group_kernels():
        [seed] = re.finditer(r"// wrap s once at W *\n(.*?// NG -> lane 1 *)$", src, re.M | re.S)
        [walk] = re.finditer(r"^[^\n]*// blocks left on this queue *$.*?// first block of this group *$",
                             src, re.M | re.S)
        pre, _, head = walk.group(0).partition("\nlabel_a2a_group_loop")
        head = head.partition("\n")[2]
        vGK = int(re.search(r"^v_mov_b32 v(\d+), \S+ +// GK -> packet state$", seed.group(1), re.M).group(1))
        for lo, hi in re.findall(r"^v_\w+ v\[?(\d+)(?::(\d+)\])?,", src[seed.end():walk.start()], re.M):
            assert not int(lo) <= vGK <= int(hi or lo), f"Kernel {base!r}: v{vGK} written before the group loop"
        qReg = re.search(r"^s_add_u32 \S+, (s\d+), 1 +// i \+ 1$", pre, re.M).group(1)
        loReg = re.search(r"^s_add_u32 (\S+), \1, (s\d+) +// first block of group g$", pre, re.M).group(2)
        rowReg, nBlkReg = re.search(r"^s_sub_u32 (\S+), \1, (\S+) +// first block of this group$",
                                    head, re.M).groups()
        seedText = re.sub(r"^.*// (?:peer group|cursor pair) offset = .*\n", "", seed.group(1), flags=re.M)
        setup, head = _insts(seedText) + _insts(pre), _insts(head)
        bLo = 1000
        for W in range(2, 9):
            for n in range(1, 71):
                sizes = _group_sizes(n, W, cap)
                starts = [sum(sizes[:g]) for g in range(len(sizes))]
                for i in range(W - 1):
                    regs = _run(setup, {"s[sgprA2AW]": W, "s[sgprA2ABlockCount]": n, qReg: i, loReg: bLo})
                    got, left = [], n
                    while left > 0 and len(got) <= len(sizes):
                        regs = _run(head, regs)
                        got.append((regs[rowReg] - bLo, regs[nBlkReg]))
                        left -= regs[nBlkReg]
                    order = [g for g in itertools.chain(range(i, -1, -1), range(W - 2, i, -1)) if g < len(sizes)]
                    assert got == [(starts[g], sizes[g]) for g in order], \
                        f"Kernel {base!r}: W={W} n={n} queue {i} places (first, count) {got}"


_ARCH_1250 = "gfx1250"
_CONFIG_1250 = os.path.join(os.path.dirname(_COMM), "gfx1250", "a2a_gemm.yaml")
_CLUSTERS = [[1, 1], [2, 1], [4, 1], [2, 2], [2, 4], [1, 3], [3, 2]]
_CAPS = [0, 1, 2, 7]
_FIELDS = ("A2ABlockLo", "A2ABlockCount", "A2AShardIdx", "gLo", "A2AFlagRow", "iB")

# (numCu, W, F, N1)
_PROTOCOL_SHAPES = [
    (96, 8, 32, 8), (96, 8, 32, 7), (96, 2, 32, 8), (96, 3, 32, 7), (96, 5, 64, 8),
    (32, 8, 32, 8), (32, 4, 32, 11), (96, 8, 1, 31), (96, 8, 1, 40), (96, 4, 1, 31),
    (96, 2, 1, 9), (64, 7, 3, 20), (50, 5, 3, 17), (96, 8, 5, 13), (7, 6, 2, 10),
    (96, 1, 32, 8), (96, 1, 1, 31), (24, 8, 3, 30),
] + [(96, W, 1, 45) for W in (2, 3, 4, 6)]


def _batch_model(b, U, F, numCu, N1):
    """(iB, bLo, count) of the batch of token block b, with U token blocks to a cluster row."""
    iB = (b - b % U) * F // numCu
    bLo = U * -(-iB * numCu // (F * U))
    bHi = min(U * -(-(iB + 1) * numCu // (F * U)), N1)
    return iB, bLo, bHi - bLo


def _group_model(lo, count, U, W, cap):
    """(first block, block count) of the peer groups of the batch [lo, lo + count), in order."""
    groups, row = [], 0
    for rows in _group_sizes(-(-count // U), W, cap):
        groups.append((lo + U * row, min(lo + U * (row + rows), lo + count) - lo - U * row))
        row += rows
    return groups


def _consumer_model(b, U, F, numCu, N1, W, cap):
    """(A2ABlockLo, A2ABlockCount, A2AShardIdx, gLo, A2AFlagRow, iB) of token block b."""
    iB, lo, count = _batch_model(b, U, F, numCu, N1)
    for g, (first, n) in enumerate(_group_model(lo, count, U, W, cap)):
        if first <= b < first + n:
            return lo, count, g + 1, first, first * max(W - 1, 1), iB
    raise AssertionError((b, U, F, numCu, N1, W, cap))


def _queue_model(groups, i, W):
    """The (first block, block count, flag slot) queue i places, in order."""
    order = [g for g in itertools.chain(range(i, -1, -1), range(W - 2, i, -1)) if g < len(groups)]
    return [(*groups[g], groups[g][0] * (W - 1) + i) for g in order]


def _line_end(src, anchor, start=0):
    return src.index("\n", src.index(anchor, start)) + 1


class _Programs:
    """The instruction runs of one gfx1250 A2AGemm kernel that fix the batches, groups and flag slots."""

    def __init__(self, src):
        layout = fusedA2AKernArgLayout()
        wOff = int(re.search(r"^s_load_(?:dword|b32) s\[sgprA2AW\], \S+, (\w+)", src, re.M).group(1), 0)
        cuOff = wOff + layout["FusedNumCu"] - layout["FusedW"]
        [self.numCu] = re.findall(rf"^s_load_(?:dword|b32) (s\d+), \S+, {cuOff:#x}\b", src, re.M)
        self.iB = re.search(r"^s_lshl_b32 \S+, (\S+), 2 +// iB \* 4", src, re.M).group(1)
        start = _line_end(src, "// wait FusedNumCu, counter_ptr and the peer-group lines")
        self.consumer = _insts(src[start:src.rindex("\n", 0, src.index("// W == 1?", start)) + 1])
        tail = src[src.index(".set sgprA2AFlagRow"):]
        sub = re.search(r"^s_sub_u32 (\S+), s\[sgprA2AW\], 1 +// W - 1.*$", tail, re.M)
        rest = [re.search(pattern.format(sub.group(1)), tail, re.M) for pattern in (
            r"^s_max_u32 {0}, {0}, 1 +// at least 1.*$",
            r"^s_mul_i32 s\[sgprA2AFlagRow\], s\[sgprA2AShardCounter\], {0} +// flag row = gLo \* \(W-1\).*$")]
        self.flagRow = _insts("\n".join(m.group(0) for m in [sub, *rest]))

        self.lo = re.search(r"^s_mov_b32 (\S+), s\[sgprA2ABlockLo\] +// this batch", src, re.M).group(1)
        step = re.search(r"^label_a2a_next_batch\w*:[^\n]*\n(.*?)^label_a2a_place_batch\w*:", src, re.M | re.S)
        self.nextBatch = _insts(step.group(1))

        seedStart = _line_end(src, "label_a2a_own_ring:")
        walk = re.search(r"^label_sdma_pad_done\w*:[^\n]*\n(.*?)^label_a2a_group_loop\w*:[^\n]*\n"
                         r"(.*?// flag slot = gLo\*\(W-1\) \+ i[^\n]*\n)", src[seedStart:], re.M | re.S)
        gk = re.search(r"^v_mov_b32 v(\d+), \S+ +// GK -> packet state[^\n]*\n",
                       src[seedStart:seedStart + walk.start()], re.M)
        lanes = re.compile(rf"^v_writelane_b32 v{gk.group(1)}, [^\n]*\n", re.M)
        seedEnd = lanes.search(src, seedStart + gk.end()).end()
        while (more := lanes.match(src, seedEnd)):
            seedEnd = more.end()
        seed = [line for line in src[seedStart:seedEnd].splitlines(True)
                if not re.search(r"// (?:(?:peer group|cursor pair) offset = |[rs] - W|[rs] >= W\?|wrap [rs] once)", line)
                and not line.startswith("s_load_")]
        pre, head = walk.groups()
        self.setup = _insts("".join(seed)) + _insts(pre)
        self.head = _insts(head)
        self.queue = re.search(r"^s_add_u32 \S+, (s\d+), 1 +// i \+ 1", pre, re.M).group(1)
        self.groupLo = re.search(r"^s_add_u32 (\S+), \1, (s\d+) +// first block of group g", pre, re.M).group(2)
        self.row, self.nBlk = re.search(r"^s_sub_u32 (\S+), \1, (\S+) +// first block of this group",
                                        head, re.M).groups()
        self.slot = re.search(r"^s_add_u32 (\S+), \1, \S+ +// flag slot = gLo\*\(W-1\) \+ i", head, re.M).group(1)

    def consumers(self, numCu, W, F, N1):
        """b -> (A2ABlockLo, A2ABlockCount, A2AShardIdx, gLo, A2AFlagRow, iB) of every token block."""
        result = {}
        for b in range(N1):
            regs = _run(self.consumer, {self.numCu: numCu, "s[sgprA2AW]": W, "s[sgprWorkGroup1]": b,
                                        "s[sgprNumWorkGroups0]": F, "s[sgprNumWorkGroups1]": N1})
            iB, gLo = regs[self.iB], regs["s[sgprA2AShardCounter]"]
            regs = _run(self.flagRow, regs)
            result[b] = tuple(regs[f"s[sgpr{r}]"] for r in ("A2ABlockLo", "A2ABlockCount", "A2AShardIdx")) \
                + (gLo, regs["s[sgprA2AFlagRow]"], iB)
        return result

    def next_batch(self, numCu, F, N1, lo, count):
        regs = _run(self.nextBatch, {self.numCu: numCu, "s[sgprNumWorkGroups0]": F, "s[sgprNumWorkGroups1]": N1,
                                     self.lo: lo, "s[sgprA2ABlockCount]": count})
        return regs[self.lo], regs["s[sgprA2ABlockCount]"]

    def walk(self, W, lo, count, i):
        """The (first block, block count, flag slot) queue i places for the batch [lo, lo + count), in order."""
        regs = _run(self.setup, {"s[sgprA2AW]": W, "s[sgprA2ABlockCount]": count, self.queue: i,
                                 self.groupLo: lo})
        placed, left = [], count
        while left > 0 and len(placed) <= W:
            regs = _run(self.head, regs)
            placed.append((regs[self.row], regs[self.nBlk], regs[self.slot]))
            left -= regs[self.nBlk]
        return placed


@pytest.fixture(scope="module")
def cluster_programs(tmp_path_factory):
    """(ClusterDim, A2APeerGroups) -> _Programs of the MT128 PGR 1 gfx1250 kernel."""
    config = yaml.safe_load(open(_CONFIG_1250))
    group = config["BenchmarkProblems"][0]
    del group[1]
    pins = {"MatrixInstruction": [[16, 16, 32, 1, 1, 4, 4, 2, 2]], "PrefetchGlobalRead": [1],
            "ClusterDim": _CLUSTERS, "A2APeerGroups": _CAPS}
    forks = group[1]["ForkParameters"]
    group[1]["ForkParameters"] = [f for f in forks if not pins.keys() & f.keys()] + [{k: v} for k, v in pins.items()]
    path = tmp_path_factory.mktemp("a2a_gemm_cluster") / "cluster.yaml"
    path.write_text(yaml.safe_dump(config))
    programs = {}
    for cluster in _CLUSTERS:
        for base, src, err in emit_kernels_from_config(str(path), limit=None, arch=_ARCH_1250, cluster_dim=cluster):
            assert err == 0, base
            cap = _PEER_GROUPS.search(src)
            programs[tuple(cluster), int(cap.group(1)) if cap else 0] = _Programs(src)
    assert len(programs) == len(_CLUSTERS) * len(_CAPS)
    return programs


def _per_kernel(test):
    test = pytest.mark.parametrize("cap", _CAPS)(test)
    return pytest.mark.parametrize("cluster", _CLUSTERS, ids=lambda c: f"{c[0]}x{c[1]}")(test)


def test_a2a_gemm_batch_model():
    rows = lambda U: [_consumer_model(b, U, 32, 96, 8, 8, 0) for b in range(8)]
    assert [m[2:5] for m in rows(1)] == [(1, 0, 0), (2, 1, 7), (3, 2, 14), (1, 3, 21), (2, 4, 28), (3, 5, 35),
                                        (1, 6, 42), (2, 7, 49)]
    assert [m[:2] for m in rows(2)] == [(0, 4)] * 4 + [(4, 2)] * 2 + [(6, 2)] * 2
    assert [m[2:5] for m in rows(2)] == [(1, 0, 0), (1, 0, 0), (2, 2, 14), (2, 2, 14),
                                        (1, 4, 28), (1, 4, 28), (1, 6, 42), (1, 6, 42)]
    assert [m[:2] for m in rows(4)] == [(0, 4)] * 4 + [(4, 4)] * 4
    assert [m[2:5] for m in rows(4)] == [(1, 0, 0)] * 4 + [(1, 4, 28)] * 4
    assert _batch_model(6, 2, 32, 96, 7) == (2, 6, 1) and _group_model(6, 1, 2, 8, 0) == [(6, 1)]
    assert _group_model(0, 31, 2, 8, 0)[5] == (28, 3) and _consumer_model(30, 2, 1, 96, 31, 8, 0)[3] == 28
    assert _queue_model(_group_model(0, 16, 1, 4, 0), 1, 4) == [(6, 5, 19), (0, 6, 1), (11, 5, 34)]


@_per_kernel
def test_a2a_gemm_gfx1250_batches_and_groups(cluster_programs, cluster, cap):
    U, prog = cluster[1], cluster_programs[tuple(cluster), cap]
    for numCu, W, F, N1 in _PROTOCOL_SHAPES:
        shape = f"numCu={numCu} W={W} F={F} N1={N1}"
        got = prog.consumers(numCu, W, F, N1)
        for k, field in enumerate(_FIELDS):
            for r in range(-(-N1 // U)):
                row = range(r * U, min((r + 1) * U, N1))
                seen = {b: got[b][k] for b in row}
                assert len(set(seen.values())) == 1, (
                    f"{shape}: the blocks of cluster row {r} disagree on {field}: {seen}")
        for b in range(N1):
            assert got[b] == _consumer_model(b, U, F, numCu, N1, W, cap), (
                f"{shape} b={b}: (lo, count, shard, gLo, flag row, iB) {got[b]}")
        batches = sorted({got[b][:2] for b in range(N1)})
        assert [lo for lo, _n in batches] == [0] + [lo + n for lo, n in batches[:-1]] \
            and sum(n for _lo, n in batches) == N1, f"{shape}: batches {batches} do not tile [0, {N1})"
        counters = (N1 - 1) * F // numCu + 1
        assert max(got[b][5] for b in range(N1)) < counters, f"{shape}: iB past the {counters} counters"


@_per_kernel
def test_a2a_gemm_gfx1250_enqueue_walk(cluster_programs, cluster, cap):
    U, prog = cluster[1], cluster_programs[tuple(cluster), cap]
    for numCu, W, F, N1 in _PROTOCOL_SHAPES:
        shape = f"numCu={numCu} W={W} F={F} N1={N1}"
        got = prog.consumers(numCu, W, F, N1)
        batches = [got[0][:2]]
        while sum(batches[-1]) < N1:
            nxt = prog.next_batch(numCu, F, N1, *batches[-1])
            assert nxt == got[sum(batches[-1])][:2], (
                f"{shape}: the batch after {batches[-1]} is {nxt}, its blocks' consumers get "
                f"{got[sum(batches[-1])][:2]}")
            batches.append(nxt)
        assert sum(batches[-1]) == N1, f"{shape}: the batches end at {sum(batches[-1])}"
        if W == 1:
            continue
        for lo, count in batches:
            groups = _group_model(lo, count, U, W, cap)
            for i in range(W - 1):
                placed = prog.walk(W, lo, count, i)
                assert placed == _queue_model(groups, i, W), (
                    f"{shape} batch [{lo}, {lo + count}) queue {i}: places (first, count, slot) {placed}")
                blocks = sorted(b for first, n, _slot in placed for b in range(first, first + n))
                assert blocks == list(range(lo, lo + count)), f"{shape} queue {i}: places blocks {blocks}"


@_per_kernel
def test_a2a_gemm_gfx1250_polled_slots_are_set(cluster_programs, cluster, cap):
    prog = cluster_programs[tuple(cluster), cap]
    for numCu, W, F, N1 in _PROTOCOL_SHAPES:
        if W == 1:
            continue
        shape = f"numCu={numCu} W={W} F={F} N1={N1}"
        got = prog.consumers(numCu, W, F, N1)
        for lo, count in sorted({got[b][:2] for b in range(N1)}):
            batch = range(lo, lo + count)
            polled = {got[b][4] + j for b in batch for j in range(W - 1)}
            placed = [(i, *p) for i in range(W - 1) for p in prog.walk(W, lo, count, i)]
            assert polled == {slot for _i, _first, _n, slot in placed}, (
                f"{shape} batch [{lo}, {lo + count}): polled slots {sorted(polled)}, "
                f"set slots {sorted(slot for _i, _first, _n, slot in placed)}")
            for i, first, n, slot in placed:
                pollers = {b for b in batch if got[b][4] == slot - i}
                assert pollers == set(range(first, first + n)), (
                    f"{shape} queue {i}: sets slot {slot} after copying blocks "
                    f"[{first}, {first + n}), polled by {sorted(pollers)}")


@pytest.mark.parametrize("group", _GROUPS)
def test_a2a_gemm_gfx950_golden(snapshot, group):
    """Order-invariant golden: pin {basename, err} for every emitted A2AGemm kernel."""
    digest = sorted(
        (
            {"basename": b, "err": e}
            for (b, _s, e) in emit_kernels_from_config(_CONFIG, limit=_LIMIT, arch=_ARCH,
                                                       size_group_index=group)
        ),
        key=lambda d: d["basename"],
    )
    assert digest == snapshot



_GL2_MI = {128: [16, 16, 32, 1, 1, 4, 4, 2, 2], 256: [16, 16, 32, 1, 1, 8, 8, 2, 2]}
_GL2_CLUSTERS = [[1, 1], [2, 1], [2, 2], [1, 3], [3, 1], [3, 2]]
# (MT, PGR, PrefetchGL2, ClusterDim, DepthU)
_GL2_KEYS = [(mt, pgr, gl2, tuple(cl), 64) for mt in _GL2_MI for cl in _GL2_CLUSTERS
             for pgr in (0, 1, 2) if pgr > 0 or cl == [1, 1] for gl2 in (1, 2)]
_GL2_KEYS += [(128, pgr, 2, tuple(cl), 128) for cl in ([1, 1], [2, 2]) for pgr in (0, 1, 2)
              if pgr > 0 or cl == [1, 1]]
_GL2_SWITCHES = {0: {"exit"}, 1: {"exit", "skip"}, 2: {"exit", "skip", "prologue"}}


def _gl2_sources(path, pins):
    config = yaml.safe_load(open(_CONFIG_1250))
    group = config["BenchmarkProblems"][0]
    del group[1]
    forks = group[1]["ForkParameters"]
    group[1]["ForkParameters"] = [f for f in forks if not pins.keys() & f.keys()] + [{k: v} for k, v in pins.items()]
    path.write_text(yaml.safe_dump(config))
    sources = {}
    for base, src, err in emit_kernels_from_config(str(path), limit=None, arch=_ARCH_1250):
        assert err == 0, base
        info = kernel_info(src)
        sources[info["mt"], info["pgr"], info["gl2"], info["cluster"], info["depth_u"]] = src
    return sources


@pytest.fixture(scope="module")
def gl2_sources(tmp_path_factory):
    """(MT, PGR, PrefetchGL2, ClusterDim, DepthU) -> source of the gfx1250 A2AGemm kernel."""
    root = tmp_path_factory.mktemp("a2a_gemm_gl2")
    sources = _gl2_sources(root / "gl2.yaml", {
        "MatrixInstruction": list(_GL2_MI.values()), "PrefetchGlobalRead": [0, 1, 2],
        "PrefetchGL2": [1, 2], "ClusterDim": _GL2_CLUSTERS})
    sources.update(_gl2_sources(root / "du128.yaml", {
        "MatrixInstruction": [_GL2_MI[128]], "DepthU": [128], "PrefetchGlobalRead": [0, 1, 2],
        "PrefetchGL2": [2], "ClusterDim": [[1, 1], [2, 2]]}))
    assert sorted(sources) == sorted(_GL2_KEYS)
    return sources


@pytest.mark.parametrize("key", _GL2_KEYS, ids=lambda k: "MT%d-PGR%d-GL2%d-%dx%d-DU%d" % (*k[:3], *k[3], k[4]))
def test_a2a_gemm_gfx1250_gl2_prefetch_trajectory(gl2_sources, key):
    """Executes the kernel's scalar path through every segment switch. Each prefetch window lies in
    the segment being read, no prefetch falls in a switch or in the pre-loop block after one, and the
    K tile follows the plain GEMM's stream and then the clamped tile_init stream."""
    found, kinds = sweep(gl2_sources[key])
    assert not found, f"{len(found)} violations, first: {found[:3]}"
    assert kinds == _GL2_SWITCHES[key[1]], f"switch positions taken: {sorted(kinds)}"


def _mutate(src, name):
    if name == "unclamped_tile_init":
        out = re.sub(r"^s_min_u32 (s\d+), \1, s\d+\s+// <This", r"s_mov_b32 \1, \1 // <This", src, flags=re.M)
    elif name == "one_tile_late":
        out = re.sub(r"^(s_cmp_le_u32 s\[sgprLoopCounterL\], )(\w+)(\s+// counterL<=)",
                     lambda m: m.group(1) + str(int(m.group(2), 0) - 1) + m.group(3), src, flags=re.M)
        out = re.sub(r"^(s_sub_u32 s81, s82, )(\d+)(\s+// last K tile)",
                     lambda m: m.group(1) + str(int(m.group(2)) - 1) + m.group(3), out, flags=re.M)
    else:
        line = "global_prefetch_b8 v[vgprGL2PrefetchAddrB_0-256], s[sgprGL2PrefetchBaseB:sgprGL2PrefetchBaseB+1] th:TH_LOAD_NT scope:SCOPE_SE\n"
        out = re.sub(r"^(s_cbranch_scc1 label_A2ALastSegment.*\n)", lambda m: m.group(1) + line, src, flags=re.M)
    assert out != src, name
    return out


@pytest.mark.parametrize("name, key, n", [
    ("unclamped_tile_init", (128, 2, 2, (1, 1), 64), 2),
    ("unclamped_tile_init", (128, 2, 2, (1, 1), 128), 1),
    ("one_tile_late", (128, 2, 2, (1, 1), 64), 3),
    ("one_tile_late", (128, 2, 2, (1, 1), 128), 3),
    ("prefetch_before_flag", (128, 2, 2, (1, 1), 64), 3),
    ("prefetch_before_flag", (128, 1, 2, (1, 1), 128), 3),
    ("prefetch_before_flag", (128, 1, 1, (1, 1), 64), 3),
])
def test_a2a_gemm_gfx1250_gl2_prefetch_trajectory_detects_mutants(gl2_sources, name, key, n):
    found, _kinds = sweep(_mutate(gl2_sources[key], name), ns=[n])
    assert found, f"{name} at n={n} went unnoticed"
