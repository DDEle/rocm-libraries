# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Executes the scalar path of a generated gfx1250 kernel on one wave, following its branches.

Vector registers are tracked on a sample of lanes; instructions the machine does not model write
a poison value that raises when it reaches a scalar register or a prefetch address.
`global_prefetch_b8` is recorded as an event. The flag poll, memory, TDM, WMMA and waits are stubs.
"""

import re
from dataclasses import dataclass

M32 = 0xFFFFFFFF
M64 = 0xFFFFFFFFFFFFFFFF
_POISON = object()
_NOOP = re.compile(r"(s_wait|s_nop|s_sleep|s_barrier|s_set_vgpr_msb|s_clause|s_delay_alu|s_setprio|"
                   r"s_prefetch|s_icache|tensor_|ds_|v_wmma|global_load|global_store|buffer_|"
                   r"s_sendmsg|s_dcache|s_wakeup|s_code_end|s_trap)")
_SPLIT = re.compile(r",(?![^\[]*\])")


@dataclass
class Event:
    pc: int
    tc: str
    base: int
    offsets: list
    counter: int
    flags: int


class Reg:
    __slots__ = ("kind", "lo", "n", "text")

    def __init__(self, kind, lo, n, text):
        self.kind, self.lo, self.n, self.text = kind, lo, n, text


class Program:
    def __init__(self, src):
        self.ops, self.labels, self.text, self.comments, self.syms_at = [], {}, [], [], {}
        self.switch_pcs = set()
        syms, meta = {}, False
        for line in src.splitlines():
            line = line.strip()
            if not line or line.startswith((";", "/")):
                continue
            if line.startswith(".amdgpu_metadata"):
                meta = True
            if meta:
                meta = not line.startswith(".end_amdgpu_metadata")
                continue
            body, _, comment = line.partition("//")
            body = body.strip()
            if body.startswith(".set "):
                name, _, expr = (x.strip() for x in body[5:].partition(","))
                syms[name] = None if expr == "UNDEF" else self._eval(expr, syms)
                continue
            if body.startswith("."):
                continue
            if body.endswith(":") or re.match(r"^label_\w+:", body):
                self.labels[body.split(":")[0]] = len(self.ops)
                self.syms_at[body.split(":")[0]] = {k: v for k, v in syms.items() if v is not None}
                continue
            self.ops.append(self._parse(body, syms))
            self.text.append(body)
            self.comments.append(comment)
            if "flag slot = flag row + segment" in comment:
                self.switch_pcs.add(len(self.ops) - 1)

    @staticmethod
    def _eval(expr, syms):
        env = {k: v for k, v in syms.items() if v is not None}
        try:
            return int(eval(expr, {"__builtins__": {}}, env))
        except Exception:
            return 0

    @staticmethod
    def _bank(kind, expr):
        m = re.search(r"-(\d+)$", expr)
        return int(m.group(1)) if kind == "v" and m and int(m.group(1)) % 256 == 0 else 0

    def _reg(self, tok, syms):
        m = re.fullmatch(r"([sv])\[([^\]:]+)(?::([^\]]+))?\]", tok) or re.fullmatch(r"([sv])(\d+)()", tok)
        if not m:
            return None
        kind, a, b = m.groups()
        lo = self._eval(a, syms) + self._bank(kind, a)
        hi = self._eval(b, syms) + self._bank(kind, b) if b else lo
        return Reg(kind, lo, hi - lo + 1, tok)

    def _parse(self, body, syms):
        parts = body.split(None, 1)
        op, rest = parts[0], parts[1] if len(parts) > 1 else ""
        args = []
        for tok in (t.strip() for t in _SPLIT.split(rest)) if rest else []:
            tok = re.sub(r"\s+(offset|scope|th|nv|glc|slc|dlc):\S+", "", tok).strip()
            reg = self._reg(tok, syms)
            if reg:
                args.append(reg)
            elif tok in ("vcc_lo", "exec_lo", "vcc", "exec", "null"):
                args.append(Reg("sp", 0, 1, tok))
            elif tok.startswith("label_"):
                args.append(tok)
            elif re.fullmatch(r"-?(0x[0-9a-fA-F]+|\d+)", tok):
                args.append(int(tok, 0))
            elif tok:
                args.append(self._eval(tok, syms))
        return op, args


class Machine:
    def __init__(self, prog, lanes, kernarg=None, poll=1):
        self.p, self.lanes, self.kernarg, self.poll = prog, list(lanes), kernarg or {}, poll
        self.s, self.v = {}, {}
        self.scc, self.vcc, self.exec = 0, 0, (1 << len(self.lanes)) - 1
        self.events, self.visited, self.pc, self.steps = [], [], 0, 0
        self.pcs_of, self.lenient, self.unseeded = {}, False, set()
        self.flags, self.cmp_counter, self.switches = 0, None, []
        for name, i in prog.labels.items():
            self.pcs_of.setdefault(i, []).append(name)

    def sym_reg(self, kind, idx, val):
        (self.s if kind == "s" else self.v)[idx] = val

    def set_s(self, idx, val, n=1):
        for k in range(n):
            self.s[idx + k] = (val >> (32 * k)) & M32

    def set_v(self, idx, vals):
        self.v[idx] = list(vals)

    def get_s(self, idx, n=1):
        out = 0
        for k in range(n):
            if idx + k not in self.s and self.lenient:
                self.unseeded.add(idx + k)
                self.s[idx + k] = 0
            if idx + k not in self.s:
                raise KeyError(f"s{idx + k} read before it was written at pc {self.pc}: {self.p.text[self.pc]}")
            out |= self.s[idx + k] << (32 * k)
        return out

    def rd(self, a, n=1):
        if isinstance(a, int):
            return a & (M32 if n == 1 else M64)
        if a.kind == "s":
            return self.get_s(a.lo, n)
        if a.text in ("vcc_lo", "vcc"):
            return self.vcc
        if a.text in ("exec_lo", "exec"):
            return self.exec
        raise ValueError(f"unsupported source {a.text} at {self.p.text[self.pc]}")

    def wr(self, a, val, n=1):
        if a.kind == "s":
            self.set_s(a.lo, val, n)
        elif a.text in ("vcc_lo", "vcc"):
            self.vcc = val
        elif a.text in ("exec_lo", "exec"):
            self.exec = val & ((1 << len(self.lanes)) - 1) if val != M32 else (1 << len(self.lanes)) - 1
        else:
            raise ValueError(f"unsupported dest {a.text} at {self.p.text[self.pc]}")

    def vec(self, a):
        if isinstance(a, int):
            return [a & M32] * len(self.lanes)
        if a.kind == "v":
            val = self.v.get(a.lo)
            if val is None:
                raise KeyError(f"v{a.lo} read before it was written at pc {self.pc}: {self.p.text[self.pc]}")
            return val
        return [self.rd(a)] * len(self.lanes)

    def run(self, start, stop=(), max_steps=2_000_000):
        pc = self.p.labels[start] if isinstance(start, str) else start
        stops = {self.p.labels[s] for s in stop}
        ops, n = self.p.ops, len(self.p.ops)
        while pc < n:
            if pc in stops:
                self.pc = pc
                return pc
            self.steps += 1
            if self.steps > max_steps:
                raise RuntimeError("step limit")
            for name in self.pcs_of.get(pc, ()):
                self.visited.append(name)
            if pc in self.p.switch_pcs:
                self.switches.append(pc)
            self.pc = pc
            op, a = ops[pc]
            pc = self._step(op, a, pc)
        return pc

    def _step(self, op, a, pc):
        if op == "s_endpgm":
            return len(self.p.ops)
        if op == "s_branch":
            return self.p.labels[a[0]]
        if op.startswith("s_cbranch_scc"):
            return self.p.labels[a[0]] if self.scc == (op[-1] == "1") * 1 else pc + 1
        if op == "s_setpc_b64":
            return self.p.labels[re.search(r"branch to (label_\w+)", self.p.comments[pc]).group(1)]
        if op == "global_prefetch_b8":
            self._prefetch(a, pc)
            return pc + 1
        if op == "s_cmp_le_u32" and a[0].kind == "s" and a[0].lo == self.counter_reg:
            self.cmp_counter = self.get_s(a[0].lo)
        fn = _SALU.get(op)
        if fn:
            fn(self, a)
        elif op.startswith("s_load"):
            self._sload(op, a, pc)
        elif op in _VEC:
            _VEC[op](self, a)
        elif _NOOP.match(op):
            pass
        elif op.startswith("v_"):
            self.v[a[0].lo] = _POISON
        else:
            raise NotImplementedError(f"{op} at pc {pc}: {self.p.text[pc]}")
        return pc + 1

    def _sload(self, op, a, pc):
        text = self.p.text[pc]
        n = {"s_load_b32": 1, "s_load_b64": 2, "s_load_b128": 4}[op]
        if "KernArgAddress" in text or "KernArgAddress" in str(a[1].text):
            off = a[2]
            if off not in self.kernarg:
                raise KeyError(f"kernarg {off:#x} not seeded: {text}")
            self.set_s(a[0].lo, self.kernarg[off], n)
        elif a[1].lo == self.poll_reg:
            self.set_s(a[0].lo, self.poll, n)
        else:
            raise NotImplementedError(f"scalar load at pc {pc}: {text}")

    poll_reg = None

    def _prefetch(self, a, pc):
        voff, sbase = self.vec(a[0]), a[1]
        if voff is _POISON or any(x is _POISON for x in voff):
            raise ValueError(f"poisoned prefetch offset at pc {pc}: {self.p.text[pc]}")
        tc = "A" if "PrefetchBaseA" in sbase.text or sbase.text == a[1].text and "BaseA" in sbase.text else "B"
        self.events.append(Event(pc, tc, self.get_s(sbase.lo, 2), list(voff),
                                 self.cmp_counter, len(self.switches)))

    counter_reg = None


def _sdst(fn):
    def run(m, a):
        val = fn(m, *[m.rd(x) for x in a[1:]])
        if val is not None:
            m.wr(a[0], val & M32)
    return run


def _flag(m, carry):
    m.scc = 1 if carry else 0


def _add(m, a, carry_in=False, sub=False, w=32):
    mask = M32 if w == 32 else M64
    x, y = m.rd(a[1], w // 32), m.rd(a[2], w // 32)
    c = m.scc if carry_in else 0
    res = x - y - c if sub else x + y + c
    if w == 32:
        m.scc = 1 if (res < 0 or res > mask) else 0
    m.wr(a[0], res & mask, w // 32)


def _cmp(pred):
    def run(m, a):
        m.scc = 1 if pred(m.rd(a[0]), m.rd(a[1])) else 0
    return run


def _signed(x):
    return x - (1 << 32) if x & 0x80000000 else x


def _sel(m, a, w=1):
    m.wr(a[0], m.rd(a[1], w) if m.scc else m.rd(a[2], w), w)


def _cmov(m, a, w=1):
    if m.scc:
        m.wr(a[0], m.rd(a[1], w), w)


def _shift(left, w):
    def run(m, a):
        x, sh = m.rd(a[1], w), m.rd(a[2]) & (63 if w == 2 else 31)
        res = (x << sh) if left else (x >> sh)
        m.wr(a[0], res & (M64 if w == 2 else M32), w)
        m.scc = 1 if res else 0
    return run


def _alu(fn):
    def run(m, a):
        res = fn(m.rd(a[1]), m.rd(a[2])) & M32
        m.wr(a[0], res)
        m.scc = 1 if res else 0
    return run


_SALU = {
    "s_mov_b32": lambda m, a: m.wr(a[0], m.rd(a[1])),
    "s_mov_b64": lambda m, a: m.wr(a[0], m.rd(a[1], 2), 2),
    "s_add_u32": lambda m, a: _add(m, a),
    "s_addc_u32": lambda m, a: _add(m, a, carry_in=True),
    "s_sub_u32": lambda m, a: _add(m, a, sub=True),
    "s_subb_u32": lambda m, a: _add(m, a, carry_in=True, sub=True),
    "s_add_i32": lambda m, a: _add(m, a),
    "s_sub_i32": lambda m, a: _add(m, a, sub=True),
    "s_add_u64": lambda m, a: _add(m, a, w=64),
    "s_sub_u64": lambda m, a: _add(m, a, sub=True, w=64),
    "s_mul_i32": lambda m, a: m.wr(a[0], (m.rd(a[1]) * m.rd(a[2])) & M32),
    "s_mul_hi_u32": lambda m, a: m.wr(a[0], (m.rd(a[1]) * m.rd(a[2])) >> 32),
    "s_lshl_b32": _shift(True, 1), "s_lshr_b32": _shift(False, 1),
    "s_lshl_b64": _shift(True, 2), "s_lshr_b64": _shift(False, 2),
    "s_and_b32": _alu(lambda x, y: x & y), "s_or_b32": _alu(lambda x, y: x | y),
    "s_xor_b32": _alu(lambda x, y: x ^ y),
    "s_min_u32": lambda m, a: (m.wr(a[0], min(m.rd(a[1]), m.rd(a[2]))), _flag(m, m.rd(a[1]) < m.rd(a[2]))),
    "s_max_u32": lambda m, a: (m.wr(a[0], max(m.rd(a[1]), m.rd(a[2]))), _flag(m, m.rd(a[1]) > m.rd(a[2]))),
    "s_cselect_b32": _sel, "s_cselect_b64": lambda m, a: _sel(m, a, 2),
    "s_cmov_b32": _cmov, "s_cmov_b64": lambda m, a: _cmov(m, a, 2),
    "s_cmp_eq_u32": _cmp(lambda x, y: x == y), "s_cmp_lg_u32": _cmp(lambda x, y: x != y),
    "s_cmp_gt_u32": _cmp(lambda x, y: x > y), "s_cmp_ge_u32": _cmp(lambda x, y: x >= y),
    "s_cmp_lt_u32": _cmp(lambda x, y: x < y), "s_cmp_le_u32": _cmp(lambda x, y: x <= y),
    "s_cmp_eq_i32": _cmp(lambda x, y: _signed(x) == _signed(y)),
    "s_cmp_lg_i32": _cmp(lambda x, y: _signed(x) != _signed(y)),
    "s_cmp_gt_i32": _cmp(lambda x, y: _signed(x) > _signed(y)),
    "s_cmp_ge_i32": _cmp(lambda x, y: _signed(x) >= _signed(y)),
    "s_cmp_lt_i32": _cmp(lambda x, y: _signed(x) < _signed(y)),
    "s_cmp_le_i32": _cmp(lambda x, y: _signed(x) <= _signed(y)),
    "s_bitcmp1_b32": lambda m, a: _flag(m, (m.rd(a[0]) >> (m.rd(a[1]) & 31)) & 1),
    "s_bitcmp0_b32": lambda m, a: _flag(m, not (m.rd(a[0]) >> (m.rd(a[1]) & 31)) & 1),
    "s_getpc_b64": lambda m, a: m.wr(a[0], 0, 2),
}


def _lanes(fn):
    def run(m, a):
        srcs = [m.vec(x) for x in a[1:]]
        if any(s is _POISON for s in srcs):
            m.v[a[0].lo] = _POISON
            return
        old = m.v.get(a[0].lo)
        old = old if isinstance(old, list) else [0] * len(m.lanes)
        m.v[a[0].lo] = [fn(*xs) & M32 if m.exec >> i & 1 else old[i]
                        for i, xs in enumerate(zip(*srcs))]
    return run


def _vcmp(pred):
    def run(m, a):
        srcs = [m.vec(x) for x in a[1:]]
        if any(s is _POISON for s in srcs):
            raise ValueError(f"poisoned compare at {m.p.text[m.pc]}")
        m.vcc = sum(1 << i for i, xs in enumerate(zip(*srcs)) if pred(*xs))
    return run


def _cndmask(m, a):
    x, y = m.vec(a[1]), m.vec(a[2])
    if _POISON in (x, y):
        m.v[a[0].lo] = _POISON
        return
    mask = m.rd(a[3])
    m.v[a[0].lo] = [y[i] if mask >> i & 1 else x[i] for i in range(len(m.lanes))]


def _readfirstlane(m, a):
    src = m.vec(a[1])
    if src is _POISON:
        raise ValueError(f"poisoned readfirstlane at {m.p.text[m.pc]}")
    m.wr(a[0], src[(m.exec & -m.exec).bit_length() - 1])


_VEC = {
    "v_mov_b32": _lanes(lambda x: x),
    "v_add_nc_u32": _lanes(lambda x, y: x + y), "v_add_u32": _lanes(lambda x, y: x + y),
    "v_sub_nc_u32": _lanes(lambda x, y: x - y), "v_sub_u32": _lanes(lambda x, y: x - y),
    "v_mul_lo_u32": _lanes(lambda x, y: x * y), "v_mul_hi_u32": _lanes(lambda x, y: (x * y) >> 32),
    "v_lshlrev_b32": _lanes(lambda s, x: x << (s & 31)), "v_lshrrev_b32": _lanes(lambda s, x: x >> (s & 31)),
    "v_and_b32": _lanes(lambda x, y: x & y), "v_or_b32": _lanes(lambda x, y: x | y),
    "v_min_u32": _lanes(min), "v_max_u32": _lanes(max),
    "v_cmp_gt_u32": _vcmp(lambda x, y: x > y), "v_cmp_ge_u32": _vcmp(lambda x, y: x >= y),
    "v_cmp_lt_u32": _vcmp(lambda x, y: x < y), "v_cmp_le_u32": _vcmp(lambda x, y: x <= y),
    "v_cmp_eq_u32": _vcmp(lambda x, y: x == y), "v_cmp_ne_u32": _vcmp(lambda x, y: x != y),
    "v_cndmask_b32": _cndmask, "v_readfirstlane_b32": _readfirstlane,
}


UA, UB, GB = 0x1_0000_0000, 0x3_0000_0000, 0x5_0000_0000


def kernel_info(src):
    name = re.search(r"^\.globl (\S+)", src, re.M).group(1)
    wg = re.search(r"_WG(\d+)_(\d+)_(\d+)_", name)
    return dict(pgr=int(re.search(r"_PGR(\d)_", name).group(1)),
                gl2=int((re.search(r"_PGL(\d)_", name) or [0, 0])[1]),
                mt=int(re.search(r"_MT(\d+)x", name).group(1)),
                depth_u=int(re.search(r"x(\d+)_MI", name).group(1)),
                cluster=tuple(int(x) for x in re.search(r"_CD(\d+)_(\d+)_", name).groups()),
                threads=int(wg.group(1)) * int(wg.group(2)) * int(wg.group(3)))


def trace(prog, info, *, W, rank, n, wg, M, N, parity=0):
    """Runs one wave of work-group `wg` from the prefetch address set-up through every round."""
    mt, tb = info["mt"], info["depth_u"] * 2
    kl = info["depth_u"] * n
    ldA, ldB = W * kl, kl
    lanes = sorted({x for x in (0, 1, 2, 31, 32, 33, 63, 64, 95, 96, 127, info["threads"] // 2,
                                info["threads"] - 1) if x < info["threads"]})
    m = Machine(prog, lanes, kernarg={0x200: rank})
    s1, s2 = prog.syms_at["label_WGM"], prog.syms_at["label_A2ASkipEnqueue"]
    m.counter_reg = s2["sgprLoopCounterL"]
    for name, val in dict(sgprWorkGroup0=wg[0], sgprWorkGroup1=wg[1], sgprWorkGroup2=0, sgprGSU=1,
                          sgprGSUSumIdx=0, sgprSizeI=M, sgprSizeJ=N, sgprStrideA0I=ldA,
                          sgprStrideB1J=ldB, sgprStrideAK=0, sgprStrideBK=0, sgprArgType=0,
                          sgprSizeL=W * kl).items():
        m.set_s(s1[name], val)
    m.set_s(s1["sgprAddressA"], UA, 2)
    m.set_s(s1["sgprAddressB"], UB, 2)
    m.set_v(s1["vgprSerial"], lanes)
    m.run("label_WGM", stop=["label_TDMInitA"])
    tileB = wg[1] * mt * ldB * 2
    tileA = wg[0] * mt * ldA * 2
    m.lenient = True
    m.set_s(s2["sgprAddressB"], GB, 2)
    m.set_s(s2["sgprA2ATileBaseA"], tileB, 2)
    m.set_v(0, [UB & M32] * len(lanes))
    m.set_v(1, [UB >> 32] * len(lanes))
    for name, val in dict(sgprA2AW=W, sgprA2AShardCounter=0, sgprA2AShardIdx=1, sgprA2AFeatIdx=rank,
                          sgprA2AKLocal=kl, sgprWaveIdx=parity, sgprtdmABIncs=tb,
                          sgprStaggerUIter=M32, sgprGlobalReadIncsA=tb,
                          sgprGlobalReadIncsB=tb, sgprStaggerU=0).items():
        if name in s2:
            m.set_s(s2[name], val)
    desc = (UB + tileB) if parity else (UA + tileA)
    m.set_s(s2["sgprtdmAGroup0"] + 2, desc & M32)
    m.set_s(s2["sgprtdmAGroup0"] + 3, desc >> 32)
    m.set_s(s2["sgprFusedCounterPtr"], 0x7000, 2)
    m.poll_reg = s2["sgprFusedCounterPtr"]
    m.run("label_A2ASkipEnqueue", stop=["label_A2ALastSegment"])
    return m


def switch_ranges(prog):
    """pc ranges of the segment switches: from the last-segment test to the flag-ready label."""
    ends = sorted(i for k, i in prog.labels.items() if k.startswith("label_A2AFlagReady"))
    out = []
    for pc in sorted(prog.switch_pcs):
        begin = max(j for j in range(pc) if "last segment?" in prog.comments[j])
        out.append((begin, next(e for e in ends if e > pc)))
    return out


def problems(prog, m, info, *, W, rank, n, wg, cluster, M, N):
    p, g, mt = info["pgr"], info["gl2"], info["mt"]
    e = -(-256 // (info["depth_u"] * 2)) - 1
    tb = info["depth_u"] * 2
    kl = info["depth_u"] * n
    seg = N * kl * 2
    ldA = W * kl
    cbA, cbB = wg[0] - wg[0] % cluster[0], wg[1] - wg[1] % cluster[1]
    out, lab = [], prog.labels
    ranges = switch_ranges(prog)
    gathered = (GB, GB + W * seg)
    pre = lab["label_Skip_GL2"]
    pre_tiles = {"A": [], "B": []}
    for ev in m.events:
        r = ev.flags
        where = f"{ev.tc} event pc {ev.pc} round {r} counter {ev.counter}"
        if any(lo <= ev.pc <= hi for lo, hi in ranges):
            out.append(f"{where}: prefetch between a switch entry and its flag-ready label")
        s = (r - 1) % (W - 1) + 1 if r else 0
        moved = r and n - 1 - e >= 0
        feat = (rank + s) % W if r else rank
        if ev.tc == "A":
            origin = UA + cbA * mt * ldA * 2 + feat * kl * 2
            bad = [a for a in (ev.base + o for o in ev.offsets)
                   if not (UA <= (a & ~255) and a + 256 <= UA + M * ldA * 2 + 256 - 2 * info["depth_u"])]
            if bad:
                out.append(f"{where}: A window [{bad[0] & ~255:#x}, {bad[0] + 256:#x}) outside user A")
        else:
            origin = (GB + s * seg if moved else UB + rank * seg) + cbB * mt * kl * 2
            for a in (ev.base + o for o in ev.offsets):
                lo, hi = a & ~255, a + 256
                ok = (GB + s * seg <= lo and hi <= GB + (s + 1) * seg) if moved else (
                    hi <= gathered[0] or lo >= gathered[1])
                if not ok:
                    out.append(f"{where}: B window [{lo:#x}, {hi:#x}) escapes "
                               f"[{GB + s * seg:#x}, {GB + (s + 1) * seg:#x}) "
                               f"{'(segment %d)' % s if moved else '(not a gathered segment)'}")
                    break
        if r and ev.pc < pre:
            out.append(f"{where}: pre-loop prefetch after a segment switch")
        if r and not moved:
            continue
        if (ev.base - origin) % tb:
            out.append(f"{where}: base {ev.base:#x} is not on a tile of {origin:#x}")
            continue
        tile = (ev.base - origin) // tb
        if ev.pc < pre:
            pre_tiles[ev.tc].append(tile)
            continue
        want = 0 if (n <= p + e and not r) else min(n + p + g - ev.counter, n - 1 - e)
        if tile != want:
            out.append(f"{where}: prefetches K tile {tile}, expected {want}")
    want = [t for t, need in ((p, n > p + e), (p + 1, g == 2 and n > p + 1 + e)) if need and g]
    for tc, tiles in pre_tiles.items():
        tiles = [t for i, t in enumerate(tiles) if i == 0 or t != tiles[i - 1]]
        if tiles != want:
            out.append(f"{tc}: pre-loop prefetches K tiles {tiles}, expected {want}")
    return out


def switch_kind(prog, pc):
    if pc < prog.labels["label_openLoopL"]:
        return "prologue"
    return "exit" if pc < prog.labels["label_LoopSkipL"] else "skip"


def sweep(src, worlds=(2, 4, 8), ns=range(1, 9)):
    """(problems, switch kinds taken) over world size, K tiles per segment, rank and the work-groups
    of the first and the partial last cluster."""
    info, prog = kernel_info(src), Program(src)
    cl, mt = info["cluster"], info["mt"]
    M, N = 2 * cl[0] * mt + 40, 2 * cl[1] * mt + 40
    wgs = {(0, 0), (cl[0] - 1, cl[1] - 1), (2 * cl[0], 2 * cl[1]), (2 * cl[0], 0), (0, 2 * cl[1]),
           (cl[0] > 1, cl[1] > 1)}
    out, kinds = [], set()
    for W in worlds:
        for n in ns:
            for rank in sorted({0, W - 1}):
                for wg in sorted(wgs):
                    m = trace(prog, info, W=W, rank=rank, n=n, wg=wg, M=M, N=N)
                    kinds |= {switch_kind(prog, pc) for pc in m.switches}
                    out += [f"W={W} n={n} rank={rank} wg={wg}: {x}" for x in
                            problems(prog, m, info, W=W, rank=rank, n=n, wg=wg, cluster=cl, M=M, N=N)]
    return out, kinds
