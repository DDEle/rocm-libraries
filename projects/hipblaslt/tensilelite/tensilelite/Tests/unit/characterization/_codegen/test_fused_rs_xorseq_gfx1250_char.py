# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused GEMM+RS PUSH order: the emitted remap executed for every work-group, default and GEMMRS_EXP=xorseq;
with bandq, the queue of every COPY and the outbound count."""

import re

import pytest

from config_harness import assert_assembles, emit_kernels_from_config
from test_fused_rs_remap_gfx1250_char import _ARCH, _FUSED_RS

pytestmark = pytest.mark.unit

_FIRST = "FusedMyRank, FusedW"
_LAST = ("FusedRSDst = dst if PUSH else -1", "WorkGroup1 = band * Ck + peer y", "WorkGroup0 = m * Cs + peer x")
_SKIP = ("s_set_vgpr_msb", "s_wait_", "s_nop", "s_delay_alu")
_M32 = 0xFFFFFFFF
_ALU = {
    "s_add_u32": lambda a, b: a + b, "s_sub_u32": lambda a, b: a - b, "s_mul_i32": lambda a, b: a * b,
    "s_and_b32": lambda a, b: a & b, "s_xor_b32": lambda a, b: a ^ b, "s_max_u32": max,
    "s_lshl_b32": lambda a, b: a << (b & 31), "s_lshr_b32": lambda a, b: a >> (b & 31),
    "v_mul_lo_u32": lambda a, b: a * b, "v_sub_nc_u32": lambda a, b: a - b, "v_add_nc_u32": lambda a, b: a + b,
}
_CMP = {
    "s_cmp_lt_u32": lambda a, b: a < b, "s_cmp_ge_u32": lambda a, b: a >= b, "s_cmp_eq_u32": lambda a, b: a == b,
    "v_cmp_ge_u32": lambda a, b: a >= b,
}


def _emit(monkeypatch, exp, cluster_dim):
    monkeypatch.setenv("GEMMRS_EXP", exp)
    results = emit_kernels_from_config(_FUSED_RS, limit=8, arch=_ARCH, cluster_dim=cluster_dim,
                                       size_group_index=1 if cluster_dim else 0)
    assert results and all(err == 0 for _b, _s, err in results), [(b, e) for b, _s, e in results]
    return results


def _remap(src):
    """(opcode, operands) of the remap, the FusedMyRank / FusedW load first."""
    lines = [(code.strip(), comment.strip()) for code, _, comment in (ln.partition("//") for ln in src.splitlines())]
    first = next(i for i, (code, comment) in enumerate(lines) if comment == _FIRST and code.startswith("s_load_b64"))
    last = max(i for i, (code, comment) in enumerate(lines) if code and comment in _LAST)
    window = [code.partition(" ") for code, _c in lines[first:last + 1] if code and not code.startswith(_SKIP)]
    return [(op, [o.strip() for o in ops.split(",")]) for op, _, ops in window]


def _run(insts, rank, world, **named):
    """The registers after the remap in the work-group with the given named SGPRs."""
    lo, hi = map(int, re.fullmatch(r"s\[(\d+):(\d+)\]", insts[0][1][0]).groups())
    reg = {f"s{lo}": rank, f"s{hi}": world, "exec_lo": _M32}
    reg.update({f"s[sgpr{k}]": v for k, v in named.items()})
    return _execute(insts[1:], reg)


def _execute(insts, reg):
    scc = False

    def val(tok):
        return reg[tok] if tok in reg else int(tok, 0) & _M32

    for op, ops in insts:
        d, s = ops[0], ops[1:]
        if op.startswith("s_load"):
            continue
        if op.startswith("s_cmp"):
            scc = _CMP[op](val(d), val(s[0]))
        elif op in _CMP:
            reg[d] = _M32 if _CMP[op](val(s[0]), val(s[1])) else 0
        elif op == "v_add_nc_u32" and not reg["exec_lo"]:
            continue
        elif op in ("s_mov_b32", "v_readfirstlane_b32", "v_cvt_f64_u32"):
            reg[d] = val(s[0])
        elif op == "v_rcp_f64":
            reg[d] = 1.0 / reg[s[0]]
        elif op == "v_mul_f64":
            reg[d] = reg[s[0]] * reg[s[1]]
        elif op == "v_cvt_u32_f64":
            reg[d] = int(reg[s[0]])
        elif op == "s_cselect_b32":
            reg[d] = val(s[0]) if scc else val(s[1])
        else:
            reg[d] = _ALU[op](val(s[0]), val(s[1])) & _M32
    return reg


def _owners(exp, rank, world, seg_bands):
    """(owner, band in the segment) of every PUSH band, in dispatch order."""
    if exp == "xorseq":
        steps = [rank ^ k for k in (*range(2, world), 1)] if world > 1 else []
        return [(o, b) for o in steps for b in range(seg_bands)]
    return [((rank + 1 + o) % world, b) for b in range(seg_bands) for o in range(world - 1)]


@pytest.mark.parametrize("exp", ["", "xorseq"])
@pytest.mark.parametrize("cluster_dim", [None, (2, 2), (2, 4)])
def test_fused_rs_gfx1250_push_order(cluster_dim, exp, monkeypatch):
    units = 3
    cs, ck = cluster_dim or (1, 1)
    for base, src, _err in _emit(monkeypatch, exp, cluster_dim):
        assert_assembles(src, base)
        insts = _remap(src)
        for world, seg_bands in ((1, 2), (2, 3), (4, 2), (8, 1), (8, 2)):
            n0, n1 = units * cs, world * seg_bands * ck
            for rank in range(world):
                bands = [(o, o * seg_bands + b) for o, b in _owners(exp, rank, world, seg_bands)]
                bands += [(_M32, rank * seg_bands + b) for b in range(seg_bands)]
                for wg1 in range(n1):
                    for wg0 in range(n0):
                        reg = _run(insts, rank, world, NumWorkGroups0=n0, NumWorkGroups1=n1, WorkGroup0=wg0,
                                   WorkGroup1=wg1)
                        q, m = divmod((wg1 // ck) * units + wg0 // cs, units)
                        dst, band = bands[q]
                        want = (dst, m * cs + wg0 % cs, band * ck + wg1 % ck)
                        got = tuple(reg[f"s[sgpr{r}]"] for r in ("FusedRSDst", "WorkGroup0", "WorkGroup1"))
                        assert got == want, f"{base}: W={world} rank={rank} segBands={seg_bands} wg=({wg0}, {wg1})"


_BANDQ = "GEMMRS_EXP bandq: "
# One of each per emitted COPY / outbound SDMA ATOMIC.
_COPY = "fused-RS COPY: srcBase = D + src offset"
_OUTBOUND = "outbound counter lo = peer_flagPtr[my_rank]"


def _queue_blocks(src):
    """{comment: (opcode, operands)} of every COPY's queue choice, in emission order."""
    blocks = []
    for ln in src.splitlines():
        code, _, comment = (p.strip() for p in ln.partition("//"))
        if comment.startswith(_BANDQ):
            if comment == _BANDQ + "FusedW":
                blocks.append([])
            op, _, ops = code.partition(" ")
            blocks[-1].append((comment[len(_BANDQ):], op, [o.strip() for o in ops.split(",")]))
    return blocks


@pytest.mark.parametrize("cluster_dim", [None, (2, 2)])
def test_fused_rs_gfx1250_band_queues(cluster_dim, monkeypatch):
    for base, src, _err in _emit(monkeypatch, "xorseq,bandq", cluster_dim):
        assert_assembles(src, base)
        blocks = _queue_blocks(src)
        assert blocks and len(blocks) == src.count(_COPY), base
        for block in blocks:
            by_comment = {c: ops for c, _op, ops in block}
            world_reg = by_comment["FusedW"][0]
            rank_reg = by_comment["k = dst ^ myRank"][2]
            band_reg = by_comment["b = band - dst * segBands"][1]
            insts = [(op, ops) for _c, op, ops in block]
            for world, seg_bands in ((2, 2), (4, 2), (8, 1), (8, 2), (8, 5), (8, 32)):
                for rank in range(world):
                    issued = []
                    for dst, b in _owners("xorseq", rank, world, seg_bands):
                        reg = _execute(insts, {
                            world_reg: world, rank_reg: rank, band_reg: dst * seg_bands + b,
                            "s[sgprFusedRSDst]": dst, "s[sgprFusedTokenTiles]": seg_bands})
                        queue, rem = divmod(reg["s[sgprFusedPeerGroupPtr]"], 48)
                        assert rem == 0 and queue != rank and queue < world, f"{base}: queue {queue} rem {rem}"
                        issued.append((dst, queue))
                    cross = [q for dst, q in issued if dst != rank ^ 1]
                    want = [rank ^ k for k in range(2, world)]
                    assert cross == [want[i % len(want)] for i in range(len(cross))], f"{base}: W={world} rank={rank}"
                    assert {q for dst, q in issued if dst == rank ^ 1} == {rank ^ 1}, f"{base}: same-card queue"


@pytest.mark.parametrize("cluster_dim", [None, (2, 2)])
def test_fused_rs_gfx1250_band_queues_outbound(cluster_dim, monkeypatch):
    for base, src, _err in _emit(monkeypatch, "xorseq,bandq", cluster_dim):
        copies = src.count(_COPY)
        assert src.count(_OUTBOUND) == copies > 0, base
        assert src.count("cursor pair byte offset = queue * 16") == 2 * copies, f"{base}: a cursor of another queue"
        assert "cursor pair byte offset = dst_rank * 16" not in src, base
        assert "old2 = atomic_inc(counter2[dst_rank])" not in src, f"{base}: per-owner tail election"
        assert src.count("outbound target = (W - 1) * segBands") == src.count("outbound target = W - 1") > 0, base
