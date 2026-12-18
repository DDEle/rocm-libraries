# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused AG+GEMM (FusedA2A: AGGemm) emitted-assembly checks of the prologue enqueue, the band wait
and B base, and the exit tally and drain."""

import functools
import os
import re

import pytest

from config_harness import assert_assembles, emit_kernels_from_config
from test_fused_rs_remap_gfx1250_char import _emit as _emit_rs
from tensilelite.Components.FusedA2ALayout import (
    FUSED_A2A_AGGEMM_DONE_OFFSET, FUSED_A2A_COUNTER3_OFFSET, FUSED_A2A_CURSOR_BYTES, FUSED_A2A_MAX_RANKS)

pytestmark = pytest.mark.unit

_ARCH = "gfx1250"
_CONFIG = os.path.normpath(os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, "common", "comm", "gfx1250", "ag_gemm.yaml"))
_MAX_SGPR, _MAX_VGPR = 106, 1024
_BARRIER_COMMENT = "fused-AG SDMA handshake sync: band arrived"
# ATOMIC DW0 and COPY_SUBWIN DW12 with their scope fields at SCOPE_SYS.
_PACKET_CONSTANTS = ("0x1e30000a", "0xc0c0000")
_MEMORY = ("s_load", "s_store", "s_atomic", "global_", "buffer_", "s_barrier", "tensor_")


@functools.cache
def _emit(group, cluster_dim):
    results = emit_kernels_from_config(_CONFIG, limit=8, arch=_ARCH,
                                       cluster_dim=list(cluster_dim) if cluster_dim else None,
                                       size_group_index=group)
    assert results and all(err == 0 for _b, _s, err in results), [(b, e) for b, _s, e in results]
    return results


def _first(lines, pred, start=0):
    return next(i for i in range(start, len(lines)) if pred(lines[i]))


def _code(line):
    return line.split("//")[0].strip()


def _barriers_before_first_load(lines):
    """The workgroup and cluster barrier instructions between label_GSU_1 and the first tensor_load_to_lds."""
    start = _first(lines, lambda ln: ln.startswith("label_GSU_1:"))
    stop = _first(lines, lambda ln: ln.startswith("tensor_load_to_lds"), start)
    return [_code(ln) for ln in lines[start:stop] if ln.startswith("s_barrier_")]


def _check_enqueue(base, src, ck):
    lines = src.splitlines()
    where = f"Kernel {base!r}"
    begin = _first(lines, lambda ln: "// fused-AG enqueue: begin" in ln)
    end = _first(lines, lambda ln: "fused-AG enqueue: end" in ln, begin)
    wait = _first(lines, lambda ln: "// fused-AG wait: begin" in ln)
    assert begin < end < wait, f"{where}: the enqueue is not before the wait"
    window = [ln for ln in lines[begin:end + 1] if _code(ln)]

    first_memory = _first(window, lambda ln: _code(ln).startswith(_MEMORY))
    assert "myRank, W" in window[first_memory], f"{where}: first memory access {window[first_memory]!r}"
    early = window[:first_memory]
    assert all(_code(ln).startswith("s_") for ln in early), f"{where}: a non-scalar instruction before myRank, W"
    exits = [ln for ln in early if _code(ln).startswith("s_cbranch") and "label_ag_enqueue_exit" in ln]
    assert len(exits) == (4 if ck > 1 else 3) and len(early) == 2 * len(exits), (
        f"{where}: {len(early)} instructions, {len(exits)} exits")

    loops = [i for i, ln in enumerate(window) if _code(ln).startswith("label_ag_enqueue_queue_loop")]
    back = [i for i, ln in enumerate(window) if "next queue" in ln and _code(ln).startswith("s_cbranch")]
    assert len(loops) == 1 and len(back) == 1 and loops[0] < back[0], f"{where}: one queue loop"
    gate = _first(window, lambda ln: "wave without a queue?" in ln)
    assert "s[sgprFusedAGShares]" in window[gate] and gate < loops[0], f"{where}: wave gate {window[gate]!r}"
    sources = [i for i, ln in enumerate(window) if _code(ln).startswith("label_ag_enqueue_source_loop")]
    next_source = [i for i, ln in enumerate(window) if "next source" in ln and _code(ln).startswith("s_cbranch")]
    assert len(sources) == 1 and len(next_source) == 1 and loops[0] < sources[0] < next_source[0] < back[0], (
        f"{where}: one source loop inside the queue loop")
    atomics = [i for i, ln in enumerate(window) if _code(ln).startswith("global_atomic")]
    assert loops[0] < min(atomics) and not [i for i in atomics if sources[0] < i < next_source[0]], (
        f"{where}: a cursor atomic outside the queue loop or inside the source loop")
    for comment, opcode in (("rect_y = share's rows", "v_mov_b32"), ("ATOMIC DW3: 1 << (band * Q + i)", "v_lshlrev_b32")):
        at = [i for i, ln in enumerate(window) if comment in ln]
        assert len(at) == 1 and _code(window[at[0]]).startswith(opcode) and loops[0] < at[0] < sources[0], (
            f"{where}: {comment!r} on lines {at}")
    missing = [c for c in _PACKET_CONSTANTS if c not in "\n".join(window)]
    assert not missing, f"{where}: missing {missing}"
    reciprocals = [_code(ln).rsplit(", ", 2)[1] for ln in window[loops[0]:sources[0]]
                   if _code(ln).startswith("s_cselect_b32")][-2:]
    assert reciprocals == ["32768", "21846"], f"{where}: share reciprocals {reciprocals}"
    masks = [i for i, ln in enumerate(window)
             if "lanes holding a band" in ln and _code(ln).startswith("s_mov_b32 exec_lo")]
    assert len(masks) == 2 and sources[0] < masks[0] and masks[1] < next_source[0], (
        f"{where}: COPY and ATOMIC stores")


def _check_wait(base, src, cluster_dim):
    lines = src.splitlines()
    where = f"Kernel {base!r}"
    begin = _first(lines, lambda ln: "// fused-AG wait: begin" in ln)
    end = _first(lines, lambda ln: "fused-AG wait: end" in ln, begin)
    load = _first(lines, lambda ln: ln.startswith("tensor_load_to_lds"))
    assert begin < end < load, f"{where}: the hook is not before the first tensor_load_to_lds"

    assert lines[begin].startswith("s_cmp_eq_u32 s[sgprFusedNShard], s[sgprSizeJ]"), f"{where}: one-rank test"
    assert lines[begin + 1].startswith("s_cbranch_scc1 label_ag_setup_base_end"), f"{where}: one-rank branch"

    queue = _first(lines, lambda ln: "// no queue to the source?" in ln, begin)
    direct = _first(lines, lambda ln: "// DIRECT_READ clear: wait for the band" in ln, begin)
    in_place = _first(lines, lambda ln: _code(ln).startswith("s_branch label_ag_setup_base_apply"), direct)
    remote = _first(lines, lambda ln: ln.startswith("label_ag_setup_base_remote"), in_place)
    assert begin < queue < direct < in_place < remote < end, f"{where}: queue and DIRECT_READ tests"
    assert not [ln for ln in lines[direct + 1:in_place] if _code(ln).startswith(_MEMORY)], (
        f"{where}: the in-place read touches memory")

    bits = _first(lines, lambda ln: "// fused-AG: band's share bits" in ln, begin)
    first = _code(lines[bits - 1]).split(", ")
    mask = _code(lines[bits]).split(", ")
    assert remote < bits < end and first[0].startswith("s_mul_i32") and first[2] == "s[sgprFusedAGShares]" \
        and mask[0].startswith("s_bfm_b32") and mask[1:] == ["s[sgprFusedAGShares]", first[0].split()[1]], (
            f"{where}: {lines[bits - 1]!r}, {lines[bits]!r}")

    barrier = _first(lines, lambda ln: _BARRIER_COMMENT in ln, begin)
    assert remote < barrier < end and lines[barrier - 1].startswith("s_barrier_signal"), f"{where}: barrier"
    inv = _first(lines, lambda ln: ln.startswith("global_inv scope:SCOPE_SYS"), begin)
    assert remote < inv < barrier, f"{where}: barrier before the invalidate"

    lo = _first(lines, lambda ln: "// B base delta (lo)" in ln, begin)
    hi = _first(lines, lambda ln: "// B base delta (hi)" in ln, begin)
    assert barrier < lo < hi < end, f"{where}: B descriptor delta"
    assert lines[lo].startswith("s_add_u32 s[sgprtdmBGroup0+2]"), f"{where}: descriptor address"

    prefetch = [i for i, ln in enumerate(lines)
                if ln.startswith(("global_prefetch_b8", "flat_prefetch_b8")) and "GL2PrefetchAddrB" in ln]
    added = [i for i in range(begin, end) if "GL2PrefetchAddrB" in lines[i] or "GL2PrefetchBaseB" in lines[i]]
    if prefetch:
        assert added and max(added) < min(prefetch), f"{where}: GL2 prefetch delta"
    else:
        assert not added, f"{where}: GL2 prefetch delta without a prefetch"

    if cluster_dim:
        reference = _barriers_before_first_load(next(s.splitlines() for _b, s, _e in _emit_rs(cluster_dim)))
        assert _barriers_before_first_load(lines) == reference, f"{where}: cluster barrier sequence"

    sgpr = int(re.search(r"\.amdhsa_next_free_sgpr (\d+)", src).group(1))
    vgpr = int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", src).group(1))
    assert sgpr <= _MAX_SGPR and vgpr <= _MAX_VGPR, f"{where}: {sgpr} SGPRs, {vgpr} VGPRs"


def _check_exit(base, src):
    lines = src.splitlines()
    where = f"Kernel {base!r}"
    begin = _first(lines, lambda ln: "// fused-AG exit: begin" in ln)
    end = _first(lines, lambda ln: ln.startswith("label_ag_exit_tally_end:"), begin)
    drain = _first(lines, lambda ln: "// fused-AG drain: begin" in ln, end)
    drain_end = _first(lines, lambda ln: ln.startswith("label_ag_drain_end:"), drain)
    tail = next(i for i in range(drain_end + 1, len(lines)) if not lines[i].startswith("s_prefetch_inst"))
    assert lines[tail].startswith("s_endpgm"), f"{where}: drain end"
    wait = _first(lines, lambda ln: "// fused-AG wait: begin" in ln)
    ends = [i for i in range(wait, len(lines)) if lines[i].startswith("s_endpgm")]
    assert ends == [tail], f"{where}: s_endpgm on lines {ends} bypasses the exit tally or the drain"

    to_end = [i for i, ln in enumerate(lines) if "label_KernelEnd" in ln and not ln.startswith("label_KernelEnd:")]
    assert to_end and min(to_end) > end, f"{where}: a branch to the kernel end precedes the tally"

    one_rank = [_code(ln) for ln in lines[begin:begin + 3]]
    assert one_rank[1].startswith("s_cmp_eq_u32 s[sgprFusedNShard], s[sgprSizeJ]"), f"{where}: one-rank test"
    assert one_rank[2] == "s_cbranch_scc1 label_ag_exit_tally_end", f"{where}: one-rank branch"
    assert not any(ln.startswith(("s_load", "s_barrier", "s_store", "global_", "buffer_"))
                   for ln in lines[begin:begin + 3]), f"{where}: one-rank path touches memory"
    assert lines[drain + 1].startswith("s_cbranch_scc1 label_ag_drain_end"), f"{where}: unarmed drain branch"

    tally = lines[begin:end]
    inc = [ln for ln in tally if ln.startswith("global_atomic_inc_u32")]
    assert len(inc) == 1 and f"offset:{FUSED_A2A_COUNTER3_OFFSET} " in inc[0], f"{where}: grid tally"
    clears = [ln for ln in tally if ln.startswith("global_store_b128")]
    offsets = [int(m.group(1)) if m else 0 for m in (re.search(r"offset:(\d+)", ln) for ln in clears)]
    assert offsets == list(range(0, FUSED_A2A_CURSOR_BYTES, 16)), f"{where}: cursor clears {offsets}"
    stores = [ln for ln in tally if ln.startswith("global_store_b32")]
    assert len(stores) == 2 and "offset:" not in stores[0] and "sgprAGDrainFlagPtr" in stores[0], (
        f"{where}: arrival bitmap store")
    assert f"offset:{FUSED_A2A_AGGEMM_DONE_OFFSET} " in stores[1], f"{where}: done store"
    assert any(f"s_mov_b32 exec_lo, {(1 << FUSED_A2A_MAX_RANKS) - 1}" in ln for ln in tally), f"{where}: arrival bitmap lanes"
    polls = [ln for ln in lines[drain:drain_end] if ln.startswith("global_")]
    assert len(polls) == 2 and all(f"offset:{FUSED_A2A_AGGEMM_DONE_OFFSET} " in ln for ln in polls), (
        f"{where}: done poll and clear")


@pytest.mark.parametrize("group", [0, 2])
def test_fused_ag_gfx1250_codegen(group):
    for base, src, _err in _emit(group, None):
        assert_assembles(src, base)
        _check_enqueue(base, src, 1)
        _check_wait(base, src, None)
        _check_exit(base, src)


@pytest.mark.parametrize("cluster_dim", [(2, 2), (2, 4)])
@pytest.mark.parametrize("group", [1, 3])
def test_fused_ag_gfx1250_cluster_codegen(group, cluster_dim):
    for base, src, _err in _emit(group, cluster_dim):
        assert_assembles(src, base)
        _check_enqueue(base, src, cluster_dim[1])
        _check_wait(base, src, cluster_dim)
        _check_exit(base, src)
