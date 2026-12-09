# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused AG+GEMM (FusedA2A: AGGemm) emitted-assembly checks of the prologue wait and B base."""

import os
import re

import pytest

import fused_rs_launch as L
from config_harness import emit_kernels_from_config
from tensilelite.Components.Signature import (
    FUSED_A2A_AGGEMM_DONE_OFFSET, FUSED_A2A_COUNTER3_OFFSET, FUSED_A2A_CURSOR_BYTES, FUSED_A2A_MAX_RANKS)

pytestmark = pytest.mark.unit

_CONFIG = os.path.join(L._COMM, "ag_gemm.yaml")
_MAX_SGPR, _MAX_VGPR = 106, 1024
_BARRIER_COMMENT = "fused-AG SDMA handshake sync: band arrived"


def _emit(group, cluster_dim):
    results = emit_kernels_from_config(_CONFIG, limit=8, arch=L.ARCH, cluster_dim=cluster_dim,
                                       size_group_index=group)
    assert results
    for base, _src, err in results:
        assert err == 0, base
    return results


def _first(lines, pred, start=0):
    return next(i for i in range(start, len(lines)) if pred(lines[i]))


def _barriers_before_first_load(lines):
    """The workgroup and cluster barrier instructions between label_GSU_1 and the first tensor_load_to_lds."""
    start = _first(lines, lambda ln: ln.startswith("label_GSU_1:"))
    stop = _first(lines, lambda ln: ln.startswith("tensor_load_to_lds"), start)
    return [ln.split("//")[0].strip() for ln in lines[start:stop] if ln.startswith("s_barrier_")]


def _check(base, src, cluster):
    lines = src.splitlines()
    where = f"Kernel {base!r}"
    begin = _first(lines, lambda ln: "// fused-AG wait: begin" in ln)
    end = _first(lines, lambda ln: "fused-AG wait: end" in ln, begin)
    load = _first(lines, lambda ln: ln.startswith("tensor_load_to_lds"))
    assert begin < end < load, f"{where}: the hook is not before the first tensor_load_to_lds"

    assert lines[begin].startswith("s_cmp_eq_u32 s[sgprFusedNShard], s[sgprSizeJ]"), f"{where}: one-rank test"
    assert lines[begin + 1].startswith("s_cbranch_scc1 label_ag_setup_base_end"), f"{where}: one-rank branch"

    barrier = _first(lines, lambda ln: _BARRIER_COMMENT in ln, begin)
    assert begin < barrier < end and lines[barrier - 1].startswith("s_barrier_signal"), f"{where}: barrier"
    inv = _first(lines, lambda ln: ln.startswith("global_inv scope:SCOPE_SYS"), begin)
    assert inv < barrier, f"{where}: barrier before the invalidate"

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

    if cluster:
        reference = _barriers_before_first_load(
            next(src.splitlines() for _b, src, _e in L.emit((2, 4))))
        assert _barriers_before_first_load(lines) == reference, f"{where}: cluster barrier sequence"

    sgpr = int(re.search(r"\.amdhsa_next_free_sgpr (\d+)", src).group(1))
    vgpr = int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", src).group(1))
    assert sgpr <= _MAX_SGPR and vgpr <= _MAX_VGPR, f"{where}: {sgpr} SGPRs, {vgpr} VGPRs"


@pytest.mark.parametrize("group", [0, 2])
def test_fused_ag_gfx1250_wait_codegen(group):
    for base, src, _err in _emit(group, None):
        _check(base, src, False)


@pytest.mark.parametrize("group", [1, 3])
def test_fused_ag_gfx1250_cluster_wait_codegen(group):
    for base, src, _err in _emit(group, [2, 4]):
        _check(base, src, True)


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

    one_rank = [ln.split("//")[0].strip() for ln in lines[begin:begin + 3]]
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
def test_fused_ag_gfx1250_exit_codegen(group):
    for base, src, _err in _emit(group, None):
        _check_exit(base, src)


@pytest.mark.parametrize("group", [1, 3])
def test_fused_ag_gfx1250_cluster_exit_codegen(group):
    for base, src, _err in _emit(group, [2, 4]):
        _check_exit(base, src)
