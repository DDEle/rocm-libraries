# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused AG+GEMM (FusedA2A: AGGemm) emitted-assembly checks of the prologue wait and B base."""

import os
import re

import pytest

import fused_rs_launch as L
from config_harness import emit_kernels_from_config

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


def test_fused_ag_gfx1250_wait_codegen():
    for base, src, _err in _emit(0, None):
        _check(base, src, False)


def test_fused_ag_gfx1250_cluster_wait_codegen():
    for base, src, _err in _emit(1, [2, 4]):
        _check(base, src, True)
