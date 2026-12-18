# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused AG+GEMM (FusedA2A: AGGemm) dispatch-order remap characterization."""

import functools
import os
import re

import pytest

from config_harness import assert_assembles, emit_kernels_from_config
from tensilelite.Components.Signature import FUSED_A2A_MAX_RANKS

pytestmark = pytest.mark.unit

_ARCH = "gfx1250"
_CONFIG = os.path.normpath(os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, "common", "comm", "gfx1250", "ag_gemm.yaml"))

# Comments on the remap's own instructions; the first four are on every remap.
_REMAP_MARKERS = ("FusedAGSrc = -1 if local else source", "FusedMyRank, FusedW",
                  "FusedAGShares = queues a band is split over", "o = n-th source of the set",
                  "band = local band if local else remote band", "q < segBands? (local)",
                  "source = (myRank+1+o) % W", "WorkGroup0 = m * Cs + peer x", "WorkGroup1 = band * Ck + peer y",
                  "bands = N1 / Ck", "R = N0 / Cs (dispatch units per band)", "u = cy*R ...",
                  "... + cx (cluster dispatch index)", "u = wg1*N0 ...", "... + wg0 (dispatch index)")
_BRANCH = re.compile(r"^(s_(c?branch|setpc|swappc|endpgm)|\S+:$)")


@functools.cache
def _emit(group, cluster_dim):
    results = emit_kernels_from_config(_CONFIG, limit=8, arch=_ARCH,
                                       cluster_dim=list(cluster_dim) if cluster_dim else None,
                                       size_group_index=group)
    assert results and all(err == 0 for _b, _s, err in results), [(b, e) for b, _s, e in results]
    return results


def _check_remap(base, src, cluster):
    assert_assembles(src, base)
    lines = [(ln.split("//")[0].strip(), ln.partition("//")[2].strip()) for ln in src.splitlines()]
    idx = [i for i, (code, comment) in enumerate(lines) if code and comment in _REMAP_MARKERS]
    found = [lines[i][1] for i in idx]
    for marker in _REMAP_MARKERS[:4]:
        assert found.count(marker) == 1, f"{base}: {marker!r} x{found.count(marker)}"
    expected = {"WorkGroup0 = m * Cs + peer x", "u = cy*R ..."} if cluster else {"u = wg1*N0 ..."}
    assert expected <= set(found), f"{base}: missing {expected - set(found)}"
    window = [code for code, _c in lines[idx[0]:idx[-1] + 1] if code]
    assert not [c for c in window if _BRANCH.match(c)], f"{base}: branch or label inside the remap"
    remap = lines[idx[0]:idx[-1] + 1]
    caps = [code.split(", ")[-1] for code, _c in remap if code.startswith("s_cmp_gt_u32 s[sgprFusedTokenTiles]")]
    assert caps == ["10", "16"], f"{base}: FusedAGShares thresholds {caps}"
    clamp = [code for code, comment in remap if comment == "peers below W"]
    shifts = [i for i, (code, _c) in enumerate(remap) if code.startswith(("s_lshl_b32", "s_lshr_b32"))]
    at = [i for i, (_code, comment) in enumerate(remap) if comment == "peers below W"]
    assert len(clamp) == 1 and clamp[0].startswith("s_and_b32 s[sgprFusedAGQueued]") and at[0] < min(
        i for i in shifts if "sgprFusedAGQueued" in remap[i][0]), f"{base}: {clamp}"
    loads = [comment for code, comment in remap if code.startswith("s_load_b64")]
    assert [c for c in loads if "queueBuf" in c] == ["peer %u queueBuf" % j for j in range(FUSED_A2A_MAX_RANKS)], (
        f"{base}: {loads}")
    assert "s_sendmsg_rtn_b32" not in src, f"{base}: ClusterAIDMapping remap emitted"


@pytest.mark.parametrize("group", [0, 2])
def test_fused_ag_gfx1250_wg_remap(group):
    for base, src, _err in _emit(group, None):
        _check_remap(base, src, False)


@pytest.mark.parametrize("cluster_dim", [(2, 2), (4, 2), (2, 4)])
@pytest.mark.parametrize("group", [1, 3])
def test_fused_ag_gfx1250_cluster_wg_remap(group, cluster_dim):
    for base, src, _err in _emit(group, cluster_dim):
        _check_remap(base, src, True)
