# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused AG+GEMM (FusedA2A: AGGemm) dispatch-order remap characterization.

Runs the emitted FusedAGWgRemap instructions on every work-group of a set of
grids, for every rank of several world sizes, with and without a workgroup
cluster, and checks the tile, FusedAGSrc and the latched segment sizes.
"""

import os
import re

import pytest

import fused_rs_launch as L
from config_harness import assert_assembles, emit_kernels_from_config
from tensilelite.Components.WorkGroupMappingAlgos import FusedAGWgRemap

pytestmark = pytest.mark.unit

_CONFIG = os.path.join(L._COMM, "ag_gemm.yaml")
_BRANCH = re.compile(r"^(s_(c?branch|setpc|swappc|endpgm)|\S+:$)")
_NEG1 = 0xFFFFFFFF
_NAMES = ("WorkGroup0", "WorkGroup1", "FusedAGSrc", "FusedTokenTiles", "FusedNShard", "NumWorkGroups0",
          "NumWorkGroups1")

_WORLDS = [1, 2, 3, 4, 8]
# (dispatch units per band R, bands per segment)
_GRIDS = [(1, 1), (3, 2), (4, 3), (5, 1)]


def _check_remap(base, src, cs, ck):
    kernel = L.Kernel(src, (cs, ck), gated=False)
    first, last = kernel.remap
    for line, _comment in kernel.lines[first:last + 1]:
        assert not _BRANCH.match(line), f"Kernel {base!r}: branch or label inside the remap: {line!r}"
    for world in _WORLDS:
        for r_units, seg_bands in _GRIDS:
            machine = L.World(kernel, world, r_units, seg_bands, 3)
            n0, n1 = r_units * cs, world * seg_bands * ck
            local_units = r_units * seg_bands
            for rank in range(world) if world <= 4 else (0, 3, world - 1):
                where = f"Kernel {base!r} W={world} rank={rank} grid {(n0, n1)}"
                others = sorted(set(range(world)) - {rank})
                out, rounds = {}, {}
                for wg1 in range(n1):
                    for wg0 in range(n0):
                        reg = machine.remap(rank, wg0, wg1, _NAMES)
                        assert reg["s[sgprFusedTokenTiles]"] == seg_bands, f"{where}: segBands latch"
                        assert reg["s[sgprFusedNShard]"] == n1 * kernel.mt1 // world, f"{where}: segN latch"
                        assert (reg["s[sgprNumWorkGroups0]"], reg["s[sgprNumWorkGroups1]"]) == (n0, n1), (
                            f"{where}: the remap changed NumWorkGroups0/1")
                        tile = (reg["s[sgprWorkGroup0]"], reg["s[sgprWorkGroup1]"])
                        source = reg["s[sgprFusedAGSrc]"]
                        out[(wg0, wg1)] = tile
                        u = wg0 // cs + (n0 // cs) * (wg1 // ck)
                        q, m = divmod(u, r_units)
                        band, peer = divmod(tile[1], ck)
                        owner, local = divmod(band, seg_bands)
                        assert (tile[0] // cs, tile[0] % cs, peer) == (m, wg0 % cs, wg1 % ck), (
                            f"{where}: work-group {(wg0, wg1)} -> {tile} is not M block {m} of its cluster")
                        if u < local_units:
                            assert source == _NEG1 and owner == rank and local == q, (
                                f"{where}: local unit {u} -> band {band}, FusedAGSrc {source}")
                        else:
                            qr = q - seg_bands
                            assert source == owner == (rank + 1 + qr % (world - 1)) % world != rank, (
                                f"{where}: remote unit {u} -> source {owner}, FusedAGSrc {source}")
                            assert local == qr // (world - 1), f"{where}: remote unit {u} -> band {local}"
                            rounds.setdefault(qr // (world - 1), []).append(owner)
                assert sorted(out.values()) == sorted(out), f"{where}: not a bijection"
                assert sorted(rounds) == list(range(seg_bands if world > 1 else 0)), f"{where}: rounds"
                for b, sources in rounds.items():
                    assert sorted(set(sources)) == others, f"{where}: round {b} sources {sources}"
                    assert len(sources) == len(others) * r_units * cs * ck, f"{where}: round {b} size"


def _emit(group, cluster_dim):
    results = emit_kernels_from_config(_CONFIG, limit=8, arch=L.ARCH, cluster_dim=cluster_dim,
                                       size_group_index=group)
    assert len(results) == 1, [b for (b, _s, _e) in results]
    for base, _src, err in results:
        assert err == 0, base
    return results


@pytest.mark.parametrize("group", [0, 2])
def test_fused_ag_gfx1250_wg_remap(group):
    for base, src, _err in _emit(group, None):
        assert_assembles(src, base)
        _check_remap(base, src, 1, 1)


@pytest.mark.parametrize("cluster_dim", [[2, 2], [4, 2], [2, 4]])
@pytest.mark.parametrize("group", [1, 3])
def test_fused_ag_gfx1250_cluster_wg_remap(group, cluster_dim):
    for base, src, _err in _emit(group, cluster_dim):
        assert_assembles(src, base)
        _check_remap(base, src, *cluster_dim)


@pytest.mark.parametrize("cluster_dim", [[3, 2], [2, 3], [6, 1]])
def test_fused_ag_remap_refuses_non_power_of_two_clusters(cluster_dim):
    kernel = {"ClusterDim": cluster_dim, "ProblemType": {"FusedA2A": "AGGemm"}}
    with pytest.raises(RuntimeError, match="power-of-two ClusterDim"):
        FusedAGWgRemap(None, kernel)
