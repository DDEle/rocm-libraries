# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused AG+GEMM (FusedA2A: AGGemm) prologue enqueue characterization.

Runs the emitted enqueue window on every wave of every work-group of a rank, after the emitted remap,
and executes the packets it leaves on the rank's SDMA queues.
"""

import os

import pytest

import fused_rs_launch as L
from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_CONFIG = os.path.join(L._COMM, "ag_gemm.yaml")
_K = 1024
_ROW_BYTES = _K * 2
_RECT_X = _ROW_BYTES // 16
# (world, dispatch units per band, bands per segment)
_CASES = [(1, 2, 2), (2, 1, 3), (2, 1, 32), (4, 2, 2), (8, 1, 2)]
_MEMORY_OPS = ("s_load", "s_store", "global_", "buffer_")


def _emit(group, cluster_dim):
    results = emit_kernels_from_config(_CONFIG, limit=8, arch=L.ARCH, cluster_dim=cluster_dim,
                                       size_group_index=group)
    assert len(results) == 1, [b for (b, _s, _e) in results]
    for base, _src, err in results:
        assert err == 0, base
    return results


def _check_enqueue(base, src, cs, ck):
    kernel = L.Kernel(src, (cs, ck), gated=False)
    window = kernel.window(L.ENQUEUE_BEGIN, L.ENQUEUE_END)
    band = kernel.mt1 * ck
    for world, r_units, seg_bands in _CASES:
        machine = L.World(kernel, world, r_units, seg_bands, 3, ag_k=_K)
        n0, n1 = machine.n0, machine.n1
        for rank in range(world) if world <= 4 else (0, 3, world - 1):
            where = f"Kernel {base!r} W={world} rank={rank} grid {(n0, n1)}"
            launch = L.Launch()

            def wptrs():
                return [machine.load64(machine.rptr(rank, j) + 8) for j in range(world)]

            enqueuers = []
            for wg1 in range(n1):
                for wg0 in range(n0):
                    reg = machine.remap(rank, wg0, wg1, L.ENQUEUE_SGPRS)
                    before = wptrs()
                    ops = machine.run_window(launch, rank, reg, window)
                    if wptrs() != before:
                        enqueuers.append((reg["s[sgprWorkGroup0]"], reg["s[sgprWorkGroup1]"]))
                    if world == 1:
                        assert not [op for op in ops if op.startswith(_MEMORY_OPS)], f"{where}: memory access"
            machine.pump(launch)
            assert enqueuers == ([(0, rank * seg_bands * ck)] if world > 1 else []), f"{where}: enqueuers"
            seg_n = machine.seg_n
            for src_rank in range(world):
                packets = launch.queues.get((rank, src_rank), [])
                if src_rank == rank:
                    assert not packets, f"{where}: packets on the queue to itself"
                    continue
                assert len(packets) == 2 * seg_bands, f"{where}: queue to {src_rank}: {len(packets)} packets"
                for b in range(seg_bands):
                    pitch = dict(src_pitch=_RECT_X, dst_pitch=_RECT_X, src_slice=_RECT_X * band,
                                 dst_slice=_RECT_X * band, rect_x=_RECT_X, rect_y=band)
                    copy = ("COPY", dict(
                        src=machine.b(src_rank) + b * band * _ROW_BYTES,
                        dst=machine.recv(rank) + (src_rank * seg_n + b * band) * _ROW_BYTES, **pitch))
                    assert packets[2 * b] == copy, f"{where}: source {src_rank} band {b} COPY"
                    assert packets[2 * b + 1] == ("ATOMIC", machine.flags(rank) + 4 * src_rank, 1 << b), (
                        f"{where}: source {src_rank} band {b} ATOMIC")
                assert machine.mem[machine.flags(rank) + 4 * src_rank] == (1 << seg_bands) - 1 & L.M32


def test_fused_ag_gfx1250_enqueue():
    for base, src, _err in _emit(0, None):
        _check_enqueue(base, src, 1, 1)


@pytest.mark.parametrize("cluster_dim", [[2, 2], [2, 4]])
def test_fused_ag_gfx1250_cluster_enqueue(cluster_dim):
    for base, src, _err in _emit(1, cluster_dim):
        _check_enqueue(base, src, *cluster_dim)
