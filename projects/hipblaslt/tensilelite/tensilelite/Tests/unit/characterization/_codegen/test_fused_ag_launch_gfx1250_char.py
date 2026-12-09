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
from tensilelite.Components.Signature import (
    FUSED_A2A_AGGEMM_DONE_OFFSET, FUSED_A2A_COUNTER3_OFFSET, FUSED_A2A_CURSOR_BYTES, FUSED_A2A_MAX_RANKS)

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


@pytest.mark.parametrize("group", [0, 2])
def test_fused_ag_gfx1250_enqueue(group):
    for base, src, _err in _emit(group, None):
        _check_enqueue(base, src, 1, 1)


@pytest.mark.parametrize("cluster_dim", [[2, 2], [2, 4]])
@pytest.mark.parametrize("group", [1, 3])
def test_fused_ag_gfx1250_cluster_enqueue(group, cluster_dim):
    for base, src, _err in _emit(group, cluster_dim):
        _check_enqueue(base, src, *cluster_dim)


_WAIT_CASES = [(2, 1, 3), (4, 2, 2)]
_PROBE_STEPS = 400
_TYPE = 2 << 30


def _check_wait(base, src, cs, ck):
    kernel = L.Kernel(src, (cs, ck), gated=False)
    enqueue = kernel.window(L.ENQUEUE_BEGIN, L.ENQUEUE_END)
    wait = kernel.window(L.WAIT_BEGIN, L.WAIT_END)
    band = kernel.mt1 * ck
    desc = kernel.sreg("sgprtdmBGroup0") + 2
    shared = kernel.sets["sgprtdmBGroup0"].startswith("sgprtdmAGroup0")
    gl2 = [kernel.sreg(name) for name in sorted(kernel.sets) if name.startswith("vgprGL2PrefetchAddrB_")]
    for world, r_units, seg_bands in _WAIT_CASES:
        machine = L.World(kernel, world, r_units, seg_bands, 3, ag_k=_K)
        seg_rows = machine.seg_n
        for rank in (0, world - 1):
            enqueued = L.Launch()
            units = [(wg0, wg1, machine.remap(rank, wg0, wg1, L.ENQUEUE_SGPRS))
                     for wg1 in range(machine.n1) for wg0 in sorted({0, machine.n0 - 1})]
            for _wg0, _wg1, reg in units:
                machine.run_window(enqueued, rank, reg, enqueue)
            machine.pump(enqueued)
            words = [machine.flags(rank) + 4 * i for i in range(8)]
            arrived = {a: machine.mem.get(a, 0) for a in words}

            def run(reg, flags, limit=L._SPIN_LIMIT):
                for a in words:
                    machine.mem[a] = flags.get(a, 0)
                tile = machine.b(rank) + reg["s[sgprWorkGroup1]"] * kernel.mt1 * _ROW_BYTES

                def seed(wave, s, v):
                    s[kernel.sreg("sgprWaveIdx")] = wave
                    s[desc], s[desc + 1] = tile & L.M32, tile >> 32 | _TYPE
                    for g in gl2:
                        v[g], v[g + 1] = [tile & L.M32] * L.LANES, [tile >> 32] * L.LANES

                machine.polled.clear()
                states = []
                machine.run_window(L.Launch(), rank, reg, wait, seed, states, limit)
                after = [(st["s"][desc] | (st["s"][desc + 1] & 0x1FFFFFF) << 32,
                          [st["v"][g][0] | st["v"][g + 1][0] << 32 for g in gl2])
                         for st in states]
                return tile, after

            def moved(where, tile, after, inside):
                """The descriptor address of the waves that carry B, which `inside` accepts; the GL2 prefetch
                address of B equals it on every wave."""
                carried = []
                for wave, (addr, _prefetch) in enumerate(after):
                    if shared and wave % 2 == 0:
                        assert addr == tile, f"{where}: wave {wave} descriptor moved"
                    else:
                        assert inside(addr), f"{where}: wave {wave} B descriptor {addr:#x}"
                        carried.append(addr)
                assert len(set(carried)) == 1, f"{where}: waves disagree on the B base"
                assert all(p == carried[0] for _a, ps in after for p in ps), f"{where}: GL2 prefetch of B"

            for wg0, wg1, reg in units:
                src_rank = reg["s[sgprFusedAGSrc]"]
                where = f"Kernel {base!r} W={world} rank={rank} unit {(wg0, wg1)}"
                rows = kernel.mt1 * _ROW_BYTES
                if src_rank > L.M32 >> 1:
                    tile, after = run(reg, {})
                    assert not machine.polled, f"{where}: local unit polls"
                    own = machine.b(rank)
                    moved(where, tile, after, lambda a: own <= a and a + rows <= own + seg_rows * _ROW_BYTES)
                    continue
                tile, after = run(reg, dict.fromkeys(words, L.M32))
                polled = set(machine.polled)
                assert len(polled) == 1, f"{where}: polled {polled}"
                word = polled.pop()
                with pytest.raises(L.Hang):
                    run(reg, {word: 0}, _PROBE_STEPS)
                bit = 0
                for k in range(5):
                    full = sum(1 << b for b in range(32) if b >> k & 1)
                    try:
                        run(reg, {word: full}, _PROBE_STEPS)
                        bit |= 1 << k
                    except L.Hang:
                        pass
                run(reg, {word: 1 << bit}, _PROBE_STEPS)
                with pytest.raises(L.Hang):
                    run(reg, {word: ~(1 << bit) & L.M32}, _PROBE_STEPS)
                packets = enqueued.queues[(rank, src_rank)]
                match = [i for i in range(0, len(packets), 2) if packets[i + 1] == ("ATOMIC", word, 1 << bit)]
                assert len(match) == 1, f"{where}: waits on bit {bit} of {word:#x}, no such ATOMIC"
                copy = packets[match[0]][1]
                assert copy["rect_y"] == band
                end = copy["dst"] + band * _ROW_BYTES
                moved(where, tile, after, lambda a: copy["dst"] <= a and a + rows <= end)
            for a in words:
                machine.mem[a] = arrived[a]


@pytest.mark.parametrize("group", [0, 2])
def test_fused_ag_gfx1250_wait_matches_enqueue(group):
    for base, src, _err in _emit(group, None):
        _check_wait(base, src, 1, 1)


@pytest.mark.parametrize("group", [1, 3])
def test_fused_ag_gfx1250_cluster_wait_matches_enqueue(group):
    for base, src, _err in _emit(group, [2, 4]):
        _check_wait(base, src, 2, 4)


_LAUNCHES = 3
_LATE_PERIOD = 40
_FLAG_WORDS = FUSED_A2A_AGGEMM_DONE_OFFSET // 4 + FUSED_A2A_MAX_RANKS
_CURSOR_WORDS = range(0, FUSED_A2A_CURSOR_BYTES, 4)


def _exit_scenario(kernel, world, r_units, seg_bands, late, channels=2):
    """_LAUNCHES back-to-back launches on every rank, launch n on flag channel n % channels, rank `late`
    taking a scheduling turn every _LATE_PERIOD rounds; each launch ends with the checks of its rank."""
    machine = L.World(kernel, world, r_units, seg_bands, 3, ag_k=_K)
    enqueue = kernel.window(L.ENQUEUE_BEGIN, L.ENQUEUE_END)
    launch, published = L.Launch(), set()

    def stream(rank):
        peers = [q for q in range(world) if q != rank]
        regs = [machine.remap(rank, wg0, wg1, L.ENQUEUE_SGPRS)
                for wg1 in range(machine.n1) for wg0 in range(machine.n0)]
        first = (0, rank * seg_bands * kernel.ck)
        enqueuer = next(r for r in regs if (r["s[sgprWorkGroup0]"], r["s[sgprWorkGroup1]"]) == first)
        for n in range(_LAUNCHES):
            slot = n % channels
            where = f"rank {rank} launch {n}"
            machine.run_window(launch, rank, enqueuer, enqueue, slot=slot)
            yield
            flags, counters = machine.flags(rank, slot), machine.counters(rank)
            assert all(machine.mem.get(flags + 4 * s, 0) == (1 << seg_bands) - 1 for s in peers), (
                f"{where}: arrival bitmap before the exit")
            gens = [machine.exit_wg(launch, rank, reg, slot) for reg in regs]
            tallied = []
            for i in reversed(range(len(gens))) if n % 2 else range(len(gens)):
                before = len(launch.stores)
                next(gens[i])
                if len(launch.stores) > before:
                    tallied.append(launch.stores[before:])
                    published.add((rank, n))
                yield
            assert len(tallied) == 1, f"{where}: {len(tallied)} work-groups did the exit work"
            expected = {(counters + 4 * w, 0) for w in range(len(_CURSOR_WORDS))}
            expected |= {(flags + 4 * s, 0) for s in range(FUSED_A2A_MAX_RANKS)}
            expected |= {(machine.flags(q, slot) + FUSED_A2A_AGGEMM_DONE_OFFSET + 4 * rank, 1) for q in peers}
            assert {(a, v) for _r, a, v in tallied[0]} == expected, f"{where}: exit stores"
            live, armed = list(gens), []
            while live:
                for g in list(live):
                    try:
                        next(g)
                    except StopIteration as stop:
                        live.remove(g)
                        armed += [m for m in stop.value if m]
                yield
            assert armed == [sum(1 << q for q in peers)], f"{where}: drain masks {armed}"
            assert all((q, n) in published for q in peers), f"{where}: exit completed before every peer published"
            assert not any(machine.mem.get(flags + 4 * i, 0) for i in range(_FLAG_WORDS)), f"{where}: flag block"
            assert not any(machine.mem.get(counters + o, 0)
                           for o in (*_CURSOR_WORDS, FUSED_A2A_COUNTER3_OFFSET)), f"{where}: counters"

    live, rounds = {r: stream(r) for r in range(world)}, 0
    while live:
        rounds += 1
        if rounds > L._SPIN_LIMIT * _LATE_PERIOD:
            raise L.Hang(f"ranks {sorted(live)} still running")
        for r, g in list(live.items()):
            if rounds % (_LATE_PERIOD if r == late else 1) == 0:
                try:
                    next(g)
                except StopIteration:
                    del live[r]
        machine.pump(launch)


def _check_exit(src, cs, ck):
    kernel = L.Kernel(src, (cs, ck), gated=False)
    for world, r_units, seg_bands in _WAIT_CASES:
        for late in (0, world - 1):
            _exit_scenario(kernel, world, r_units, seg_bands, late)
    with pytest.raises((L.Hang, AssertionError), match="still running|flag block|counters"):
        _exit_scenario(kernel, 2, 1, 3, 1, channels=1)


@pytest.mark.parametrize("group", [0, 2])
def test_fused_ag_gfx1250_back_to_back_exit(group):
    for _base, src, _err in _emit(group, None):
        _check_exit(src, 1, 1)


@pytest.mark.parametrize("group", [1, 3])
def test_fused_ag_gfx1250_cluster_back_to_back_exit(group):
    for _base, src, _err in _emit(group, [2, 4]):
        _check_exit(src, 2, 4)
