# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused GEMM+RS (FusedA2A: GemmRS) PUSH pass characterization.

Runs the emitted store-pass gate and handshake of every work-group of every rank (fused_rs_launch)
and checks the SDMA COPY packets, the queue tails and the counter wrap limits; checks the two store
passes the gate selects between.  With a null queue to the other rank of a two-rank card, checks that the
CU atomics stand in for that queue's packets and that the PUSH work-groups store their tile into the owner's
receive slot.
"""

import re
from collections import defaultdict

import pytest

import fused_rs_launch as L
from config_harness import assert_assembles

pytestmark = pytest.mark.unit

_CLUSTERS = [None, (2, 2), (4, 2), (2, 4)]
_WORLDS = [1, 2, 3, 4]
# (dispatch units per band, bands per segment)
_GRIDS = [(1, 1), (2, 2), (1, 3)]
_D_STORE = "store D"
_ELECT = "wave 0 elects the WG's single writer"
_TALLY = "old3 = atomic_inc(counter3), wrap at FusedTotalWGs-1, return pre-op"
_NO_SDST = ("s_cmp", "s_cbranch", "s_branch", "s_wait", "s_barrier", "s_nop", "s_set", "s_delay", "s_prefetch",
            "s_sleep", "s_endpgm", "s_store", "s_buffer_store", "s_atomic", "s_dcache")


def _kernels(cluster_dim, wait=0):
    results = L.emit(cluster_dim, wait)
    assert results
    for base, _src, err in results:
        assert err == 0, base
    return [(base, L.Kernel(src, cluster_dim)) for base, src, _err in results]


def _check_copies(where, world, launch):
    k, w, m, seg_n = world.k, world.w, world.m, world.seg_n
    band_rows = k.mt1 * k.ck
    assert len(launch.copies) == (w * (w - 1) - len(world.direct)) * world.seg_bands, (
        f"{where}: {len(launch.copies)} COPYs")
    rows = defaultdict(list)
    for r, j, f in launch.copies:
        at = f"{where}: COPY rank {r} -> {j} {f}"
        assert j != r, at
        assert f["rect_x"] * L.PACKET_BYTES == 2 * m and f["rect_y"] == band_rows, at
        assert f["src_pitch"] * L.PACKET_BYTES == 2 * m and f["dst_pitch"] * L.PACKET_BYTES == 2 * m, at
        assert f["src_slice"] == f["dst_slice"] == f["rect_x"] * f["rect_y"], at
        token, rem = divmod(f["src"] - world.d(r), 2 * m)
        assert rem == 0 and token % band_rows == 0, at
        assert j * seg_n <= token and token + band_rows <= (j + 1) * seg_n, f"{at}: token {token} outside segment {j}"
        slot_row, rem = divmod(f["dst"] - world.recv(j), 2 * m)
        assert rem == 0 and slot_row == r * seg_n + token - j * seg_n, f"{at}: receive row {slot_row}"
        rows[(j, r)].append(token)
    for j in range(w):
        for r in range(w):
            want = [] if r == j or (r, j) in world.direct else list(range(j * seg_n, (j + 1) * seg_n, band_rows))
            assert sorted(rows.get((j, r), [])) == want, f"{where}: rank {r} sends {rows.get((j, r))} to {j}"


def _check_queues(where, world, launch, wait):
    """FusedRSWait 0: the band COPYs, then +1 to the owner's flag slot and +1 to the outbound counter.
    FusedRSWait 1: each band COPY followed by +(1 << band in the segment) to the owner's flag slot, then +1 to
    the outbound counter."""
    band_rows = world.k.mt1 * world.k.ck
    for r in range(world.w):
        for j in range(world.w):
            q = launch.queues.get((r, j), [])
            if j == r or (r, j) in world.direct:
                assert q == [], f"{where}: rank {r} uses its queue to {j}"
                continue
            at = f"{where}: queue {(r, j)}"
            assert q[-1] == ("ATOMIC", world.outbound(r), 1), f"{at} ends {q[-1]}"
            if wait == 0:
                assert [p[0] for p in q] == ["COPY"] * world.seg_bands + ["ATOMIC"] * 2, at
                assert q[-2] == ("ATOMIC", world.flags(j) + 4 * r, 1), f"{at} tail {q[-2]}"
                continue
            assert [p[0] for p in q] == ["COPY", "ATOMIC"] * world.seg_bands + ["ATOMIC"], at
            bits = []
            for (_c, f), atomic in zip(q[:-1:2], q[1:-1:2]):
                band = ((f["src"] - world.d(r)) // (2 * world.m) - j * world.seg_n) // band_rows
                assert atomic == ("ATOMIC", world.flags(j) + 4 * r, 1 << band), f"{at}: band {band} {atomic}"
                bits.append(band)
            assert sorted(bits) == list(range(world.seg_bands)), f"{at}: bands {bits}"


def _check_cu(where, world, launch, wait):
    """Per null queue (r, j): +1 to rank r's outbound counter and, on the owner's flag slot, +1 (FusedRSWait 0)
    or each band bit once (FusedRSWait 1)."""
    got = defaultdict(list)
    for r, addr, addend in launch.cu:
        got[(r, addr)].append(addend)
    want = defaultdict(list)
    for r, j in world.direct:
        want[(r, world.outbound(r))].append(1)
        want[(r, world.flags(j) + 4 * r)] = [1] if wait == 0 else [1 << b for b in range(world.seg_bands)]
    assert {key: sorted(v) for key, v in got.items()} == dict(want), f"{where}: CU atomics"


def _check_counters(where, world, launch):
    k = world.k
    expect = {}
    for r in range(world.w):
        c1, c2, c3 = world.counter_addrs(r)
        expect[c3] = world.n0 * world.n1
        for j in set(range(world.w)) - {r}:
            expect[c2 + 4 * j] = world.seg_bands
            for band in range(j * world.seg_bands, (j + 1) * world.seg_bands):
                expect[c1 + 4 * band] = world.n0 * k.ck
    limits = defaultdict(list)
    for _r, addr, limit in launch.incs:
        limits[addr].append(limit)
    assert {a: len(v) for a, v in limits.items()} == expect, f"{where}: counter increments"
    for addr, v in limits.items():
        assert set(v) == {len(v) - 1}, f"{where}: counter {addr:#x}: {len(v)} increments, limits {set(v)}"
        assert world.mem.get(addr, 0) == 0, f"{where}: counter {addr:#x} left at {world.mem[addr]}"


@pytest.mark.parametrize("card", [False, True])
@pytest.mark.parametrize("wait", [0, 1])
@pytest.mark.parametrize("cluster_dim", _CLUSTERS)
def test_fused_rs_gfx1250_push(cluster_dim, wait, card):
    for base, k in _kernels(cluster_dim, wait):
        for world_size in _WORLDS:
            for r_units, seg_bands in _GRIDS:
                world = L.World(k, world_size, r_units, seg_bands, drain=3, direct=L.same_card(world_size, card))
                for n in range(2):
                    where = f"Kernel {base!r} W={world_size} grid {(r_units, seg_bands)} card {card} launch {n}"
                    launch = world.launch()
                    _check_copies(where, world, launch)
                    _check_queues(where, world, launch, wait)
                    _check_cu(where, world, launch, wait)
                    _check_counters(where, world, launch)


def _words(base, m0, n0, k, pitch):
    """Addresses of the 4-byte words of the mt0 x mt1 tile at (m0, n0) of a column-major BF16 matrix."""
    return {base + (n * pitch + m) * 2 for n in range(n0, n0 + k.mt1) for m in range(m0, m0 + k.mt0, 2)}


@pytest.mark.parametrize("wait", [0, 1])
@pytest.mark.parametrize("cluster_dim", [None, (2, 2), (2, 4)])
def test_fused_rs_gfx1250_direct_stores(cluster_dim, wait):
    acc = lambda wave, r, lane: float((r * 7 + lane * 13 + wave * 29) % 61 - 30)
    for base, k in _kernels(cluster_dim, wait):
        for tree in k.trees:
            for world_size in (2, 4):
                world = L.World(k, world_size, 1, 2, drain=3, direct=L.same_card(world_size, True))
                for rank in range(world_size):
                    push = [reg for _u, _w0, _w1, reg in world.work_groups(rank) if reg["s[sgprFusedRSDst]"] != L.M32]
                    seen = set()
                    for reg in (push[0], push[-1], *push):
                        owner = reg["s[sgprFusedRSDst]"]
                        if owner in seen and reg is not push[-1]:
                            continue
                        seen.add(owner)
                        m0, n0 = reg["s[sgprWorkGroup0]"] * k.mt0, reg["s[sgprWorkGroup1]"] * k.mt1
                        where = f"Kernel {base!r} {tree} W={world_size} rank {rank} tile {(m0, n0)} -> {owner}"
                        tile = world.tile(rank, reg, k.trees[tree], acc, 1.0, None, push=True)
                        assert tile.run(10 ** 6) and set(tile.passes.values()) == {"PUSH"}, where
                        assert not tile.oob, f"{where}: stores outside a buffer {tile.oob[:3]}"
                        assert owner * world.seg_n <= n0 < (owner + 1) * world.seg_n, where
                        own = _words(world.d(rank), m0, n0, k, world.m)
                        slot_n0 = rank * world.seg_n + n0 - owner * world.seg_n
                        slot = _words(world.recv(owner), m0, slot_n0, k, world.m)
                        stored = {addr for _wave, addr in tile.stores}
                        direct = (rank, owner) in world.direct
                        assert stored == own | (slot if direct else set()), (
                            f"{where}: {len(stored - own - slot)} stray, {len((own | slot) - stored)} missing words")
                        assert {tile.scopes[a] for a in own} == {"SCOPE_DEV"}, f"{where}: D store scope"
                        if direct:
                            assert {tile.scopes[a] for a in slot} == {"SCOPE_SYS"}, f"{where}: direct store scope"
                            delta = world.recv(owner) + (slot_n0 - n0) * world.m * 2 - world.d(rank)
                            assert all(world.mem[a + delta] == world.mem[a] for a in own), f"{where}: direct data"


@pytest.mark.parametrize("wait", [0, 1])
@pytest.mark.parametrize("cluster_dim", _CLUSTERS)
def test_fused_rs_gfx1250_store_passes(cluster_dim, wait):
    for base, k in _kernels(cluster_dim, wait):
        assert_assembles(k.src, base)
        with_direct = 0
        for gate in k.gates:
            push, recv = k.passes(gate)
            comments = lambda lines: {c for _code, c in lines}
            codes = lambda lines: " ".join(code for code, _c in lines)
            assert {"fused-RS: old1 = atomic_inc(counter1[band])", "fused-RS COPY: token row = band * %d"
                    % (k.mt1 * k.ck)} <= comments(push), f"Kernel {base!r}: PUSH pass without election or COPY"
            assert not {L.DRAIN_START, L.POLL, L.SEND_POLL} & comments(push), f"Kernel {base!r}: DRAIN in PUSH"
            assert "fusedRS_drain" not in codes(push), f"Kernel {base!r}: DRAIN label in the PUSH pass"
            assert {L.DRAIN_START, L.POLL, _TALLY} <= comments(recv)
            assert not [c for c in comments(recv) if "counter1" in c or "counter2" in c or "COPY" in c], (
                f"Kernel {base!r}: election or COPY in the RECV pass")
            assert "label_sdma" not in codes(recv), f"Kernel {base!r}: SDMA ring code in the RECV pass"
            copies = k.push_copies(gate)
            direct_stores = [code for code, c in push if c == "store recv"]
            assert len(direct_stores) == (copies - 1) * len([c for _code, c in push if c == _D_STORE]) // 2, (
                f"Kernel {base!r}: direct stores")
            assert not any(code.startswith(("s_cbranch", "label_")) for code, _c in _direct_pass_stores(push)), (
                f"Kernel {base!r}: branch or label between the stores of the direct pass")
            with_direct += copies - 1
            assert all("scope:SCOPE_SYS" in code for code in direct_stores), f"Kernel {base!r}: direct store scope"
            cu = [code for code, _c in push if code.startswith("global_atomic") and "scope:SCOPE_SYS" in code]
            assert [code.split()[0] for code in cu] == ((["global_atomic_add_u32"] if wait else []) +
                                                        ["global_atomic_inc_u32"] * (2 - wait)) * copies, (
                f"Kernel {base!r}: CU atomics {cu}")
            push_stores = [code for code, c in push if c == _D_STORE]
            recv_stores = [code for code, c in recv if c == _D_STORE]
            assert push_stores and len(push_stores) == copies * len(recv_stores), f"Kernel {base!r}: D stores"
            assert all("scope:SCOPE_DEV" in code for code in push_stores), f"Kernel {base!r}: PUSH store scope"
            assert not any("scope:SCOPE_DEV" in code for code in recv_stores), f"Kernel {base!r}: RECV store scope"
            _check_push_fence(f"Kernel {base!r} gate line {gate}", push, copies)
            for lines in (push, recv):
                _check_handshake_inputs(f"Kernel {base!r} gate line {gate}", k, lines)
        assert with_direct, f"Kernel {base!r}: no store tree with direct stores"


def _direct_pass_stores(push):
    """The lines from the first to the last store of the PUSH pass that carries the direct stores."""
    at = [i for i, (_code, c) in enumerate(push) if c == "store recv"]
    if not at:
        return []
    first = max(i for i, (_code, c) in enumerate(push[:at[0]]) if c == L.HANDSHAKE_START)
    return push[next(i for i, (_code, c) in enumerate(push) if i > first and c == _D_STORE):at[-1] + 1]


def _check_push_fence(where, push, copies):
    codes = [code for code, _c in push if code]
    starts = [i for i, (_code, c) in enumerate(push) if c == L.HANDSHAKE_START]
    assert len(starts) == copies, f"{where}: {len(starts)} PUSH handshakes"
    for start in starts:
        elect = next(i for i, (_code, c) in enumerate(push) if i > start and c == _ELECT)
        fence = [code for code, _c in push[start:elect] if code.startswith(("s_wait_storecnt", "s_barrier"))]
        assert fence == ["s_wait_storecnt 0", "s_barrier_signal -1", "s_barrier_wait -1"], f"{where}: {fence}"
    assert codes.count("s_barrier_wait -1") == copies, f"{where}: PUSH pass barriers"


def _check_handshake_inputs(where, k, lines):
    """No instruction from the gate to the handshake writes an SGPR the handshake reads on entry."""
    inputs = set()
    for name, width in L.HANDSHAKE_SGPRS:
        inputs |= set(range(k.sreg("sgpr" + name), k.sreg("sgpr" + name) + width))
    end = next(i for i, (_code, c) in enumerate(lines) if c == L.HANDSHAKE_START)
    for code, _c in lines[:end]:
        op, _, rest = code.partition(" ")
        if not op.startswith(("s_", "v_readfirstlane", "v_cmp")) or op.startswith(_NO_SDST) or not rest:
            continue
        m = re.fullmatch(r"s(\d+)|s\[([^\]:]+)(?::([^\]]+))?\]", rest.split(",")[0].strip())
        if not m:
            continue
        lo = int(m.group(1)) if m.group(1) else k.eval(m.group(2))
        hi = k.eval(m.group(3)) if m.group(3) else lo
        assert not inputs & set(range(lo, hi + 1)), f"{where}: {code!r} writes a handshake input"

