# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused GEMM+RS (FusedA2A: GemmRS) PUSH pass, SDMA handshake, direct stores and RECV characterization."""

import re

import pytest

from config_harness import assert_assembles
from test_fused_rs_remap_gfx1250_char import _emit

pytestmark = pytest.mark.unit

# ATOMIC DW0 and COPY_SUBWIN DW12 with their scope fields at SCOPE_SYS.
_PACKET_CONSTANTS = ("0x1e30000a", "0xc0c0000")
# One copy per store variant (full and edge tiles).
_TREE_MARKERS = (
    "FusedRSDst < 0? (own segment)",
    "poll self flag[lane] low dword (system scope, sc0 sc1)",
    "poll the outbound counter (system scope, sc0 sc1)",
    "clear self flag[lane] (system scope, sc0 sc1)",
    "clear the outbound counter (system scope, sc0 sc1)",
    "fused-RS: W == 1 -> nothing to drain",
)
# One copy per PUSH pass.
_PUSH_MARKERS = (
    "fused-RS: last WG of the band?",
    "fused-RS: no -> no COPY",
    "pre-op == tokenTiles-1? (this card's last packet to dst_rank)",
    "not the last submitter for dst_rank -> skip the queue-tail ATOMICs",
    "fused-RS: no queue -> no COPY",
    "fused-RS: no queue -> no queue tail",
    "fused-RS: peer_flagPtr[FusedRSDst][my_rank] += band bit",
    "peer_flagPtr[my_rank][outbound] += 1",
)
_DIRECT_GATE = "no queue -> PUSH pass with direct stores"
_RECV_WAIT = ("fused-RS RECV wait: own segment?", "fused-RS RECV: poll flag[lane]",
              "fused-RS RECV: reload flag[lane] after global_inv")
_CODE = re.compile(r"^\s*([^/\s][^/]*?)\s*(?://.*)?$")


def _code(lines):
    return [m.group(1) for m in map(_CODE.match, lines) if m]


def _push_copies(src):
    """(SDMA copy, direct copy) code lines of every store tree with a direct-store PUSH pass."""
    lines = src.splitlines()
    copies = []
    for i, line in enumerate(lines):
        if _DIRECT_GATE not in line:
            continue
        label = line.split()[1]
        start = lines.index(label + ":", i)
        end = next(j for j in range(start + 1, len(lines)) if re.match(r"label_fusedRS_hoist_recv\w*:$", lines[j]))
        copies.append((_code(lines[i + 1:start]), _code(lines[start + 1:end])))
    return copies


@pytest.mark.parametrize("cluster_dim", [None, (2, 2), (4, 2), (2, 4)])
def test_fused_rs_gfx1250_push(cluster_dim):
    for base, src, _err in _emit(cluster_dim):
        assert_assembles(src, base)
        trees = {m: src.count(m) for m in _TREE_MARKERS}
        assert min(trees.values()) == max(trees.values()) > 0, f"{base}: {trees}"
        pushes = {m: src.count(m) for m in _PUSH_MARKERS}
        expected = trees[_TREE_MARKERS[0]] + src.count(_DIRECT_GATE)
        assert set(pushes.values()) == {expected}, f"{base}: {expected} PUSH passes, {pushes}"
        missing = [m for m in _PACKET_CONSTANTS if m not in src]
        assert not missing, f"{base}: missing {missing}"
        positions = [src.find(m) for m in _RECV_WAIT]
        assert -1 not in positions and positions == sorted(positions), f"{base}: {dict(zip(_RECV_WAIT, positions))}"
        assert "global_inv" in src[positions[1]:positions[2]], f"{base}: no global_inv between the two flag reads"
        assert "fused-RS RECV: load slot src" in src, f"{base}: the RECV pass does not read the receive slots"


@pytest.mark.parametrize("cluster_dim", [None, (2, 2), (4, 2), (2, 4)])
def test_fused_rs_gfx1250_direct_stores(cluster_dim):
    for base, src, _err in _emit(cluster_dim):
        copies = _push_copies(src)
        assert copies, f"{base}: no direct-store PUSH pass"
        for sdma, direct in copies:
            d_stores = [c for c in sdma if c.startswith("buffer_store") and "sgprSrdD" in c]
            assert d_stores, f"{base}: no D stores in the SDMA PUSH pass"
            assert not [c for c in sdma if c.startswith("buffer_store") and "sgprSrdD" not in c], \
                f"{base}: the SDMA PUSH pass stores outside D"
            stores = [i for i, c in enumerate(direct) if c.startswith("buffer_store")]
            assert not [i for i in stores if "sgprSrdD" in direct[i]], f"{base}: the direct PUSH pass stores D"
            assert len(stores) == len(d_stores), f"{base}: {len(stores)} direct stores, {len(d_stores)} D stores"
            assert all("scope:SCOPE_SYS" in direct[i] for i in stores), f"{base}: a direct store below SCOPE_SYS"
            between = direct[stores[0]:stores[-1] + 1]
            assert not [c for c in between if c.endswith(":") or c.startswith(("s_branch", "s_cbranch"))], \
                f"{base}: branch or label between the direct stores"
            adds = [c for c in direct if c.startswith("global_atomic_add_u32")]
            assert len(adds) == 1 and "scope:SCOPE_SYS" in adds[0], f"{base}: band-bit atomics {adds}"
