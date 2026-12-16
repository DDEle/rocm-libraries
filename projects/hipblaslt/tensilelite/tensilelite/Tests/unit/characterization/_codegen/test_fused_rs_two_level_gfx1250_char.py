# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused GEMM+RS (FusedA2A: GemmRS) with FusedRSTwoLevel: 1."""

import os

import pytest

from config_harness import assert_assembles, emit_kernels_from_config
from test_fused_rs_remap_gfx1250_char import _ARCH, _FUSED_RS, _emit

pytestmark = pytest.mark.unit

_TWO_LEVEL = (
    "dst = partner if o == W-2",
    "partner or non-merger -> PUSH pass with direct stores",
    "fused-RS merge: poll merge[band]",
    "fused-RS merge: reload merge[band] after global_inv",
    "fused-RS merge: load slot dst^1",
    "fused-RS: partner's merge[band] += 1",
    "fused-RS: clear merge[band]",
    "fused-RS: skip the unused slot",
    "fused-RS: outbound target = W/2",
)


def _two_level_config(tmp_path):
    src = open(_FUSED_RS).read()
    out = src.replace("      ForkParameters:\n", "      ForkParameters:\n        - FusedRSTwoLevel: [1]\n")
    assert out != src
    path = os.path.join(tmp_path, "fused_rs_two_level.yaml")
    open(path, "w").write(out)
    return path


@pytest.mark.parametrize("cluster_dim", [None, (2, 2), (4, 2), (2, 4)])
def test_fused_rs_gfx1250_two_level(tmp_path, cluster_dim):
    results = emit_kernels_from_config(_two_level_config(tmp_path), limit=8, arch=_ARCH, cluster_dim=cluster_dim,
                                       size_group_index=1 if cluster_dim else 0)
    assert results and all(err == 0 for _b, _s, err in results), [(b, e) for b, _s, e in results]
    for base, src, _err in results:
        assert_assembles(src, base)
        missing = [m for m in _TWO_LEVEL if m not in src]
        assert not missing, f"{base}: missing {missing}"
        assert "no queue -> PUSH pass with direct stores" not in src, f"{base}: queue-test direct gate emitted"
        polls = src.count("fused-RS merge: poll merge[band]")
        barriers = src.count("fused-RS SDMA handshake sync: partner tiles arrived")
        assert polls == barriers, f"{base}: {polls} merge waits, {barriers} merge barriers"
    for base, src, _err in _emit(cluster_dim):
        present = [m for m in _TWO_LEVEL if m in src]
        assert not present, f"{base}: FusedRSTwoLevel 0 emits {present}"
