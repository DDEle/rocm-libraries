# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused GEMM+RS RECV pass with GEMMRS_EXP=tdmrecv,wmmaadd: the add is one v_wmma per element."""

import re

import pytest

from config_harness import assert_assembles, emit_kernels_from_config
from test_fused_rs_remap_gfx1250_char import _ARCH, _FUSED_RS

pytestmark = pytest.mark.unit

_V = r"v\[(\d+)(?:-(\d+))?(?::(\d+)(?:-(\d+))?)?\]"
_WRITELANE = re.compile(r"^v_writelane_b32 v\[(\d+)(?:-(\d+))?\], s\d+, (\d+)\s")
_ONE = re.compile(r"^s_mov_b32 s\d+, (0x[0-9a-f]+)\s+// fused-RS wmma: bf16 1.0")
_WMMA = re.compile(r"^v_wmma_f32_16x16x32_bf16 (\S+), (\S+), (\S+), (\S+)(?: matrix_a_reuse)? +// fused-RS: \+= slot src")


def _reg(text):
    m = re.fullmatch(_V, text)
    lo = int(m.group(1)) - int(m.group(2) or 0)
    hi = int(m.group(3)) - int(m.group(4) or 0) if m.group(3) else lo
    return lo, hi - lo + 1


@pytest.fixture
def n32_config(tmp_path):
    src = open(_FUSED_RS).read()
    anchor = "        - StaggerU: [0]\n"
    assert src.count(anchor) >= 2
    path = tmp_path / "fused_rs_n32.yaml"
    path.write_text(src.replace(anchor, anchor + "        - NumElementsPerBatchStore: [32]\n"))
    return str(path)


def test_fused_rs_gfx1250_wmmaadd(n32_config, monkeypatch):
    monkeypatch.setenv("GEMMRS_EXP", "tdmrecv,wmmaadd")
    results = emit_kernels_from_config(n32_config, limit=8, arch=_ARCH, cluster_dim=(2, 2), size_group_index=1)
    assert results and all(err == 0 for _b, _s, err in results), [(b, e) for b, _s, e in results]
    for base, src, _err in results:
        assert_assembles(src, base)
        lines = src.splitlines()
        setups = [i for i, ln in enumerate(lines) if "fused-RS wmma: full exec" in ln]
        assert setups, f"{base}: no wmmaadd RECV pass"
        for start in setups:
            ones, lanes = None, {}
            for ln in lines[start:]:
                if m := _ONE.match(ln):
                    ones = int(m.group(1), 16)
                elif m := _WRITELANE.match(ln):
                    lanes[int(m.group(3))] = (int(m.group(1)) - int(m.group(2) or 0), ones)
                elif "fused-RS: myRank == 0?" in ln:
                    break
            assert sorted(lanes) == list(range(8)) + list(range(24, 32)), f"{base}: identity lanes {sorted(lanes)}"
            ident = min(reg for reg, _one in lanes.values())
            for lane, (reg, one) in lanes.items():
                q = lane & 7
                assert (reg - ident, one) == (q // 2, 0x3f80 << (16 * (q & 1))), f"{base}: lane {lane}"
        wmmas = [m.groups() for m in map(_WMMA.match, lines) if m]
        assert len(wmmas) == 32 * len(setups), f"{base}: {len(wmmas)} RECV wmmas for {len(setups)} passes"
        for d, a, b, c in wmmas:
            assert d == c and _reg(a)[1] == _reg(b)[1] == 8, f"{base}: {d} {a} {b} {c}"
            assert _reg(a)[0] % 8 == 0 and _reg(b)[0] % 8 == 0, f"{base}: {a} {b}"
