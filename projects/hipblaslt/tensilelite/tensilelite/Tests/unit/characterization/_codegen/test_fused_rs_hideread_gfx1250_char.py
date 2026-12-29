# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused GEMM+RS with GEMMRS_EXP=earlyload / earlyadd / earlywait: receive slots read in the main loop's
iteration gaps."""

import re

import pytest

from config_harness import assert_assembles, emit_kernels_from_config
from test_fused_rs_remap_gfx1250_char import _ARCH, _FUSED_RS

pytestmark = pytest.mark.unit

_BASE = "tdmrecv,wmmaadd"
_NOTE = "fused-RS hideread"
_NEXT_FREE_VGPR = re.compile(r"\.amdhsa_next_free_vgpr (\d+)")
_LABEL = re.compile(r"label_\w+")


@pytest.fixture
def n32_config(tmp_path):
    src = open(_FUSED_RS).read()
    anchor = "        - StaggerU: [0]\n"
    assert src.count(anchor) >= 2
    path = tmp_path / "fused_rs_n32.yaml"
    path.write_text(src.replace(anchor, anchor + "        - NumElementsPerBatchStore: [32]\n"))
    return str(path)


_HEAD = re.compile(r"^v_wmma_f32_16x16x32_bf16 [^/]*, 0 ")


def _emit(config, monkeypatch, exp, cluster=True):
    monkeypatch.setenv("GEMMRS_EXP", exp)
    results = emit_kernels_from_config(config, limit=8, arch=_ARCH, cluster_dim=(2, 2) if cluster else None,
                                       size_group_index=1 if cluster else 0)
    assert results and all(err == 0 for _b, _s, err in results), [(b, e) for b, _s, e in results]
    return results


def _loop_copies(lines):
    begin = lines.index("label_LoopBeginL:")
    end = lines.index("label_LoopEndL:")
    copies, start = [], begin
    for i in range(begin, end):
        if "exit LoopL" in lines[i] or "restart LoopL" in lines[i]:
            copies.append(lines[start:i + 1])
            start = i + 1
    return copies, end


def _wmmas(lines):
    return sum(ln.startswith("v_wmma_f32_16x16x32_bf16") for ln in lines)


def _gated(copy):
    """True when the gap gate of a loop copy branches to a label behind the copy's last receive load."""
    gate = [i for i, ln in enumerate(copy) if ln.startswith("s_cmp_ge_u32") and _NOTE + ": gap >= limit" in ln][0]
    target = copy[gate + 1].split()[1]
    last = max(i for i, ln in enumerate(copy) if ln.startswith(("buffer_load_b128", "global_load_b32")) and _NOTE in ln)
    return copy[gate + 1].startswith("s_cbranch_scc1") and copy.index(target + ":") > last


@pytest.mark.parametrize("mode", ["earlyload", "earlyadd", "earlywait"])
def test_fused_rs_gfx1250_hideread_other_kernels_unchanged(n32_config, monkeypatch, mode):
    base = _emit(n32_config, monkeypatch, _BASE, cluster=False)
    probe = _emit(n32_config, monkeypatch, _BASE + "," + mode, cluster=False)
    assert [(b, _LABEL.sub("L", s)) for b, s, _e in base] == [(b, _LABEL.sub("L", s)) for b, s, _e in probe]
    assert all(_NOTE not in s and "fused-RS RECV: poll flag" in s for _b, s, _e in probe)


def test_fused_rs_gfx1250_earlyload(n32_config, monkeypatch):
    base = dict((b, s) for b, s, _e in _emit(n32_config, monkeypatch, _BASE))
    results = _emit(n32_config, monkeypatch, _BASE + ",earlyload")
    for name, src, _err in results:
        assert_assembles(src, name)
        lines = src.splitlines()
        assert int(_NEXT_FREE_VGPR.search(src).group(1)) <= 1024, name
        assert _wmmas(lines) == _wmmas(base[name].splitlines()), name
        copies, end = _loop_copies(lines)
        assert len(copies) == 3, f"{name}: {len(copies)} loop copies"
        for lc, copy in enumerate(copies):
            loads = [i for i, ln in enumerate(copy) if ln.startswith("buffer_load_b128") and _NOTE in ln]
            assert len(loads) == 32, f"{name} copy {lc}: {len(loads)} receive loads"
            assert all("scope:SCOPE_SYS" in copy[i] for i in loads), f"{name} copy {lc}"
            gate = [i for i, ln in enumerate(copy) if ln.startswith("s_cmp_ge_u32") and _NOTE + ": gap >= limit" in ln]
            assert len(gate) == 1 and gate[0] < loads[0], f"{name} copy {lc}: gate {gate}"
            assert not _wmmas(copy[:gate[0]]), f"{name} copy {lc}: gap block is not at the head of the copy"
            assert any(ln.startswith("s_wait_loadcnt") for ln in copy[gate[0]:loads[0]]), f"{name} copy {lc}"
            assert not _wmmas(copy[gate[0]:loads[-1]]), f"{name} copy {lc}: v_wmma inside the gap block"
            assert _gated(copy), f"{name} copy {lc}"
        prelude = lines[:lines.index("label_LoopBeginL:")]
        assert sum(_NOTE in ln and ln.startswith("buffer_load") for ln in prelude) == 32, name
        tile = [ln for ln in prelude if ln.startswith("s_mul_i32") and _NOTE in ln and ", 256 " in ln]
        assert len(tile) == 1 and "WorkGroup0 * MT0" in tile[0], f"{name}: lane offset tile terms {tile}"
        assert any(ln.startswith("s_wait_loadcnt 0") and _NOTE in ln for ln in lines[end:end + 12]), name


def test_fused_rs_gfx1250_earlyadd(n32_config, monkeypatch):
    base = dict((b, s) for b, s, _e in _emit(n32_config, monkeypatch, _BASE))
    results = _emit(n32_config, monkeypatch, _BASE + ",earlyadd")
    for name, src, _err in results:
        assert_assembles(src, name)
        lines = src.splitlines()
        assert int(_NEXT_FREE_VGPR.search(src).group(1)) <= 1024, name
        own = [ln for ln in lines if ln.startswith("v_wmma_f32_16x16x32_bf16") and _NOTE in ln]
        assert _wmmas(lines) - len(own) == _wmmas(base[name].splitlines()), name
        begin = lines.index("label_LoopBeginL:")
        ones = [ln for ln in lines[:begin] if ln.startswith("v_writelane_b32") and _NOTE in ln]
        assert len(ones) == 16, f"{name}: {len(ones)} identity lanes"
        heads = [[ln for ln in text.splitlines()[:text.splitlines().index("label_LoopBeginL:")]
                  if _HEAD.match(ln) and _NOTE not in ln] for text in (base[name], src)]
        assert len(heads[0]) == len(heads[1]) == 64, f"{name}: {len(heads[1])} main-loop chain heads"
        copies, _end = _loop_copies(lines)
        for lc, copy in enumerate(copies):
            gate = [i for i, ln in enumerate(copy) if ln.startswith("s_cmp_ge_u32") and _NOTE + ": gap >= limit" in ln][0]
            loads = [i for i, ln in enumerate(copy) if ln.startswith("buffer_load_b128") and _NOTE in ln]
            perms = [i for i, ln in enumerate(copy) if ln.startswith("v_perm_b32") and _NOTE in ln]
            adds = [i for i, ln in enumerate(copy) if ln.startswith("v_wmma_f32_16x16x32_bf16") and _NOTE in ln]
            assert (len(loads), len(perms), len(adds)) == (32, 128, 32), f"{name} copy {lc}"
            assert gate < min(perms) and max(adds) < loads[0], f"{name} copy {lc}: add of the previous gap follows its loads"
            assert any(ln.startswith("s_wait_loadcnt") for ln in copy[gate:min(perms)]), f"{name} copy {lc}"
            others = [i for i, ln in enumerate(copy) if ln.startswith("v_wmma_f32_16x16x32_bf16") and _NOTE not in ln]
            assert min(others) > loads[-1], f"{name} copy {lc}: main-loop v_wmma inside the gap block"
            assert _gated(copy), f"{name} copy {lc}"


def test_fused_rs_gfx1250_earlywait(n32_config, monkeypatch):
    results = _emit(n32_config, monkeypatch, _BASE + ",earlywait")
    for name, src, _err in results:
        assert_assembles(src, name)
        lines = src.splitlines()
        assert int(_NEXT_FREE_VGPR.search(src).group(1)) <= 1024, name
        assert not any("fused-RS RECV: poll flag" in ln or "fused-RS RECV: slot src -> LDS" in ln for ln in lines), name
        copies, _end = _loop_copies(lines)
        for lc, copy in enumerate(copies):
            loads = [i for i, ln in enumerate(copy) if ln.startswith("buffer_load_b128") and _NOTE in ln]
            flags = [i for i, ln in enumerate(copy) if ln.startswith("global_load_b32") and _NOTE in ln]
            sleeps = [i for i, ln in enumerate(copy) if ln.startswith("s_sleep") and _NOTE in ln]
            adds = [i for i, ln in enumerate(copy) if ln.startswith("v_wmma_f32_16x16x32_bf16") and _NOTE in ln]
            assert (len(loads), len(flags), len(sleeps), len(adds)) == (32, 2, 1, 32), f"{name} copy {lc}"
            assert all("scope:SCOPE_SYS" in copy[i] for i in flags), f"{name} copy {lc}"
            assert max(adds) < flags[0] < loads[0] and loads[-1] < flags[1], f"{name} copy {lc}"
            poll = [i for i, ln in enumerate(copy) if ln.startswith("s_branch") and _NOTE + ": poll again" in ln]
            assert len(poll) == 1 and flags[0] < sleeps[0] < poll[0] < loads[0], f"{name} copy {lc}"
            assert _gated(copy), f"{name} copy {lc}"
        setup = lines[:[i for i, ln in enumerate(lines) if _NOTE + ": gap >= limit" in ln][0]]
        assert sum(ln.startswith("global_load_b32") and _NOTE in ln for ln in setup) == 1, name
