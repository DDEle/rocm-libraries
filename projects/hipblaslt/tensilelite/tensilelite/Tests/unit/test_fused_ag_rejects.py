# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Problem, solution and predicate guards for ``ProblemType["FusedA2A"] = "AGGemm"``."""

import pytest

import tensilelite.Contractions as C
from tensilelite.SolutionStructs.Problem import ProblemSizes, ProblemType, isFusedPush
from test_fused_a2a_rejects import _GFX1250, _derive, _gp_gfx942  # noqa: F401

pytestmark = pytest.mark.unit


def _derive_ag(request, assembler, capsys, arch="gfx1250", mode="AGGemm", **overrides):
    iim = request.getfixturevalue(f"{arch}_iim")
    params = dict(_GFX1250) if arch == "gfx1250" else {"arch": arch, "PrefetchLocalRead": 1}
    params.update(overrides)
    params["arch"] = arch
    return _derive(iim, assembler, capsys, mode=mode, **params)


@pytest.mark.parametrize("cluster", [[1, 1], [2, 2], [4, 2], [2, 4]])
def test_ag_gemm_gfx1250_is_accepted(_gp_gfx942, request, assembler, capsys, cluster):
    sol, out = _derive_ag(request, assembler, capsys, ClusterDim=cluster)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["InternalSupportParams"]["SupportUserGSU"] is False


@pytest.mark.parametrize("arch", ["gfx950", "gfx942"])
def test_ag_gemm_rejects_non_gfx1250(_gp_gfx942, request, assembler, capsys, arch):
    sol, out = _derive_ag(request, assembler, capsys, arch=arch)
    assert sol.get("Valid") is False
    assert "FusedA2A=AGGemm requires a gfx1250 ISA" in out


@pytest.mark.parametrize("name, value, msg", [
    ("TDMInst", 0, "TDMInst=3"),
    ("TDMInst", 1, "TDMInst=3"),
    ("TDMInst", 2, "TDMInst=3"),
    ("WavefrontSize", 64, "WavefrontSize=32"),
])
def test_ag_gemm_rejects_b_not_moved_by_descriptor(_gp_gfx942, request, assembler, capsys,
                                                   name, value, msg):
    sol, out = _derive_ag(request, assembler, capsys, **{name: value})
    assert sol.get("Valid") is False
    assert "FusedA2A=AGGemm requires " + msg in out


@pytest.mark.parametrize("problemType, msg", [
    ({"TransposeB": True}, "TransposeB=0"),
    ({"SwizzleTensorB": True}, "SwizzleTensorB=0"),
    ({"Gradient": True}, "Gradient=0"),
    ({"MXBlockA": 32, "DataType": "F8", "DestDataType": "b"}, "MXBlockA=MXBlockB=0"),
    ({"MXBlockB": 32, "DataType": "F8", "DestDataType": "b"}, "MXBlockA=MXBlockB=0"),
])
def test_ag_gemm_rejects_b_variants(_gp_gfx942, request, assembler, capsys, problemType, msg):
    sol, out = _derive_ag(request, assembler, capsys, ProblemType=problemType)
    assert sol.get("Valid") is False
    assert "FusedA2A=AGGemm requires " + msg in out


@pytest.mark.parametrize("overrides, msg", [
    ({"ClusterAIDMapping": -2, "ClusterDim": [4, 2]}, "ClusterAIDMapping=-1"),
    ({"WorkGroupMapping": 2}, "WorkGroupMapping=1"),
    ({"WorkGroupMapping": 0}, "WorkGroupMapping=1"),
    ({"WorkGroupMapping": -1}, "WorkGroupMapping=1"),
    ({"WorkGroupMappingXCC": 2}, "WorkGroupMappingXCC=1"),
    ({"SpaceFillingAlgo": [0]}, "SpaceFillingAlgo=[]"),
    ({"UseSubtileImpl": True}, "UseSubtileImpl=0"),
    ({"ClusterDim": [3, 1]}, "a power-of-two ClusterDim"),
    ({"ClusterDim": [1, 3]}, "a power-of-two ClusterDim"),
    ({"ClusterDim": [3, 2]}, "a power-of-two ClusterDim"),
])
def test_ag_gemm_rejects(_gp_gfx942, request, assembler, capsys, overrides, msg):
    sol, out = _derive_ag(request, assembler, capsys, **overrides)
    assert sol.get("Valid") is False
    assert "FusedA2A=AGGemm requires " + msg in out


@pytest.mark.parametrize("overrides, msg", [
    ({"GlobalSplitU": 2}, "FusedA2A=AGGemm requires GlobalSplitU=1"),
    ({"TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid"},
     "FusedA2A=AGGemm requires TileProcessingStrategy=None"),
    ({"mi": [16, 16, 32, 1, 1, 2, 8, 2, 2]}, "FusedA2A=AGGemm requires MacroTile0 in {128, 256, 288}"),
    ({"mi": [16, 16, 32, 1, 1, 10, 8, 2, 2]}, "FusedA2A=AGGemm requires MacroTile0 in {128, 256, 288}"),
    ({"mi": [16, 16, 32, 1, 1, 8, 9, 2, 2]}, "FusedA2A=AGGemm requires MacroTile0 in {128, 256, 288} and MacroTile1 in {128, 256}"),
])
def test_ag_gemm_shares_the_fused_gates(_gp_gfx942, request, assembler, capsys, overrides, msg):
    sol, out = _derive_ag(request, assembler, capsys, **overrides)
    assert sol.get("Valid") is False
    assert msg in out


@pytest.mark.parametrize("overrides", [
    {"PrefetchGL2": 2, "ClusterDim": [2, 2]},
    {"ClusterDim": [2, 1]},
    {"PrefetchGlobalRead": 1, "ExpandPointerSwap": True},
    {"HalfPLR": 1},
])
def test_ag_gemm_does_not_inherit_the_a2a_gemm_rejects(_gp_gfx942, request, assembler, capsys, overrides):
    a2a, out = _derive_ag(request, assembler, capsys, mode="A2AGemm", **overrides)
    assert a2a.get("Valid") is False, "the override is not an A2AGemm reject"
    sol, out = _derive_ag(request, assembler, capsys, **overrides)
    assert sol.get("Valid") is True, out
    assert "A2AGemm" not in out
    assert "FusedA2A=AGGemm" not in out


def test_ag_gemm_is_not_a_push_mode():
    ptype = _agType()
    assert isFusedPush(ptype) is False
    assert isFusedPush({"FusedA2A": "AGGemm"}) is False


def test_ag_gemm_name_token():
    assert "_AGGemm" in str(_agType())
    assert "_AGGemm" not in str(_agType(FusedA2A="GemmA2A"))


def test_ag_gemm_problem_type_predicates():
    cpt = C.ProblemType.FromOriginalState(_agType().state)
    preds = {p.tag: p.value for p in cpt.predicates(True, True, True)}
    assert preds["FusedA2A"] == "AGGemm"
    assert "BatchSizeEqual" in preds


# ---------------------------------------------------------------------------
# Exact problem sizes.
# ---------------------------------------------------------------------------
_AG_CONFIG = {
    "OperationType": "GEMM", "DataType": "b", "DestDataType": "b", "ComputeDataType": "s",
    "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False,
    "UseBeta": False, "Batched": True, "FusedA2A": "AGGemm",
}


def _agType(**overrides):
    return ProblemType({**_AG_CONFIG, **overrides}, False)


def _sizes(*exacts):
    return ProblemSizes(_agType(), [{"Exact": e} for e in exacts])


def test_extent_is_n():
    assert _sizes({"sizes": [4608, 16384, 1, 8192], "world": 4}).exacts[0].a2aExtent == 16384


def test_extent_equal_to_n_is_accepted():
    ps = _sizes({"sizes": [4608, 16384, 1, 8192], "world": 4, "a2aExtent": 16384})
    assert ps.exacts[0].a2aExtent == 16384


@pytest.mark.parametrize("extent", [4608, 8192, 1])
def test_extent_other_than_n_is_an_error(extent):
    with pytest.raises(RuntimeError, match="a2aExtent=%d must equal N=16384" % extent):
        _sizes({"sizes": [4608, 16384, 1, 8192], "world": 4, "a2aExtent": extent})


def test_n_must_divide_by_world():
    with pytest.raises(RuntimeError, match="N=16386 is not a multiple of world=4"):
        _sizes({"sizes": [4608, 16386, 1, 8192], "world": 4})


def test_ag_gemm_requires_world():
    with pytest.raises(RuntimeError, match="must set 'world'"):
        _sizes({"sizes": [4608, 16384, 1, 8192]})


# ---------------------------------------------------------------------------
# AGGemmShape and its position.
# ---------------------------------------------------------------------------
def _compound(sol):
    return C.ProblemPredicate.CompoundPredicates(
        dict(sol._state), C.ProblemType.FromOriginalState(sol["ProblemType"]))


@pytest.mark.parametrize("cluster", [[1, 1], [4, 2], [2, 4]])
def test_ag_gemm_shape_predicate(_gp_gfx942, request, assembler, capsys, cluster):
    sol, out = _derive_ag(request, assembler, capsys, ClusterDim=cluster,
                          mi=[16, 16, 32, 1, 1, 8, 4, 2, 2])
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert (sol["MacroTile0"], sol["MacroTile1"]) == (256, 128)
    tags = [p.tag for p in _compound(sol)]
    assert [p.value for p in _compound(sol) if p.tag == "AGGemmShape"] == [[256, 128, *cluster, 16, 16]]
    assert "GemmRSShape" not in tags and "GemmA2AShape" not in tags


def test_ag_gemm_shape_takes_the_gemm_rs_shape_position(_gp_gfx942, request, assembler, capsys):
    ag, out = _derive_ag(request, assembler, capsys)
    assert ag.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    rs = dict(ag._state)
    rs["ProblemType"] = dict(ag["ProblemType"], FusedA2A="GemmRS")
    rsTags = [p.tag for p in C.ProblemPredicate.CompoundPredicates(
        rs, C.ProblemType.FromOriginalState(rs["ProblemType"]))]
    agTags = [p.tag for p in _compound(ag)]
    assert agTags == ["AGGemmShape" if t == "GemmRSShape" else t for t in rsTags]


@pytest.mark.parametrize("cluster", [[1, 1], [2, 2], [4, 2], [2, 4]])
def test_ag_gemm_mt288_is_accepted(_gp_gfx942, request, assembler, capsys, cluster):
    sol, out = _derive_ag(request, assembler, capsys, ClusterDim=cluster,
                          mi=[16, 16, 32, 1, 1, 9, 8, 2, 2])
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert (sol["MacroTile0"], sol["MacroTile1"]) == (288, 256)
    assert [p.value for p in _compound(sol) if p.tag == "AGGemmShape"] == [[288, 256, *cluster, 16, 16]]


@pytest.mark.parametrize("mode", ["GemmA2A", "A2AGemm"])
def test_mt288_stays_rejected_for_the_other_fused_modes(_gp_gfx942, request, assembler, capsys, mode):
    sol, out = _derive_ag(request, assembler, capsys, mode=mode, mi=[16, 16, 32, 1, 1, 9, 8, 2, 2])
    assert sol.get("Valid") is False
    assert "FusedA2A=%s requires MacroTile0/1 in {128, 256}" % mode in out
