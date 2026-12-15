import os
import re

import numpy as np
import pytest
import trimesh

import scan2cast_core as core
from conftest import dome, horseshoe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- dependencies

def test_requirements_list_every_runtime_dependency():
    with open(os.path.join(ROOT, "requirements.txt")) as f:
        names = {re.split(r"[<>=!~\[; ]", line.strip(), 1)[0].lower().replace("_", "-")
                 for line in f if line.strip() and not line.startswith("#")}
    needed = {"numpy", "scipy", "trimesh", "networkx", "shapely", "mapbox-earcut",
              "pyside6", "pyvista", "pyvistaqt"}
    assert needed <= names, f"missing: {needed - names}"


# ---------------------------------------------------------------- cast building

@pytest.mark.parametrize("base", [1.0, 2.0, 8.0])
def test_wall_never_goes_below_base(base):
    scan = horseshoe()
    solid = core.build_cast(scan, base_mm=base, trim_mm=0, smooth_mm=4)
    assert solid.vertices[:, 2].min() == pytest.approx(scan.vertices[:, 2].min() - base)


@pytest.mark.parametrize("smooth", [2, 4, 10, 20])
@pytest.mark.parametrize("make", [horseshoe, dome, lambda: dome(n=600, lobes=7, depth=0.8)],
                         ids=["horseshoe", "dome", "wavy"])
def test_cast_is_watertight_for_every_smoothing(make, smooth):
    solid = core.build_cast(make(), base_mm=8, trim_mm=0, smooth_mm=smooth)
    report = core.check_cast(solid)
    assert report["watertight"] and report["winding_ok"] and report["volume"] > 0


def test_thin_base_with_strong_smoothing_is_watertight():
    solid = core.build_cast(horseshoe(), base_mm=1, trim_mm=0, smooth_mm=20)
    assert core.check_cast(solid)["watertight"]


def test_trim_that_removes_whole_scan_gives_clear_error():
    with pytest.raises(ValueError, match="Trim height"):
        core.build_cast(horseshoe(), base_mm=8, trim_mm=50, smooth_mm=4)


def test_trim_keeps_cast_watertight():
    solid = core.build_cast(horseshoe(), base_mm=8, trim_mm=2, smooth_mm=4)
    assert core.check_cast(solid)["watertight"]


def test_progress_rises_to_100():
    seen = []
    core.build_cast(horseshoe(), 8, 0, 4, progress=lambda f, msg: seen.append(f))
    assert seen == sorted(seen) and seen[-1] == pytest.approx(1.0) and len(seen) >= 3


def test_progress_callback_can_cancel():
    def stop(f, msg):
        raise core.Cancelled()
    with pytest.raises(core.Cancelled):
        core.build_cast(horseshoe(), 8, 0, 4, progress=stop)


# ---------------------------------------------------------------- watertight check

def test_check_cast_flags_open_mesh():
    report = core.check_cast(horseshoe())
    assert not report["watertight"]
    assert report["open_edges"] > 0


def test_repair_closes_small_hole():
    solid = core.build_cast(horseshoe(), 8, 0, 4)
    holed = solid.copy()
    holed.update_faces(np.arange(len(holed.faces)) != 0)
    holed.remove_unreferenced_vertices()
    assert not core.check_cast(holed)["watertight"]
    fixed = core.repair_cast(holed)
    assert core.check_cast(fixed)["watertight"]


# ---------------------------------------------------------------- opposing jaw

def touch(folder, *names):
    for n in names:
        open(os.path.join(folder, n), "w").close()


@pytest.mark.parametrize("mine, other", [
    ("Smith_upper.stl", "Smith_lower.stl"),
    ("Smith_UpperJaw.stl", "Smith_LowerJaw.stl"),
    ("Smith - Lower.ply", "Smith - Upper.ply"),
    ("case12_maxillary.stl", "case12_mandibular.stl"),
    ("case12_Mandible.obj", "case12_Maxilla.obj"),
    ("p7_u.stl", "p7_l.stl"),
    ("UpperJaw.stl", "LowerJaw.stl"),
])
def test_finds_opposing_jaw(tmp_path, mine, other):
    touch(tmp_path, mine, other, "notes.txt")
    found = core.find_opposing(os.path.join(tmp_path, mine))
    assert [os.path.basename(p) for p in found] == [other]


def test_opposing_jaw_must_be_same_case(tmp_path):
    touch(tmp_path, "Smith_upper.stl", "Jones_lower.stl")
    assert core.find_opposing(os.path.join(tmp_path, "Smith_upper.stl")) == []


def test_opposing_jaw_needs_a_jaw_word(tmp_path):
    touch(tmp_path, "scan.stl", "scan2.stl")
    assert core.find_opposing(os.path.join(tmp_path, "scan.stl")) == []


def test_detect_role():
    assert core.detect_role("x/Smith_UpperJaw.stl") == "upper"
    assert core.detect_role("x/case_mandibular.stl") == "lower"
    assert core.detect_role("x/scan.stl") is None


# ---------------------------------------------------------------- bite registration

def test_shared_frame_keeps_bite():
    lower = horseshoe()
    upper = horseshoe()
    upper.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    upper.apply_translation([0, 0, 14])
    rot = trimesh.transformations.random_rotation_matrix(np.random.default_rng(3).random(3))
    raw = {"upper": upper.copy(), "lower": lower.copy()}
    for m in raw.values():
        m.apply_transform(rot)
    scans = core.align(raw)
    gap = scans["upper"].vertices[:, 2].mean() - scans["lower"].vertices[:, 2].mean()
    assert gap > 1.0
    d_before = np.linalg.norm(raw["upper"].vertices[0] - raw["lower"].vertices[0])
    d_after = np.linalg.norm(scans["upper"].vertices[0] - scans["lower"].vertices[0])
    assert d_after == pytest.approx(d_before)
