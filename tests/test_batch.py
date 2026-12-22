"""Research mode: cast a whole folder of scans with one set of settings. Synthetic scans only."""
import csv
import hashlib
import json
import os

import numpy as np
import pytest
import trimesh

import scan2cast_batch as batch
import scan2cast_core as core
from conftest import horseshoe


def lower():
    return horseshoe()


def upper():
    m = horseshoe()
    m.apply_transform(core.rot180x())
    m.apply_translation([0, 0, 13])
    return m


def save(mesh, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)
    return path


def rows(run_dir):
    with open(os.path.join(run_dir, "results.csv"), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def files_under(folder):
    return sorted(os.path.relpath(os.path.join(r, n), folder).replace(os.sep, "/")
                  for r, _, names in os.walk(folder) for n in names)


def no_picture(meshes, path):
    open(path, "wb").write(b"png")


def run(source, dest, picture=no_picture, **kw):
    settings = batch.Settings(**kw.pop("settings", {}))
    return batch.run_batch(str(source), str(dest), settings, picture=picture, **kw)


@pytest.fixture
def study(tmp_path):
    src = tmp_path / "scans"
    save(upper(), src / "Case01" / "upperjaw.stl")
    save(lower(), src / "Case01" / "lowerjaw.stl")
    save(lower(), src / "Case02" / "scan1.ply")
    save(upper(), src / "GroupB" / "Case03" / "upperjaw.stl")
    (src / "Case01" / "notes.txt").write_text("not a scan")
    return src


# ---------------------------------------------------------------- finding the scans

def test_every_scan_file_is_found_and_jaws_are_paired_by_name(study):
    cases, left_out = batch.find_cases(str(study))
    found = [(c.folder.replace(os.sep, "/"), [(s.name, s.role) for s in c.scans]) for c in cases]
    assert found == [("Case01", [("upperjaw.stl", "upper"), ("lowerjaw.stl", "lower")]),
                     ("Case02", [("scan1.ply", None)]),
                     ("GroupB/Case03", [("upperjaw.stl", "upper")])]
    assert left_out == []
    assert batch.describe(cases) == "1 pair · 1 single jaw · 1 file without upper/lower in its name"


def test_two_types_of_one_name_are_both_kept_by_default(tmp_path):
    save(lower(), tmp_path / "scan1.stl")
    save(lower(), tmp_path / "scan1.ply")
    cases, left_out = batch.find_cases(str(tmp_path))
    assert [s.out for c in cases for s in c.scans] == ["scan1.stl", "scan1_ply.stl"]
    assert left_out == []


def test_or_only_the_first_type_when_the_user_says_so(tmp_path):
    save(lower(), tmp_path / "scan1.ply")
    save(lower(), tmp_path / "scan1.stl")
    cases, left_out = batch.find_cases(str(tmp_path), save_all_types=False)
    assert [s.name for c in cases for s in c.scans] == ["scan1.stl"]       # STL comes first
    assert [s.name for s in left_out] == ["scan1.ply"]


def test_output_names_never_collide(tmp_path):
    for name in ("scan1.stl", "scan1.ply", "scan1_ply.stl"):
        save(lower(), tmp_path / name)
    cases, _ = batch.find_cases(str(tmp_path))
    outs = [s.out.lower() for c in cases for s in c.scans]
    assert len(outs) == 3 == len(set(outs))


# ---------------------------------------------------------------- running

def test_results_copy_the_subfolders_and_names_and_leave_the_scans_alone(study, tmp_path):
    before = {p: hashlib.sha256((study / p).read_bytes()).hexdigest() for p in files_under(study)}
    out = run(study, tmp_path / "casts")
    assert files_under(out.run_dir) == [
        "Case01/lowerjaw.stl", "Case01/upperjaw.stl", "Case02/scan1.stl", "GroupB/Case03/upperjaw.stl",
        "pictures/Case01/upperjaw+lowerjaw.png", "pictures/Case02/scan1.png",
        "pictures/GroupB/Case03/upperjaw.png", "results.csv", "settings.json"]
    assert (out.built, out.failed, out.not_built, out.cancelled) == (4, 0, 0, False)
    assert {p: hashlib.sha256((study / p).read_bytes()).hexdigest() for p in files_under(study)} == before
    for p in ("Case01/upperjaw.stl", "Case02/scan1.stl"):
        m = trimesh.load(os.path.join(out.run_dir, p))
        assert m.is_watertight and abs(m.bounds[0, 2]) < 1e-3              # print orientation


def test_the_table_and_the_settings_describe_the_run(study, tmp_path):
    out = run(study, tmp_path / "casts", settings={"base": 6.0})
    table = rows(out.run_dir)
    assert len(table) == 4
    first = table[0]
    assert first["folder"] == "Case01" and first["scan"] == "upperjaw.stl" and first["jaw"] == "upper"
    assert first["status"] == "ok" and first["watertight"] == "yes"
    assert "volume_ml" not in first and float(first["height_mm"]) > 6      # no resin figures
    saved = json.load(open(os.path.join(out.run_dir, "settings.json"), encoding="utf-8"))
    assert saved["base"] == 6.0 and saved["print_orientation"] is True


def test_a_second_run_never_overwrites_the_first(study, tmp_path):
    first, second = run(study, tmp_path / "casts"), run(study, tmp_path / "casts")
    assert first.run_dir != second.run_dir and len(rows(first.run_dir)) == len(rows(second.run_dir))


def test_bite_position_is_kept_when_print_orientation_is_off(tmp_path):
    save(upper(), tmp_path / "s" / "a_upper.stl")
    save(lower(), tmp_path / "s" / "a_lower.stl")
    out = run(tmp_path / "s", tmp_path / "out", settings={"print_orientation": False})
    up = trimesh.load(os.path.join(out.run_dir, "a_upper.stl"))
    lo = trimesh.load(os.path.join(out.run_dir, "a_lower.stl"))
    assert up.centroid[2] > lo.centroid[2] + 5


def test_hollow_settings_are_applied_and_reported(tmp_path):
    save(lower(), tmp_path / "s" / "lower.stl")
    out = run(tmp_path / "s", tmp_path / "out", settings={"hollow": True, "drain_holes": 2})
    row = rows(out.run_dir)[0]
    assert (row["type"], row["holes_asked"], row["holes_cut"], row["holes_verified"]) == ("hollow", "2", "2", "yes")


def test_a_scan_with_no_jaw_in_its_name_is_built_teeth_up(tmp_path):
    m = lower()
    m.apply_transform(core.rot180x())                   # exported upside down
    save(m, tmp_path / "s" / "scan7.stl")
    out = run(tmp_path / "s", tmp_path / "out")
    cast = trimesh.load(os.path.join(out.run_dir, "scan7.stl"))
    top = cast.vertices[cast.vertices[:, 2] > cast.bounds[1, 2] - 0.3]
    # teeth up: the highest points are the ridge in the middle of the band, not its two rims
    centre = circle_centre(cast)
    r = np.linalg.norm(top[:, :2] - centre, axis=1)
    assert 23.0 < np.median(r) < 27.0 and r.std() < 1.5


def circle_centre(mesh):
    """Centre of the horseshoe (radius about 25) seen from above."""
    xy = mesh.vertices[:, :2]
    A = np.c_[2 * xy, np.ones(len(xy))]
    c = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    return c[:2]


def test_a_broken_file_is_reported_and_the_others_still_run(tmp_path):
    src = tmp_path / "s"
    save(lower(), src / "good" / "lower.stl")
    (src / "bad").mkdir(parents=True)
    (src / "bad" / "lower.stl").write_bytes(b"this is not a mesh")
    save(trimesh.creation.box(extents=[10, 10, 10]), src / "closed" / "lower.stl")
    out = run(src, tmp_path / "out")
    table = {r["folder"]: r for r in rows(out.run_dir)}
    assert (out.built, out.failed) == (1, 2)
    assert table["bad"]["status"] == "failed" and table["bad"]["notes"]
    assert table["closed"]["status"] == "failed" and table["closed"]["notes"]
    assert table["good"]["status"] == "ok"


def test_if_hollowing_fails_the_cast_is_saved_solid_and_marked(tmp_path, monkeypatch):
    real = core.make_cast

    def make_cast(scan, base, trim, smooth, wall=0, *a, **kw):
        if wall:
            raise ValueError("cannot hollow this one")
        return real(scan, base, trim, smooth, wall, *a, **kw)
    monkeypatch.setattr(core, "make_cast", make_cast)
    save(lower(), tmp_path / "s" / "lower.stl")
    out = run(tmp_path / "s", tmp_path / "out", settings={"hollow": True})
    row = rows(out.run_dir)[0]
    assert row["status"] == "warning" and row["type"] == "solid" and "solid" in row["notes"]
    assert os.path.isfile(os.path.join(out.run_dir, "lower.stl"))


def test_jaws_that_do_not_share_a_frame_are_marked(tmp_path):
    far = upper()
    far.apply_translation([60, 0, 0])
    save(far, tmp_path / "s" / "upper.stl")
    save(lower(), tmp_path / "s" / "lower.stl")
    out = run(tmp_path / "s", tmp_path / "out")
    assert all(r["status"] == "warning" and "bite" in r["notes"] for r in rows(out.run_dir))


def test_the_left_out_file_still_gets_a_line(tmp_path):
    save(lower(), tmp_path / "s" / "scan1.stl")
    save(lower(), tmp_path / "s" / "scan1.ply")
    out = run(tmp_path / "s", tmp_path / "out", settings={"save_all_types": False})
    table = {r["scan"]: r for r in rows(out.run_dir)}
    assert table["scan1.ply"]["status"] == "not built" and "your choice" in table["scan1.ply"]["notes"]
    assert (out.built, out.not_built) == (1, 1)


def test_cancel_keeps_what_was_finished(study, tmp_path):
    done = []
    out = run(study, tmp_path / "casts", should_stop=lambda: bool(done),
              progress=lambda i, n, text: None, picture=lambda m, p: done.append(no_picture(m, p)))
    assert out.cancelled and out.built == 2                       # the first pair only
    assert [r["folder"] for r in rows(out.run_dir)] == ["Case01", "Case01"]


def test_progress_counts_cases(study, tmp_path):
    seen = []
    run(study, tmp_path / "casts", progress=lambda i, n, text: seen.append((i, n)))
    assert seen[0] == (0, 3) and seen[-1] == (3, 3) and [i for i, _ in seen] == sorted(i for i, _ in seen)


def test_the_save_folder_must_be_outside_the_scans_folder(study):
    for bad in (study, study / "casts"):
        with pytest.raises(ValueError, match="outside"):
            run(study, bad)
    assert not (study / "casts").exists()


def test_an_empty_folder_says_so(tmp_path):
    (tmp_path / "s").mkdir()
    with pytest.raises(ValueError, match="No scan files"):
        run(tmp_path / "s", tmp_path / "out")


def test_renaming_hides_the_original_names(tmp_path):
    src = tmp_path / "s"
    save(upper(), src / "John Smith" / "Smith_upper.stl")
    save(lower(), src / "John Smith" / "Smith_lower.stl")
    (src / "Jane Doe").mkdir()
    (src / "Jane Doe" / "Doe.stl").write_bytes(b"broken")
    out = run(src, tmp_path / "out", settings={"rename": True})
    made = files_under(out.run_dir)
    assert "Case_002/upper.stl" in made and "Case_002/lower.stl" in made and "names_key.csv" in made
    everything_else = " ".join(made) + open(os.path.join(out.run_dir, "results.csv"), encoding="utf-8-sig").read()
    assert "Smith" not in everything_else and "Doe" not in everything_else
    key = open(os.path.join(out.run_dir, "names_key.csv"), encoding="utf-8-sig").read()
    assert "Smith_upper.stl" in key and "Doe.stl" in key


def test_a_real_picture_is_drawn(tmp_path):
    save(lower(), tmp_path / "s" / "lower.stl")
    out = batch.run_batch(str(tmp_path / "s"), str(tmp_path / "out"), batch.Settings())
    png = os.path.join(out.run_dir, "pictures", "lower.png")
    assert open(png, "rb").read(8) == b"\x89PNG\r\n\x1a\n" and os.path.getsize(png) > 5000


@pytest.mark.parametrize("turn", [0, 70, 200, 315])
def test_every_arch_is_pictured_from_the_same_side(turn):
    m = horseshoe()
    m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn), [0, 0, 1]))
    out = batch._face_viewer(m)
    xy = out.vertices[:, :2] - out.bounds.mean(axis=0)[:2]
    angle = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    assert not (np.abs(angle - 90) < 30).any()          # the open end points away from the viewer
    assert (np.abs(angle + 90) < 5).any()               # and the front points towards them
