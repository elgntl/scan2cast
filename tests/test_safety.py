"""Safe export, honest errors and no stale results (found by the Dec 2026 audit)."""
import time

import numpy as np
import pytest
import trimesh
from PySide6 import QtWidgets

import scan2cast as app
import scan2cast_core as core
import scan2cast_text_ui as text_ui
from conftest import horseshoe

Msg = QtWidgets.QMessageBox


def _generate_and_wait(w):
    qa = app.QtWidgets.QApplication.instance()
    w.generate()
    while w._thread is not None:
        qa.processEvents()


@pytest.fixture
def window():
    qa = app.QtWidgets.QApplication.instance() or app.QtWidgets.QApplication([])
    w = app.Window()
    lower = horseshoe()
    upper = horseshoe()
    upper.apply_transform(core.rot180x())
    upper.apply_translation([0, 0, 13])
    w.raw = {"upper": upper, "lower": lower}
    w.refresh_frame()
    yield w
    while w._thread is not None:
        w._cancel_build()
        qa.processEvents()
    w.text.wait()
    w.close()


@pytest.fixture
def ready(window):
    _generate_and_wait(window)
    return window


@pytest.fixture
def ui(monkeypatch):
    """Record the dialogs and answer them: ui.answer = Msg.Yes / Msg.No."""
    class Dialogs:
        answer = Msg.Yes
        errors, asked = [], []
    d = Dialogs()
    d.errors, d.asked = [], []
    monkeypatch.setattr(Msg, "critical", lambda *a, **k: d.errors.append(a[2]))
    monkeypatch.setattr(Msg, "warning", lambda *a, **k: d.asked.append(a[2]) or d.answer)
    monkeypatch.setattr(Msg, "question", lambda *a, **k: d.asked.append(a[2]) or d.answer)
    return d


def save_to(monkeypatch, path):
    monkeypatch.setattr(app.QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))


# ---------------------------------------------------------------- export

def test_export_never_overwrites_a_loaded_scan(ready, ui, monkeypatch, tmp_path):
    scan = tmp_path / "case_lower.stl"
    scan.write_bytes(b"the original scan")
    ready.paths = {"lower": str(scan)}
    save_to(monkeypatch, tmp_path / "case.stl")
    ready.export()
    assert scan.read_bytes() == b"the original scan"
    assert len(ui.errors) == 1 and "case_lower.stl" in ui.errors[0]
    assert not (tmp_path / "case_upper.stl").exists()          # nothing was written


def test_export_asks_before_replacing_an_older_export(ready, ui, monkeypatch, tmp_path):
    old = tmp_path / "case_lower.stl"
    old.write_bytes(b"an older export")
    save_to(monkeypatch, tmp_path / "case.stl")
    ui.answer = Msg.No
    ready.export()
    assert old.read_bytes() == b"an older export" and not (tmp_path / "case_upper.stl").exists()
    ui.answer = Msg.Yes
    ready.export()
    assert trimesh.load(old).is_watertight and (tmp_path / "case_upper.stl").exists()


def test_a_folder_in_the_way_stops_the_export_before_anything_is_written(ready, ui, monkeypatch, tmp_path):
    (tmp_path / "case_lower.stl").mkdir()
    save_to(monkeypatch, tmp_path / "case.stl")
    ready.export()
    assert len(ui.errors) == 1 and not (tmp_path / "case_upper.stl").exists()


def test_a_failed_write_leaves_no_half_finished_set(tmp_path):
    new, kept = tmp_path / "new.stl", tmp_path / "kept.stl"
    kept.write_bytes(b"old")
    with pytest.raises(OSError):
        app.write_group({new: b"A", kept: b"B", tmp_path / "missing" / "x.stl": b"C"})
    assert not new.exists()                      # a file made by this export is removed again
    assert kept.read_bytes() == b"old"           # a file it replaced is put back


def test_export_waits_for_the_casts_to_match_the_settings(ready, ui, monkeypatch, tmp_path):
    save_to(monkeypatch, tmp_path / "case.stl")
    built = ready.base.value()
    ready.base.setValue(built + 2)
    assert not ready.b_save.isEnabled()
    assert ready.b_gen.text() == "Regenerate before export"
    assert "Regenerate" in ready.status.text()
    ready.export()
    assert len(ui.errors) == 1 and not list(tmp_path.iterdir())
    ready.base.setValue(built)
    assert ready.b_save.isEnabled() and ready.b_gen.text() == "Generate casts"


def test_the_drain_gap_counts_as_a_setting(ready):
    ready.hollow_cb.setChecked(True)
    _generate_and_wait(ready)
    ready.drain_gap.setValue(ready.drain_gap.value() + 3)
    assert not ready.b_save.isEnabled()


def test_export_warns_when_the_drain_holes_could_not_be_checked(ready, ui, monkeypatch, tmp_path):
    ready.hollow_cb.setChecked(True)
    _generate_and_wait(ready)
    ready.reports["lower"].update(drain_requested=2, drain_holes=0, drain_verified=False)
    save_to(monkeypatch, tmp_path / "case.stl")
    ui.answer = Msg.No
    ready.export()
    assert any("lower" in q.lower() and "drain" in q.lower() for q in ui.asked)
    assert not list(tmp_path.iterdir())


def test_no_drain_warning_when_the_holes_were_switched_off(ready, ui, monkeypatch, tmp_path):
    ready.hollow_cb.setChecked(True)
    ready.drain_cb.setChecked(False)
    _generate_and_wait(ready)
    save_to(monkeypatch, tmp_path / "case.stl")
    ready.export()
    assert not any("drain" in q.lower() for q in ui.asked)
    assert (tmp_path / "case_lower.stl").exists()


# ---------------------------------------------------------------- errors

def test_a_real_error_is_not_reported_as_a_cancellation(monkeypatch):
    def fake(job, *a, progress, **kw):
        if job == "bad":
            raise ValueError("lower failed")
        time.sleep(.15)
        progress(.1, "step")
    monkeypatch.setattr(core, "make_cast", fake)
    with pytest.raises(ValueError, match="lower failed"):
        app.build_all({"upper": "ok", "lower": "bad"}, (8, 0, 4), lambda *a: None, workers=2)


def test_a_cast_with_no_volume_is_not_sound():
    good = dict(watertight=True, winding_ok=True, volume=10.0)
    assert core._sound(good)
    for volume in (0.0, -1.0, float("nan"), float("inf")):
        assert not core._sound({**good, "volume": volume})


# ---------------------------------------------------------------- text and files

def test_deleting_a_label_cannot_break_the_next_export(ready):
    t = ready.text
    t.add(); t.set_cast("upper"); t.panel.text_edit.setText("A")
    t.add(); t.set_cast("lower"); t.panel.text_edit.setText("B")
    t.wait()
    key = t._merge_key("lower")
    t._merged["lower"] = (key, None, {1: [("error", "pretend this label could not be made")]})
    t._select(0)
    t.delete()                       # the lower label moves from position 1 to 0
    out, problems = t.for_export()   # must not look up the old position 1
    assert set(out) == {"upper", "lower"}


def test_clear_all_empties_the_text_box(ready):
    ready.text.add()
    ready.text.panel.text_edit.setText("Case 11")
    ready.clear_all()
    assert ready.text.panel.text_edit.text() == ""


def test_the_text_warning_uses_the_hole_size_the_cast_was_built_with(ready, monkeypatch):
    ready.hollow_cb.setChecked(True)
    _generate_and_wait(ready)
    ready.text.add(); ready.text.set_cast("lower")
    ready.drain_size.setValue(2.0)                    # changed after the build
    seen = []
    real = text_ui.tx.check_label
    monkeypatch.setattr(text_ui.tx, "check_label",
                        lambda *a, **k: seen.append(k.get("drain_mm")) or real(*a, **k))
    ready.text._describe()
    assert seen and all(mm == 4.0 for mm in seen)


def test_a_file_name_cannot_inject_markup_into_the_status(ready):
    ready.paths = {"lower": "C:/scans/<b>bold.stl", "upper": "C:/scans/x.stl"}
    ready.refresh_status()
    assert "&lt;b&gt;bold.stl" in ready.lbl_lo.text() and "<b>bold" not in ready.lbl_lo.text()


# ---------------------------------------------------------------- loading jaws

@pytest.fixture
def files(tmp_path):
    out = {}
    for i, name in enumerate(("scanA", "scanB", "scanC")):
        m = horseshoe(radius=25 + i)
        out[name] = str(tmp_path / f"{name}.stl")
        m.export(out[name])
    return out


def test_replacing_a_loaded_jaw_asks_first(window, ui, files, monkeypatch):
    window.clear_all()
    window.load_files({"lower": files["scanA"], "upper": files["scanB"]})
    monkeypatch.setattr(app.QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (files["scanC"], ""))
    ui.answer = Msg.No
    window.load_role("upper")
    assert window.paths["upper"] == files["scanB"] and "scanA" in ui.asked[-1]
    ui.answer = Msg.Yes
    window.load_role("upper")
    assert window.paths["upper"] == files["scanC"] and window.paths["lower"] == files["scanA"]


def test_adding_the_second_jaw_does_not_ask(window, ui, files, monkeypatch):
    window.clear_all()
    window.load_files({"lower": files["scanA"]})
    monkeypatch.setattr(app.QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (files["scanB"], ""))
    window.load_role("upper")
    assert ui.asked == [] and set(window.paths) == {"upper", "lower"}


def test_one_file_cannot_be_both_jaws(window, ui, files, monkeypatch):
    window.clear_all()
    window.load_files({"lower": files["scanA"]})
    monkeypatch.setattr(app.QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (files["scanA"], ""))
    window.open_upper()
    assert len(ui.errors) == 1 and "upper" not in window.paths
