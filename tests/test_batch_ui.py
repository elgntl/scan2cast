"""The Research mode window."""
import json
import os

import pytest

import scan2cast as app
import scan2cast_core as core
from conftest import horseshoe


@pytest.fixture
def window():
    qa = app.QtWidgets.QApplication.instance() or app.QtWidgets.QApplication([])
    w = app.Window()
    yield w
    if w.research is not None:
        w.research.stop_and_wait()
    w.close()
    qa.processEvents()


@pytest.fixture
def study(tmp_path):
    src = tmp_path / "scans"
    for case in ("A", "B"):
        (src / case).mkdir(parents=True)
        horseshoe().export(src / case / "lower.stl")
    return src


def open_dialog(window):
    window.b_research.click()
    return window.research


def wait(dialog):
    qa = app.QtWidgets.QApplication.instance()
    while dialog.running:
        qa.processEvents()


def test_the_button_opens_research_mode_with_the_main_settings(window):
    window.base.setValue(5.5)
    window.hollow_cb.setChecked(True)
    window.drain_count.setValue(4)
    d = open_dialog(window)
    assert d.isVisible()
    s = d.settings()
    assert (s.base, s.hollow, s.drain_holes) == (5.5, True, 4)
    assert s.print_orientation and s.save_all_types and not s.rename


def test_it_shows_what_it_found_in_the_folder(window, study):
    d = open_dialog(window)
    d.set_source(str(study))
    assert d.found.text() == "Found: 2 single jaws"


def test_the_choices_reach_the_settings(window):
    d = open_dialog(window)
    d.only_first.setChecked(True)
    d.rename.setChecked(True)
    d.print_cb.setChecked(False)
    s = d.settings()
    assert not s.save_all_types and s.rename and not s.print_orientation


def test_hollow_settings_show_only_for_hollow_casts(window):
    d = open_dialog(window)
    assert not d.hollow_box.isVisibleTo(d)
    d.hollow.setChecked(True)
    assert d.hollow_box.isVisibleTo(d)


def test_a_run_saves_the_casts_and_says_what_happened(window, study, tmp_path):
    d = open_dialog(window)
    d.set_source(str(study))
    d.dest.setText(str(tmp_path / "casts"))
    d.base.setValue(6)
    d.start()
    assert d.running and not d.b_start.isEnabled() and d.b_cancel.isEnabled()
    wait(d)
    run = d.result.run_dir
    assert os.path.isfile(os.path.join(run, "A", "lower.stl"))
    assert os.path.getsize(os.path.join(run, "pictures", "B", "lower.png")) > 5000
    assert json.load(open(os.path.join(run, "settings.json"), encoding="utf-8"))["base"] == 6.0
    assert "2 casts saved" in d.summary.text() and d.b_open.isEnabled()
    assert d.b_start.isEnabled() and not d.b_cancel.isEnabled()


def test_a_bad_folder_is_explained_and_nothing_starts(window, study, monkeypatch):
    errors = []
    monkeypatch.setattr(app.QtWidgets.QMessageBox, "critical", lambda *a, **k: errors.append(a[2]))
    d = open_dialog(window)
    d.set_source(str(study))
    d.dest.setText(str(study / "casts"))
    d.start()
    assert not d.running and len(errors) == 1 and "outside" in errors[0]


def test_closing_during_a_run_cancels_it_first(window, study, tmp_path):
    d = open_dialog(window)
    d.set_source(str(study))
    d.dest.setText(str(tmp_path / "casts"))
    d.start()
    d.close()
    assert d.isVisible()                       # stays until the run has stopped
    wait(d)
    app.QtWidgets.QApplication.instance().processEvents()
    assert not d.isVisible()


def test_the_tutorial_explains_research_mode(window):
    steps = {title: (target, body) for target, title, body in window.tutorial_steps()}
    target, body = steps["Research mode"]
    assert target is window.b_research
    for word in ("folder", "results.csv", "subfolders"):
        assert word in body, word


def test_research_mode_waits_while_casts_are_being_made(window):
    qa = app.QtWidgets.QApplication.instance()
    window.raw = {"lower": horseshoe()}
    window.refresh_frame()
    window.generate()
    assert not window.b_research.isEnabled()
    while window._thread is not None:
        qa.processEvents()
    assert window.b_research.isEnabled()
