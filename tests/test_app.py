import numpy as np
import pytest

import scan2cast as app
import scan2cast_core as core
from conftest import horseshoe


def test_build_all_reports_percent_across_both_arches():
    seen = []
    out = app.build_all({"upper": horseshoe(), "lower": horseshoe()}, (8, 0, 4),
                        lambda pct, text: seen.append((pct, text)), workers=1)
    pcts = [p for p, _ in seen]
    assert pcts == sorted(pcts) and pcts[-1] == 100
    assert any(p == 50 for p in pcts)                  # upper done = halfway
    assert seen[0][1].startswith("Upper arch") and seen[-1][1].startswith("Lower arch")
    assert set(out) == {"upper", "lower"}
    assert all(report["watertight"] for _, report in out.values())


def test_build_all_stops_when_asked():
    with pytest.raises(core.Cancelled):
        app.build_all({"upper": horseshoe()}, (8, 0, 4), lambda *a: None, lambda: True)


# ---------------------------------------------------------------- re-generate

@pytest.fixture
def window():
    qa = app.QtWidgets.QApplication.instance() or app.QtWidgets.QApplication([])
    w = app.Window()
    w.raw = {"lower": horseshoe()}
    w.refresh_frame()
    yield w
    while w._thread is not None:
        w._cancel_build()
        qa.processEvents()
    w.close()


def _generate_and_wait(w):
    qa = app.QtWidgets.QApplication.instance()
    w.generate()
    while w._thread is not None:
        qa.processEvents()


def test_generate_again_with_same_settings_reuses_the_casts(window):
    _generate_and_wait(window)
    assert window.cast_local
    cast = window.cast_local["lower"]
    window.generate()
    assert window._thread is None                       # no new build started
    assert window.cast_local["lower"] is cast
    assert "up to date" in window.status.text()


def test_generate_after_a_setting_change_builds_again(window):
    _generate_and_wait(window)
    window.base.setValue(window.base.value() + 1)
    window.generate()
    assert window._thread is not None


# ---------------------------------------------------------------- start-up splash

def test_splash_says_the_app_is_starting():
    qa = app.QtWidgets.QApplication.instance() or app.QtWidgets.QApplication([])
    s = app.make_splash()
    assert isinstance(s, app.QtWidgets.QSplashScreen)
    assert "Starting" in s.message()
    s.close()


def test_splash_is_shown_before_the_heavy_libraries_load():
    src = open(app.__file__, encoding="utf-8").read()
    shown = src.index("SPLASH = make_splash()")
    for heavy in ("import scan2cast_core", "import pyvista", "import numpy", "import trimesh"):
        assert shown < src.index(heavy), heavy


# ---------------------------------------------------------------- opening scans

def test_both_jaws_are_read_at_the_same_time(window, monkeypatch):
    import threading
    import time
    seen = {}

    def slow_load(path):
        seen[path] = threading.current_thread().name
        time.sleep(0.4)
        return horseshoe()
    monkeypatch.setattr(core, "load_raw", slow_load)
    t = time.perf_counter()
    window.load_files({"upper": "u.stl", "lower": "l.stl"})
    took = time.perf_counter() - t
    assert set(window.raw) == {"upper", "lower"}
    assert len(set(seen.values())) == 2                       # two different threads
    assert took < 0.75, f"took {took:.2f} s: files were read one after the other"


# ---------------------------------------------------------------- hollow casts

def test_wall_thickness_only_counts_when_hollow_is_ticked(window):
    window.hollow_cb.setChecked(False)
    assert window.params()[3] == 0
    assert not window.wall.isEnabled()
    window.hollow_cb.setChecked(True)
    window.wall.setValue(2.5)
    assert window.wall.isEnabled()
    assert window.params()[3] == 2.5


def test_ticking_hollow_makes_generate_build_again(window):
    _generate_and_wait(window)
    window.hollow_cb.setChecked(True)
    window.generate()
    assert window._thread is not None


def test_status_says_which_casts_are_hollow(window):
    window.hollow_cb.setChecked(True)
    window.wall.setValue(2.0)
    _generate_and_wait(window)
    assert window.reports["lower"]["watertight"]
    assert "hollow" in window.status.text()


def test_there_is_no_resin_section_or_resin_numbers(window):
    window.hollow_cb.setChecked(True)
    _generate_and_wait(window)
    assert not hasattr(window, "card_resin")
    text = window.status.text()
    assert "mL" not in text and "less resin" not in text and "mm³" not in text


def test_look_underneath_turns_the_camera_to_the_other_side(window):
    window.render(reset=True)
    cam = window.plotter.camera
    before, focus = np.array(cam.position), np.array(cam.focal_point)
    window.b_under.click()
    after = np.array(window.plotter.camera.position)
    assert np.allclose(after - focus, -(before - focus), atol=1e-6)


def test_inside_smoothing_setting(window):
    assert window.inner_smooth.value() == 3.0
    assert not window.inner_smooth.isEnabled()
    window.hollow_cb.setChecked(True)
    assert window.inner_smooth.isEnabled()
    window.inner_smooth.setValue(4.5)
    assert window.params()[4] == 4.5
    _generate_and_wait(window)
    window.inner_smooth.setValue(1.0)
    window.generate()
    assert window._thread is not None             # a changed setting builds again
