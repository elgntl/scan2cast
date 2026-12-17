"""The 'Text on casts' panel."""
import numpy as np
import pytest
import trimesh

import scan2cast as app
from conftest import horseshoe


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
    upper.apply_transform(app.core.rot180x())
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
def one(ready):
    """A window with one text added on the lower cast."""
    ready.text.add()
    ready.text.set_cast("lower")
    ready.text.panel.text_edit.setText("12")
    return ready


def item(w):
    return w.text.selected()


# ---------------------------------------------------------------- the panel

def test_no_text_until_the_casts_exist(window):
    assert not window.text.panel.b_add.isEnabled()
    _generate_and_wait(window)
    assert window.text.panel.b_add.isEnabled()


def test_settings_stay_hidden_until_a_text_is_added(ready):
    p = ready.text.panel
    assert not p.editor.isVisibleTo(ready)
    ready.text.add()
    assert p.editor.isVisibleTo(ready)


def test_a_new_text_is_placed_on_a_cast_right_away(ready):
    ready.text.add()
    it = item(ready)
    assert len(it.places) == 1
    role, place = next(iter(it.places.items()))
    assert ready.text.surface(role).distance(place.anchor) < 0.1


def test_defaults(ready):
    ready.text.add()
    it = item(ready)
    assert (it.style, it.size, it.depth) == ("raised", 4.0, 0.6)


def test_typing_changes_the_words(one):
    one.text.panel.text_edit.setText("Case 1274")
    assert item(one).text == "Case 1274"


def test_style_size_and_depth(one):
    p = one.text.panel
    p.engraved.setChecked(True)
    p.size.setValue(6)
    p.depth.setValue(1.0)
    assert (item(one).style, item(one).size, item(one).depth) == ("engraved", 6.0, 1.0)


def test_several_texts_keep_their_own_settings(one):
    one.text.add()
    one.text.panel.size.setValue(7)
    one.text.panel.list.setCurrentRow(0)
    assert item(one).text == "12" and one.text.panel.size.value() == 4.0


def test_delete(one):
    one.text.delete()
    assert one.text.items == [] and not one.text.panel.editor.isVisibleTo(one)


# ---------------------------------------------------------------- upper, lower, both

def test_both_puts_a_copy_on_each_cast(one):
    one.text.set_cast("both")
    places = item(one).places
    assert set(places) == {"upper", "lower"}
    for role, place in places.items():
        assert one.text.surface(role).distance(place.anchor) < 0.1


def test_back_to_one_cast_drops_the_other_copy(one):
    one.text.set_cast("both")
    one.text.set_cast("upper")
    assert set(item(one).places) == {"upper"}


def test_the_move_choice_only_shows_for_both(one):
    p = one.text.panel
    assert not p.move_who.isVisibleTo(one)
    one.text.set_cast("both")
    assert p.move_who.isVisibleTo(one)


# ---------------------------------------------------------------- position

def test_quick_spots_move_the_text(one):
    one.text.spot("right")
    right = item(one).places["lower"].anchor.copy()
    one.text.spot("left")
    assert np.linalg.norm(item(one).places["lower"].anchor - right) > 20


def test_there_is_no_under_the_base_spot(one):
    assert set(one.text.panel.spots) == {"front", "back", "left", "right"}


def test_nudge_moves_half_a_millimetre(one):
    one.text.spot("front")
    before = item(one).places["lower"].anchor.copy()
    one.text.nudge(1, 0)
    moved = np.linalg.norm(item(one).places["lower"].anchor - before)
    assert moved == pytest.approx(0.5, abs=0.15)


def test_rotate(one):
    one.text.panel.angle.setValue(30)
    assert item(one).places["lower"].angle == 30


def test_one_copy_can_be_turned_on_its_own(one):
    one.text.set_cast("both")
    one.text.set_move_who("upper")
    one.text.panel.angle.setValue(45)
    assert item(one).places["upper"].angle == 45 and item(one).places["lower"].angle == 0


def test_both_copies_move_together_by_default(one):
    one.text.set_cast("both")
    one.text.panel.angle.setValue(20)
    assert {p.angle for p in item(one).places.values()} == {20}


# ---------------------------------------------------------------- mouse

def ray_at(w, role, point):
    """A ray in the 3D view's frame that hits `point` (given in the cast's frame) head on."""
    n = w.text.surface(role).normal(point)
    start, end = point + n * 30, point - n * 5
    if role == "upper":
        T = app.core.rot180x()[:3, :3]
        start, end = T @ start, T @ end
    w.show_upper.setChecked(role == "upper")
    w.show_lower.setChecked(role == "lower")
    return start, end


def test_click_to_place(one):
    target = app.text_ui.tx.quick_spot(one.text.surface("lower"), "left", "lower")
    one.text.panel.b_place.setChecked(True)
    assert one.text.press(*ray_at(one, "lower", target))
    one.text.release()
    assert np.linalg.norm(item(one).places["lower"].anchor - target) < 0.5
    assert not one.text.panel.b_place.isChecked()


def test_clicking_the_other_cast_moves_a_single_text_there(one):
    target = app.text_ui.tx.quick_spot(one.text.surface("upper"), "front", "upper")
    one.text.panel.b_place.setChecked(True)
    assert one.text.press(*ray_at(one, "upper", target))
    one.text.release()
    assert set(item(one).places) == {"upper"}


def test_dragging_the_text_moves_it(one):
    one.text.spot("front")
    start = item(one).places["lower"].anchor.copy()
    end = app.text_ui.tx.nudge(one.text.surface("lower"), start, "lower", du=4, dv=0)
    assert one.text.press(*ray_at(one, "lower", start))
    one.text.drag(*ray_at(one, "lower", end))
    one.text.release()
    assert np.linalg.norm(item(one).places["lower"].anchor - end) < 0.8


def test_pressing_away_from_any_text_is_left_to_the_camera(one):
    one.text.spot("front")
    far = app.text_ui.tx.quick_spot(one.text.surface("lower"), "left", "lower")
    assert not one.text.press(*ray_at(one, "lower", far))


# ---------------------------------------------------------------- generate, clear, export

def test_text_stays_after_generating_again(one):
    one.text.spot("front")
    one.base.setValue(10)
    _generate_and_wait(one)
    place = item(one).places["lower"]
    assert one.text.surface("lower").distance(place.anchor) < 0.1


def test_clear_all_removes_the_text(one):
    one.clear_all()
    assert one.text.items == []


def test_flipping_removes_the_text(one):
    one.flip_scan()
    assert one.text.items == []


def _export(w, tmp_path, monkeypatch):
    monkeypatch.setattr(app.QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "case.stl"), ""))
    w.export()
    return {r: trimesh.load(tmp_path / f"case_{r}.stl") for r in ("upper", "lower")
            if (tmp_path / f"case_{r}.stl").exists()}


def test_raised_text_is_in_the_exported_stl(one, tmp_path, monkeypatch):
    one.text.spot("front")
    out = _export(one, tmp_path, monkeypatch)
    assert out["lower"].is_watertight
    assert out["lower"].volume > one.cast_local["lower"].volume + 1
    assert out["upper"].volume == pytest.approx(one.cast_local["upper"].volume, rel=1e-4)


def test_engraved_text_is_in_the_exported_stl(one, tmp_path, monkeypatch):
    one.text.spot("front")
    one.text.panel.engraved.setChecked(True)
    out = _export(one, tmp_path, monkeypatch)
    assert out["lower"].volume < one.cast_local["lower"].volume - 1


def test_export_asks_before_leaving_out_a_text_that_cannot_be_made(one, tmp_path, monkeypatch):
    item(one).places["lower"].anchor = underneath(one)      # a spot that isn't allowed
    one.text._changed()
    asked = []

    def say_no(parent, title, message, *a):
        asked.append(message)
        return app.QtWidgets.QMessageBox.No
    monkeypatch.setattr(app.QtWidgets.QMessageBox, "warning", say_no)
    out = _export(one, tmp_path, monkeypatch)
    assert asked and "under the cast" in asked[0] and out == {}


# ---------------------------------------------------------------- what the 3D view shows

def actors(w):
    return w.plotter.renderer.actors


def cells(w, name):
    return actors(w)[name].mapper.dataset.n_cells


def color_of(w, name):
    return actors(w)[name].prop.color.hex_rgb


def test_raised_letters_are_drawn_in_the_casts_own_colour(one):
    one.text.spot("front")
    assert color_of(one, "text-0-lower") == app.CAST_COLORS["lower"]


def test_no_old_copy_is_left_behind_when_a_text_moves(one):
    plain = len(one.cast_local["lower"].faces)
    one.text.spot("front")
    one.text.wait()
    one.text.nudge(8, 0)
    assert cells(one, "model-lower") == plain


def test_nothing_on_screen_changes_when_the_background_merge_finishes(one):
    one.text.spot("front")
    before = {n: a for n, a in actors(one).items() if n.startswith(("text-", "model-"))}
    one.text.wait()
    after = {n: a for n, a in actors(one).items() if n.startswith(("text-", "model-"))}
    assert before == after


def test_engraved_text_is_cut_into_the_view_at_once(one):
    one.text.spot("front")
    one.text.panel.engraved.setChecked(True)
    assert "textcut-lower" in actors(one)


def test_deleting_an_engraved_text_gives_the_plain_cast_back(one):
    plain = len(one.cast_local["lower"].faces)
    one.text.spot("front")
    one.text.panel.engraved.setChecked(True)
    one.text.delete()
    assert "textcut-lower" not in actors(one)
    assert "text-0-lower" not in actors(one)
    assert cells(one, "model-lower") == plain


def test_hiding_a_cast_hides_its_text(one):
    one.text.spot("front")
    one.text.panel.engraved.setChecked(True)
    one.show_lower.setChecked(False)
    assert not [n for n in actors(one) if n.startswith(("text", "model-lower"))]


def test_dragging_off_the_cast_edge_keeps_the_text_where_it_fitted(one):
    one.text.spot("front")
    start = item(one).places["lower"].anchor.copy()
    s = one.text.surface("lower")
    edge = start.copy()
    edge[2] = s.zmin + 0.05
    assert one.text.press(*ray_at(one, "lower", start))
    one.text.drag(*ray_at(one, "lower", edge))
    one.text.release()
    place = item(one).places["lower"]
    app.text_ui.tx.place_letters(s, item(one).label("lower"), "lower")    # still a valid spot


# ---------------------------------------------------------------- selection frame

def test_the_selected_text_has_a_blue_frame(one):
    one.text.spot("front")
    assert color_of(one, "text-frame-lower") == app.C_ACCENT


def test_clicking_away_removes_the_frame(one):
    one.text.spot("front")
    one.text.deselect()
    assert "text-frame-lower" not in actors(one)
    assert one.text.selected() is None and len(one.text.items) == 1


def test_the_tutorial_explains_text(window):
    steps = {title: (target, body) for target, title, body in window.tutorial_steps()}
    target, body = steps["Text on casts"]
    assert target is window.card_text
    for word in ("Add text", "Raised", "Engraved", "drag", "Both"):
        assert word in body, word


# ---------------------------------------------------------------- places text can't go

def underneath(w):
    """A point on the underside of the lower cast."""
    V = np.asarray(w.text.surface("lower").mesh.vertices)
    top = V[np.argmax(V[:, 0])]
    s = w.text.surface("lower")
    for x in np.arange(top[0], top[0] - 15, -0.5):
        h = s.hit([x, 0, s.zmin - 5], [x, 0, s.zmin + 0.5])
        if h is not None:
            return h
    raise AssertionError("no underside found")


def test_clicking_under_the_cast_does_not_move_the_text(one):
    one.text.spot("front")
    before = item(one).places["lower"].anchor.copy()
    one.text.panel.b_place.setChecked(True)
    p = underneath(one)
    one.show_upper.setChecked(False)
    assert one.text.press(p - [0, 0, 30], p + [0, 0, 5])
    one.text.release()
    assert np.array_equal(item(one).places["lower"].anchor, before)
    assert "under the cast" in one.text.panel.message.text()
    assert one.text.panel.b_place.isChecked()                # still waiting for a good click


def test_dragging_under_the_cast_leaves_the_text_on_the_side(one):
    one.text.spot("front")
    start = item(one).places["lower"].anchor.copy()
    p = underneath(one)
    assert one.text.press(*ray_at(one, "lower", start))
    one.text.drag(p - [0, 0, 30], p + [0, 0, 5])
    assert "under the cast" in one.text.panel.message.text()
    one.text.release()
    assert np.array_equal(item(one).places["lower"].anchor, start)


def test_nudging_down_stops_before_the_bottom(one):
    one.text.spot("front")
    for _ in range(40):
        one.text.nudge(0, -1)
    s = one.text.surface("lower")
    app.text_ui.tx.place_letters(s, item(one).label("lower"), "lower")        # still allowed
    assert item(one).places["lower"].anchor[2] > s.zmin + 1


def test_turning_the_text_so_it_would_go_under_is_refused(one):
    one.text.panel.text_edit.setText("IIIIIIII")
    one.text.panel.size.setValue(2.5)
    one.text.spot("front")
    for _ in range(40):
        one.text.nudge(0, -1)
    one.text.panel.angle.setValue(90)
    assert item(one).places["lower"].angle == 0 and one.text.panel.angle.value() == 0


def test_dragging_into_the_hollow_leaves_the_text_outside(window):
    window.hollow_cb.setChecked(True)
    _generate_and_wait(window)
    t = window.text
    t.add()
    t.set_cast("lower")
    t.panel.text_edit.setText("1")
    t.panel.size.setValue(2.5)
    t.spot("front")
    start = t.selected().places["lower"].anchor.copy()
    s = t.surface("lower")
    n = s.normal(start)
    inner = s.hit(start - n * 0.1, start - n * 8)
    assert t.press(*ray_at(window, "lower", start))
    t.drag(inner - n * 0.5, inner + n * 0.5)                 # a ray from inside the hollow
    assert "inside the hollow" in t.panel.message.text()
    t.release()
    assert np.array_equal(t.selected().places["lower"].anchor, start)


def test_making_the_text_bigger_slides_it_up_instead_of_under(one):
    one.text.panel.text_edit.setText("HH")
    one.text.panel.size.setValue(3)
    one.text.spot("front")
    for _ in range(40):
        one.text.nudge(0, -1)
    low = item(one).places["lower"].anchor[2]
    one.text.panel.size.setValue(5.5)
    s = one.text.surface("lower")
    app.text_ui.tx.place_letters(s, item(one).label("lower"), "lower")
    assert item(one).places["lower"].anchor[2] > low + 0.5


# ---------------------------------------------------------------- long drags

tx, ui = app.text_ui.tx, app.text_ui


def wall_path(w, steps, role="lower"):
    """Points 1 mm apart along the outer wall, starting at the text and going right."""
    s = w.text.surface(role)
    path = [item(w).places[role].anchor.copy()]
    for _ in range(steps):
        path.append(tx.nudge(s, path[-1], role, du=1, dv=0))
    return path


def side_ray(w, point, role="lower"):
    """A short level ray at `point`, square to the wall."""
    n = w.text.surface(role).normal(point, radius=2.0) * [1, 1, 0]
    n /= np.linalg.norm(n)
    return point + n * 6, point - n * 1.5


@pytest.fixture
def word(one):
    """A window with a word on the front of the lower cast, long enough to grab by one end."""
    p = one.text.panel
    p.text_edit.setText("IIIIII")
    p.size.setValue(2.5)
    one.text.spot("front")
    one.show_upper.setChecked(False)
    return one


@pytest.mark.parametrize("end", [-1, 0, 1])
def test_the_letter_you_hold_stays_under_the_mouse_round_the_curve(word, end):
    t = word.text
    it = item(word)
    look = t._look(it, "lower")[1]
    x0, _, x1, _ = look.wrap.shape.bounds
    u = 0.0 if end == 0 else 0.9 * (x1 if end > 0 else x0)
    held = lambda: t._look(it, "lower")[1].wrap.map(np.array([[u, 0.0, 0.0]]))[0]
    s = t.surface("lower")
    assert t.press(*side_ray(word, held()))
    drift = []
    for p in wall_path(word, 36):
        cursor = tx.nudge(s, p, "lower", du=u, dv=0)
        t.drag(*side_ray(word, cursor))
        drift.append(np.linalg.norm(held() - cursor))
    t.release()
    assert max(drift) < 0.8


def test_a_mouse_that_dips_too_low_slides_the_text_along_the_bottom(word):
    t = word.text
    s = t.surface("lower")
    path = wall_path(word, 25)
    start = path[0].copy()
    assert t.press(*side_ray(word, start))
    for p in path:
        t.drag(*side_ray(word, np.array([p[0], p[1], s.zmin + 0.6])))
    t.release()
    end = item(word).places["lower"].anchor
    assert np.linalg.norm(end[:2] - path[-1][:2]) < 3
    assert end[2] > s.zmin + 1
    tx.place_letters(s, item(word).label("lower"), "lower")


def test_a_mouse_below_the_cast_altogether_still_slides_the_text(word):
    t = word.text
    s = t.surface("lower")
    path = wall_path(word, 25)
    assert t.press(*side_ray(word, path[0]))
    for p in path:
        a, b = side_ray(word, p)
        a[2] = b[2] = s.zmin - 2.5
        assert t._cast_hit(a, b, ("lower",)) is None          # really off the cast
        t.drag(a, b)
    t.release()
    end = item(word).places["lower"].anchor
    assert np.linalg.norm(end[:2] - path[0][:2]) > 12
    tx.place_letters(s, item(word).label("lower"), "lower")


# ---------------------------------------------------------------- turning while dragging

def test_no_turning_in_the_middle_of_the_view():
    assert ui.turn_speed(x=500, grab_x=400, width=1000) == 0


def test_turning_right_and_left_near_the_edges():
    assert ui.turn_speed(x=960, grab_x=500, width=1000) > 0
    assert ui.turn_speed(x=40, grab_x=500, width=1000) < 0


def test_turning_gets_faster_closer_to_the_edge():
    assert ui.turn_speed(x=990, grab_x=500, width=1000) > ui.turn_speed(x=900, grab_x=500, width=1000)


def test_turning_has_a_top_speed_even_outside_the_view():
    assert ui.turn_speed(x=5000, grab_x=500, width=1000) == ui.TURN_DEG_PER_S


def test_grabbing_a_text_that_is_already_at_the_edge_does_not_turn():
    assert ui.turn_speed(x=962, grab_x=960, width=1000) == 0
    assert ui.turn_speed(x=930, grab_x=960, width=1000) == 0        # moving back in
    assert ui.turn_speed(x=995, grab_x=960, width=1000) > 0         # pushing further out


@pytest.fixture
def held_text(word, monkeypatch):
    """The word, grabbed, with the camera square in front and a 1000 px wide view."""
    t = word.text
    cam = word.plotter.camera
    cam.focal_point, cam.position, cam.up = (0, 0, 5), (0, -150, 5), (0, 0, 1)
    monkeypatch.setattr(t, "_view_width", lambda: 1000)
    asked = []
    monkeypatch.setattr(t, "_drag_to_mouse", lambda: asked.append(t._mouse))
    start = item(word).places["lower"].anchor
    assert t.press(*side_ray(word, start))
    t._grab_x = 500
    return word, t, cam, asked


@pytest.mark.parametrize("x, side", [(990, +1), (10, -1)])
def test_holding_the_text_at_an_edge_turns_the_view_that_way(held_text, x, side):
    w, t, cam, asked = held_text
    t._mouse = app.QtCore.QPointF(x, 300)
    before = np.array(cam.position)
    t.turn(0.1)
    after = np.array(cam.position)
    assert side * after[0] > 1                                  # camera swung to that side
    assert after[2] == pytest.approx(before[2], abs=1e-6)       # and stayed level
    assert asked                                                # and the text was moved along


def test_holding_the_text_in_the_middle_leaves_the_view_alone(held_text):
    w, t, cam, asked = held_text
    t._mouse = app.QtCore.QPointF(520, 300)
    before = np.array(cam.position)
    t.turn(0.1)
    assert np.array_equal(np.array(cam.position), before) and not asked


def test_letting_go_stops_the_turning(held_text):
    w, t, cam, asked = held_text
    t._mouse = app.QtCore.QPointF(990, 300)
    t.release()
    before = np.array(cam.position)
    t.turn(0.1)
    assert np.array_equal(np.array(cam.position), before)
    assert not t._turn_timer.isActive()
