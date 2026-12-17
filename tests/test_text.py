"""Raised and engraved text on casts."""
import io

import numpy as np
import pytest
import trimesh
from PySide6 import QtWidgets

import scan2cast_core as core
import scan2cast_text as tx
from conftest import horseshoe

QA = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])   # fonts need Qt


def block(size=(60, 20, 30)):
    """A plain box standing on z = 0; its front wall is at y = -size[1] / 2."""
    m = trimesh.creation.box(extents=size)
    m.apply_translation([0, 0, size[2] / 2])
    return m


FRONT = [0, -10, 15]          # middle of the box's front wall


def label(text="Case 12", style="raised", size=5.0, depth=0.6, anchor=FRONT, angle=0.0):
    return tx.Label(text=text, style=style, size=size, depth=depth,
                    anchor=np.asarray(anchor, float), angle=angle)


def apply(mesh, *labels, role="lower", hollow=False):
    return tx.apply_labels(mesh, tx.Surface(mesh), list(labels), role=role, hollow=hollow)


# ---------------------------------------------------------------- letters

def test_letters_are_as_tall_as_asked():
    x0, y0, x1, y1 = tx.text_outline("H", 5.0).bounds
    assert y1 - y0 == pytest.approx(5.0, rel=0.08)


def test_a_sentence_is_wider_than_tall_and_centred():
    x0, y0, x1, y1 = tx.text_outline("Case 1274", 4.0).bounds
    assert x1 - x0 > 3 * (y1 - y0)
    assert x0 + x1 == pytest.approx(0, abs=0.05) and y0 + y1 == pytest.approx(0, abs=0.05)


def test_arabic_has_letters():
    assert tx.text_outline("أحمد محمد", 4.0).area > 5


def test_empty_text_is_refused():
    with pytest.raises(tx.TextError):
        tx.text_outline("   ", 4.0)


# ---------------------------------------------------------------- merging

def test_raised_text_adds_the_letters():
    cast = block()
    out, _ = apply(cast, label(style="raised"))
    want = tx.text_outline("Case 12", 5.0).area * 0.6
    assert out.volume - cast.volume == pytest.approx(want, rel=0.15)
    assert out.bounds[0, 1] == pytest.approx(-10.6, abs=0.05)


def test_engraved_text_removes_the_letters():
    cast = block()
    out, _ = apply(cast, label(style="engraved"))
    want = tx.text_outline("Case 12", 5.0).area * 0.6
    assert cast.volume - out.volume == pytest.approx(want, rel=0.15)
    assert out.bounds[0, 1] == pytest.approx(-10, abs=0.01)


def test_the_cast_passed_in_is_not_changed():
    cast = block()
    before = cast.vertices.copy()
    apply(cast, label())
    assert np.array_equal(cast.vertices, before)


@pytest.mark.parametrize("text", ["Case 1274", "أحمد محمد", "Dr. Ali - 12/17"])
@pytest.mark.parametrize("style", ["raised", "engraved"])
def test_still_watertight_after_saving_as_stl(text, style):
    out, _ = apply(block(), label(text=text, style=style))
    back = trimesh.load(io.BytesIO(out.export(file_type="stl")), file_type="stl")
    assert back.is_watertight and back.is_winding_consistent


def test_text_reads_the_right_way_round():
    # an L is heavy at the bottom-left; seen from the front of the box, left is -x
    cast = block()
    solid = tx.letters_mesh(tx.Surface(cast), label(text="L", size=10.0), role="lower")
    c = solid.center_mass
    x0, x1 = solid.bounds[:, 0]
    z0, z1 = solid.bounds[:, 2]
    assert c[0] < (x0 + x1) / 2 - 0.5 and c[2] < (z0 + z1) / 2 - 0.5


def test_text_on_the_upper_reads_upright_in_the_bite():
    cast = block()
    solid = tx.letters_mesh(tx.Surface(cast), label(text="L", size=10.0), role="upper")
    bite = core.flip(solid)                      # how the upper cast is shown
    c = bite.center_mass
    z0, z1 = bite.bounds[:, 2]
    assert c[2] < (z0 + z1) / 2 - 0.5


def test_rotating_90_degrees_makes_the_text_tall():
    s = tx.Surface(block())
    flat = tx.letters_mesh(s, label(text="IIIII", size=3.0), role="lower")
    turned = tx.letters_mesh(s, label(text="IIIII", size=3.0, angle=90), role="lower")
    assert flat.extents[0] > flat.extents[2] and turned.extents[2] > turned.extents[0]


# ---------------------------------------------------------------- curved walls

def test_letters_bend_around_a_curved_wall():
    cyl = trimesh.creation.cylinder(radius=15, height=30, sections=360)
    cyl.apply_translation([0, 0, 15])
    lab = label(text="IIIIIIIIIIII", size=5.0, depth=0.8, anchor=[0, -15, 15])
    out, _ = apply(cyl, lab)
    r = np.hypot(out.vertices[:, 0], out.vertices[:, 1])
    side = (out.vertices[:, 2] > 2) & (out.vertices[:, 2] < 28)
    assert r[side].max() == pytest.approx(15.8, abs=0.08)
    solid = tx.letters_mesh(tx.Surface(cyl), lab, role="lower")
    ang = np.degrees(np.arctan2(solid.vertices[:, 0], -solid.vertices[:, 1]))
    width = tx.text_outline("IIIIIIIIIIII", 5.0).bounds
    assert ang.max() - ang.min() == pytest.approx(np.degrees((width[2] - width[0]) / 15), rel=0.08)


# ---------------------------------------------------------------- safety

def shell(wall):
    outer = block()
    inner = trimesh.creation.box(extents=(60 - 2 * wall, 20 - 2 * wall, 30))
    inner.apply_translation([0, 0, 15 - wall])
    inner.invert()
    return trimesh.util.concatenate([outer, inner])


def test_engraving_leaves_a_millimetre_of_wall():
    cast = shell(1.6)
    out, notes = apply(cast, label(style="engraved", depth=1.5), hollow=True)
    removed = cast.volume - out.volume
    want = tx.text_outline("Case 12", 5.0).area * 0.6
    assert removed == pytest.approx(want, rel=0.2)
    assert any("0.6 mm" in n for n in notes[0])


def test_engraving_a_wall_too_thin_is_refused():
    with pytest.raises(tx.TextError, match="too thin"):
        apply(shell(1.1), label(style="engraved"), hollow=True)


def test_text_off_the_edge_is_refused():
    with pytest.raises(tx.TextError, match="edge"):
        apply(block(), label(anchor=[29.5, -10, 29.5], size=8.0))


@pytest.mark.parametrize("style", ["raised", "engraved"])
def test_text_under_the_cast_is_refused(style):
    with pytest.raises(tx.TextError, match="under the cast"):
        apply(block(), label(style=style, anchor=[0, 0, 0]))


def test_text_hanging_below_the_bottom_edge_is_refused():
    with pytest.raises(tx.TextError, match="under the cast"):
        apply(block(), label(text="HH", size=6.0, anchor=[0, -10, 2.6]))


def test_warns_when_the_text_is_on_the_scan():
    cast = block()
    pts, _ = trimesh.sample.sample_surface(cast, 60000, seed=1)
    notes = tx.check_label(tx.Surface(cast), label(), role="lower", scan_points=pts)
    assert any("teeth" in n for n in notes)
    assert not any("teeth" in n for n in
                   tx.check_label(tx.Surface(cast), label(), role="lower", scan_points=pts + 500))


def test_warns_when_the_text_is_over_a_drain_hole():
    s = tx.Surface(block())
    notes = tx.check_label(s, label(), role="lower",
                           drains=[([0, 0, 15], [0, -12, 15])], drain_mm=4.0)
    assert any("drain" in n for n in notes)


# ---------------------------------------------------------------- quick spots

@pytest.fixture(scope="module")
def cast():
    solid, report = core.make_cast(horseshoe(), 8, 0, 4)
    assert report["watertight"]
    return tx.Surface(solid)


# the synthetic horseshoe opens towards -x, so its front is +x
def test_front_of_the_arch_is_found(cast):
    assert tx.front_direction(cast) == pytest.approx([1, 0, 0], abs=0.12)


@pytest.mark.parametrize("role,spot,axis,sign", [
    ("lower", "front", 0, +1), ("lower", "right", 1, -1), ("lower", "left", 1, +1),
    ("upper", "front", 0, +1), ("upper", "right", 1, +1), ("upper", "left", 1, -1),
])
def test_quick_spots_land_on_the_right_side(cast, role, spot, axis, sign):
    # upper casts are shown rotated 180 degrees about x, which swaps their local y
    p = tx.quick_spot(cast, spot, role, size=3.0)
    assert sign * p[axis] > 20
    assert p[2] < cast.zmin + 8


def test_back_is_behind_the_front(cast):
    assert tx.quick_spot(cast, "back", "lower", size=3.0)[0] < \
           tx.quick_spot(cast, "front", "lower", size=3.0)[0] - 5


def test_every_quick_wall_spot_takes_a_small_label(cast):
    for spot in ("front", "left", "right"):
        lab = label(text="12", size=2.5, anchor=tx.quick_spot(cast, spot, "lower", size=2.5))
        out, _ = tx.apply_labels(cast.mesh, cast, [lab], role="lower")
        assert out.is_watertight, spot


# ---------------------------------------------------------------- moving

def test_nudge_right_moves_the_text_right_along_the_wall():
    s = tx.Surface(block())
    p = tx.nudge(s, np.asarray(FRONT, float), "lower", du=0.5, dv=0)
    assert p == pytest.approx([0.5, -10, 15], abs=0.02)


def test_nudge_up_on_the_upper_follows_the_bite_view():
    s = tx.Surface(block())
    p = tx.nudge(s, np.asarray(FRONT, float), "upper", du=0, dv=0.5)
    assert p == pytest.approx([0, -10, 14.5], abs=0.02)


def test_nudge_off_the_cast_stays_put():
    s = tx.Surface(block())
    p0 = np.array([29.9, -10, 15.0])
    p = tx.nudge(s, p0, "lower", du=15, dv=0)
    assert np.linalg.norm(p - p0) < 16 and s.distance(p) < 0.05


# ---------------------------------------------------------------- what is drawn while editing

def drawn(cast, lab, hollow=False):
    """Everything the 3D view draws for `cast` with one text on it, as one Surface."""
    look = tx.place_letters(tx.Surface(cast), lab, "lower", hollow)
    parts = [tx.letters_of(look)]
    if lab.style == "engraved":
        rest, patch = tx.LiveCut(cast).update([look])
        for P, N, F in (rest, patch):
            if len(F):
                parts.append(trimesh.Trimesh(P, F, process=False))
    else:
        parts.append(cast)
    return tx.Surface(trimesh.util.concatenate(parts))


def seen_at(view, x, z):
    """How far out (y) the drawing is, looking straight at the front wall at (x, z)."""
    return view.hit([x, -30, z], [x, 0, z])[1]


def test_drawn_engraving_is_really_cut_in():
    view = drawn(block(), label(text="I", style="engraved", size=10, depth=0.8))
    assert seen_at(view, 0, 15) == pytest.approx(-9.2, abs=0.05)      # the floor of the letter
    assert seen_at(view, 6, 15) == pytest.approx(-10, abs=0.02)       # the wall next to it


def test_drawn_raised_letters_stick_out():
    view = drawn(block(), label(text="I", style="raised", size=10, depth=0.8))
    assert seen_at(view, 0, 15) == pytest.approx(-10.8, abs=0.05)
    assert seen_at(view, 6, 15) == pytest.approx(-10, abs=0.02)


def test_drawn_engraving_is_as_shallow_as_the_export_will_be():
    look = tx.place_letters(tx.Surface(shell(1.6)), label(style="engraved", depth=1.5),
                            "lower", hollow=True)
    assert look.depth == pytest.approx(0.6)


def test_text_that_cannot_be_made_is_not_drawn():
    with pytest.raises(tx.TextError, match="under the cast"):
        tx.place_letters(tx.Surface(block()), label(style="raised", anchor=[0, 0, 0]), "lower")


def test_two_engravings_are_both_cut():
    cast = block()
    s = tx.Surface(cast)
    looks = [tx.place_letters(s, label(text="I", style="engraved", size=8, depth=0.8,
                                       anchor=[x, -10, 15]), "lower") for x in (-20, 20)]
    parts = [tx.letters_of(k) for k in looks]
    for P, N, F in tx.LiveCut(cast).update(looks):
        if len(F):
            parts.append(trimesh.Trimesh(P, F, process=False))
    view = tx.Surface(trimesh.util.concatenate(parts))
    assert seen_at(view, -20, 15) == pytest.approx(-9.2, abs=0.05)
    assert seen_at(view, 20, 15) == pytest.approx(-9.2, abs=0.05)
    assert seen_at(view, 0, 15) == pytest.approx(-10, abs=0.02)


def test_moving_an_engraving_a_little_does_not_resend_the_whole_cast():
    cast = block()
    s, cut = tx.Surface(cast), tx.LiveCut(cast)
    lab = label(text="I", style="engraved", size=6)
    rest, _ = cut.update([tx.place_letters(s, lab, "lower")])
    lab.anchor = lab.anchor + [1, 0, 0]
    again, _ = cut.update([tx.place_letters(s, lab, "lower")])
    assert again is rest


# ---------------------------------------------------------------- inside a hollow cast

@pytest.fixture(scope="module")
def hollow():
    solid, report = core.make_cast(horseshoe(), 8, 0, 4, hollow_mm=2.0, drain_holes=2)
    assert report["hollow"] and report["drain_holes"] == 2
    return tx.Surface(solid, drains=report["drain_at"], drain_mm=4.0)


def outside_front(s):
    return tx.quick_spot(s, "front", "lower", size=2.5)


def inside_front(s):
    """The inner side of the same front wall: the next surface behind the outer one."""
    p = outside_front(s)
    n = s.normal(p)
    return s.hit(p - n * 0.1, p - n * 8)


@pytest.mark.parametrize("style", ["raised", "engraved"])
def test_text_on_the_inside_of_the_hollow_is_refused(hollow, style):
    lab = label(text="1", size=2.0, depth=0.3, style=style, anchor=inside_front(hollow))
    with pytest.raises(tx.TextError, match="inside the hollow"):
        tx.place_letters(hollow, lab, "lower", hollow=True)


def test_text_on_the_outside_of_a_hollow_cast_is_fine(hollow):
    lab = label(text="1", size=2.5, anchor=outside_front(hollow))
    tx.place_letters(hollow, lab, "lower", hollow=True)


def test_every_surface_of_a_hollow_cast_is_known(hollow):
    assert hollow.zone(outside_front(hollow)) == tx.OUTSIDE
    assert hollow.zone(inside_front(hollow)) == tx.INSIDE
    V = np.asarray(hollow.mesh.vertices)
    assert hollow.zone(V[np.argmax(V[:, 2])]) == tx.OUTSIDE              # the top of the teeth


def test_the_inside_of_a_drain_hole_counts_as_inside(hollow):
    a, b = (np.asarray(x) for x in hollow.drains[0])
    d = (b - a) / np.linalg.norm(b - a)
    out = hollow.hit(b + d * 0.1 + [0, 0, 3.0], a + [0, 0, 3.0])         # wall above the hole
    mid = out - d * 1.0
    mid[2] = a[2] + 0.2                                                  # in the hole, mid-wall
    top_of_arch = hollow.hit(mid, mid + [0, 0, 2.5])
    assert top_of_arch is not None and hollow.zone(top_of_arch) == tx.INSIDE
