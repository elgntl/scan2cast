import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

import scan2cast_core as core
from conftest import horseshoe
from test_hollow import WALL, inside, real_shaped_arch

SIZE = 4.0                                        # the default hole size


def z_base_of(arch):
    return arch["solid"].vertices[:, 2].min()


def wall_points(arch, a, b, z):
    """Points along a hole, at height z, that were wall before it was cut."""
    a, b = np.array(a, float), np.array(b, float)
    a[2] = b[2] = z
    along = a + np.outer(np.linspace(0, 1, 60), b - a)
    return along[inside(arch[0][0], along)]


@pytest.fixture(scope="module")
def arch():
    scan = real_shaped_arch()                     # front at +x, back ends at about +-135 degrees
    out = {"solid": core.make_cast(scan, 8, 0, 4)[0], "scan": scan}
    for n in (0, 1, 2, 3, 4):
        out[n] = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL, drain_holes=n, drain_mm=SIZE)
    return out


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_cast_has_the_chosen_number_of_holes(arch, n):
    cast, report = arch[n]
    assert report["watertight"] and report["winding_ok"]
    assert report["drain_holes"] == n == len(report["drain_at"])
    assert cast.euler_number == arch[0][0].euler_number     # arches in the rim add no handles
    z = z_base_of(arch) + 0.1
    for a, b in report["drain_at"]:
        wall = wall_points(arch, a, b, z)
        assert len(wall) >= 5 and not inside(cast, wall).any()   # each one goes right through


def test_no_holes_when_switched_off(arch):
    cast, report = arch[0]
    assert report["drain_holes"] == 0 and report["drain_at"] == []


def test_solid_cast_never_gets_holes():
    plain, _ = core.make_cast(horseshoe(), 8, 0, 4)
    cast, report = core.make_cast(horseshoe(), 8, 0, 4, drain_holes=2, drain_mm=SIZE)
    assert report["drain_holes"] == 0
    assert len(cast.faces) == len(plain.faces)


def test_two_holes_sit_at_the_back_ends(arch):
    cast, report = arch[2]
    ends = []
    for a, b in report["drain_at"]:
        ends.append(np.degrees(np.arctan2(b[1], b[0])))
    assert sorted(np.sign(ends)) == [-1, 1]                                 # one on each side
    assert all(abs(e) > 110 for e in ends)                                  # at the back


def test_holes_are_half_circle_arches_open_at_the_bottom(arch):
    """Nothing under the hole: resin drains from the very first printed layer."""
    cast, report = arch[2]
    z_base = z_base_of(arch)
    for a, b in report["drain_at"]:
        assert a[2] == pytest.approx(z_base, abs=0.1) == b[2]              # centred on the base
        bottom = wall_points(arch, a, b, z_base + 0.02)
        assert len(bottom) >= 5 and not inside(cast, bottom).any()          # open right at the bottom
        under_top = wall_points(arch, a, b, z_base + SIZE / 2 - 0.3)
        assert len(under_top) >= 3 and not inside(cast, under_top).any()    # open up to the arch top
        above = wall_points(arch, a, b, z_base + SIZE / 2 + 0.4)
        assert inside(cast, above[1:-1]).mean() > 0.8                       # wall over the arch


def test_hole_has_the_chosen_width(arch):
    cast, report = arch[1]
    a, b = (np.asarray(p, float) for p in report["drain_at"][0])
    axis = (b - a) / np.linalg.norm(b - a)
    side = np.cross(axis, [0, 0, 1.0])
    wall = wall_points(arch, a, b, z_base_of(arch) + 0.1)
    mid = wall[len(wall) // 2]
    assert not inside(cast, [mid + side * (SIZE / 2 - 0.2), mid - side * (SIZE / 2 - 0.2)]).any()
    assert inside(cast, [mid + side * (SIZE / 2 + 0.25), mid - side * (SIZE / 2 + 0.25)]).any()


def test_holes_leave_the_teeth_alone(arch):
    plain, holed = arch[0][0], arch[4][0]
    z_top = z_base_of(arch) + SIZE
    up = plain.vertices[plain.vertices[:, 2] > z_top]
    d, _ = cKDTree(holed.vertices).query(up)
    moved = up[d > 1e-6]                      # points the cutter dropped as redundant, if any
    assert len(moved) < 0.05 * len(up)
    if len(moved):
        _, dist, _ = trimesh.proximity.closest_point(holed, moved[:3000])
        assert dist.max() < 1e-4              # still exactly on the surface


def test_split_hollow_gets_a_hole_in_every_pocket():
    # front too narrow for any hollow (4.5 mm, two 2 mm walls): two separate pockets
    scan = real_shaped_arch(front=4.5)
    cast, report = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL, inner_smooth_mm=0,
                                  drain_holes=1, drain_mm=SIZE)
    assert report["watertight"]
    assert report["drain_holes"] == 2
    assert report["unvented_pockets"] == 0


def test_holed_cast_is_still_watertight_after_saving_as_stl(arch, tmp_path):
    cast, _ = arch[4]
    path = tmp_path / "cast.stl"
    cast.export(path)
    back = trimesh.load(path)
    back.merge_vertices()
    assert back.is_watertight and back.is_winding_consistent
    assert back.euler_number == cast.euler_number


@pytest.mark.parametrize("turn", [0, 30, 115])
def test_holed_cast_has_no_near_twin_points(turn):
    """Points closer than 1 micron merge when an STL is read, tearing the shell open."""
    scan = horseshoe(width=11, n=1500, rows=140)
    scan.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn), [0, 0, 1]))
    cast, report = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL, drain_holes=4, drain_mm=SIZE)
    assert report["watertight"] and report["drain_holes"] >= 2
    assert not cKDTree(cast.vertices).query_pairs(1e-3)


def test_default_hole_size_is_4_mm():
    import inspect
    assert inspect.signature(core.make_cast).parameters["drain_mm"].default == 4.0


def blocked_along(material, a, b, half, beyond=2.5, step=0.1):
    """How much of the hole's width is wall, at steps from outside (b) to past its inner end (a)."""
    from shapely.geometry import LineString
    a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
    d = (a - b) / np.linalg.norm(a - b)                    # pointing into the hollow
    side = np.array([-d[1], d[0]])
    out = []
    for t in np.arange(0, np.linalg.norm(a - b) + beyond, step):
        c = b + d * t
        line = LineString([c - side * half, c + side * half])
        out.append(material.intersection(line).length / line.length)
    return np.array(out)


@pytest.mark.parametrize("n", [2, 4])
def test_holes_are_open_across_their_full_width(arch, n):
    """No strip of wall left at the inner end of a hole, where the wall isn't square to it:
    going in, the hole must never be partly blocked and then open again."""
    cast, report = arch[n]
    z_base = z_base_of(arch)
    for z in (z_base + 0.3, z_base + SIZE / 4):
        material = core._slice_shape(cast, z)
        for a, b in report["drain_at"]:
            half = np.sqrt((SIZE / 2) ** 2 - (z - a[2]) ** 2) - 0.15       # the arch's half width here
            c = blocked_along(material, a, b, half)
            first = np.flatnonzero(c > 0.03)
            if len(first):
                assert c[first[0]:].min() > 0.02, \
                    f"strip of wall left inside the hole ({c[first[0]]:.0%} blocked, then open)"


def test_holes_never_gouge_the_inside_of_the_wall(arch):
    """Each hole only takes away about a half-circle tunnel through the wall, never a groove
    along the inside; the wall it goes through is about the chosen 2 mm thick."""
    plain = arch[0][0]
    for n in (2, 4):
        cast, report = arch[n]
        for a, b in report["drain_at"]:
            assert np.linalg.norm(np.subtract(b, a)) < SIZE + 3 * WALL + 2.0
        tunnel = 0.5 * np.pi * (SIZE / 2) ** 2 * 3 * WALL               # generous: a 6 mm wall
        assert plain.volume - cast.volume < n * tunnel


@pytest.fixture(scope="module")
def slanted():
    """Back ends cut off at a slant, as real scans often are."""
    scan = real_shaped_arch().slice_plane([-12, 0, 0], [1, 0.5, 0])   # two different slants
    scan.merge_vertices()                         # as opening a scan file does
    scan.update_faces(scan.nondegenerate_faces())
    scan.remove_unreferenced_vertices()
    plain, _ = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL)
    return plain, core.make_cast(scan, 8, 0, 4, hollow_mm=WALL, drain_holes=2)


def test_slanted_back_ends_still_get_clean_holes(slanted):
    plain, (cast, report) = slanted
    assert report["watertight"] and report["drain_holes"] == 2
    z_base = plain.vertices[:, 2].min()
    material = core._slice_shape(cast, z_base + 0.3)
    for a, b in report["drain_at"]:
        assert np.linalg.norm(np.subtract(b, a)) < SIZE + 3 * WALL + 2.0     # no groove along the wall
        c = blocked_along(material, a, b, np.sqrt((SIZE / 2) ** 2 - 0.35 ** 2) - 0.15)
        first = np.flatnonzero(c > 0.03)
        assert not len(first) or c[first[0]:].min() > 0.02                  # no strip left
    assert plain.volume - cast.volume < 2 * 0.5 * np.pi * (SIZE / 2) ** 2 * 3 * WALL


def test_scan_with_a_tiny_gap_still_gets_drain_holes():
    """Real scans can miss a triangle or two (often in the palate). The cast is repaired
    automatically, and that must not cost it its drain holes."""
    scan = real_shaped_arch()
    middle = np.argsort(np.abs(scan.triangles_center[:, 2] - scan.triangles_center[:, 2].max()))[0]
    scan.update_faces(np.arange(len(scan.faces)) != middle)       # one triangle missing up top
    cast, report = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL, drain_holes=2)
    assert report["watertight"] and report["hollow"]
    assert report["drain_holes"] == 2


def test_small_scan_gaps_are_closed_when_the_scan_is_opened(tmp_path):
    scan = real_shaped_arch()
    edge_before = len(core.boundary_loops(scan))
    top = np.argsort(-scan.triangles_center[:, 2])[:3]          # three gaps near the top
    scan.update_faces(~np.isin(np.arange(len(scan.faces)), top))
    path = tmp_path / "gappy_upper.stl"
    scan.export(path)
    loaded = core.load_raw(str(path))
    assert len(loaded.outline().entities) == edge_before       # only the scan edge is left open
    cast, report = core.make_cast(loaded, 8, 0, 4, hollow_mm=WALL, drain_holes=2)
    assert report["watertight"] and not report["repaired"] and report["drain_holes"] == 2


def test_gap_filling_keeps_scan_colours():
    scan = real_shaped_arch()
    scan.visual.vertex_colors = np.tile([200, 180, 170, 255], (len(scan.vertices), 1))
    top = np.argsort(-scan.triangles_center[:, 2])[:2]
    scan.update_faces(~np.isin(np.arange(len(scan.faces)), top))
    assert core.fill_small_gaps(scan) == 2
    assert len(scan.visual.vertex_colors) == len(scan.vertices)
    assert len(scan.visual.face_colors) == len(scan.faces)
