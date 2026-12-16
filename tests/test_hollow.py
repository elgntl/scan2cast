import numpy as np
import pytest
import pyvista as pv
from scipy.spatial import cKDTree

import scan2cast_core as core
from conftest import horseshoe

WALL = 2.0


@pytest.fixture(scope="module")
def casts():
    scan = horseshoe()                      # arch ring: radius 25 mm, 10 mm wide, 6 mm tall
    solid, solid_report = core.make_cast(scan, 8, 0, 4)
    hollow, report = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL)
    return scan, solid, solid_report, hollow, report


def inside(mesh, points):
    surface = pv.wrap(mesh)
    got = pv.PolyData(np.asarray(points, float)).select_interior_points(surface, check_surface=False)
    return got["selected_points"].astype(bool) if "selected_points" in got.point_data \
        else got["SelectedPoints"].astype(bool)


def test_hollow_cast_is_watertight(casts):
    _, _, _, hollow, report = casts
    assert report["watertight"] and report["winding_ok"]
    assert hollow.is_watertight and hollow.volume > 0


def test_hollow_cast_is_open_underneath(casts):
    _, solid, _, hollow, _ = casts
    z_base = solid.vertices[:, 2].min()
    assert hollow.vertices[:, 2].min() == pytest.approx(z_base)
    middle = [[25.0, 0.0, z_base + 0.3], [0.0, 25.0, z_base + 4.0]]       # middle of the arch section
    assert inside(solid, middle).all()
    assert not inside(hollow, middle).any()                               # the hollow reaches the bottom
    near_wall = [[25.0 + 5.0 - WALL / 2, 0.0, z_base + 3.0]]               # inside the outer wall
    assert inside(hollow, near_wall).all()


def test_wall_has_the_chosen_thickness(casts):
    _, solid, _, hollow, _ = casts
    z_base = solid.vertices[:, 2].min()
    # the outside walls only: the solid's base plate is exactly what the hollow cast leaves open
    tri = solid.vertices[solid.faces]
    walls = solid.submesh([~np.all(np.abs(tri[:, :, 2] - z_base) < 1e-9, axis=1)], append=True)
    outer_pts = walls.sample(200_000)
    known = cKDTree(solid.vertices)
    d_known, _ = known.query(hollow.vertices)
    inner = hollow.vertices[(d_known > 1e-6) & (hollow.vertices[:, 2] > z_base + 0.5)]
    assert len(inner) > 100
    d, _ = cKDTree(outer_pts).query(inner)
    assert np.median(d) == pytest.approx(WALL, abs=0.25)
    assert d.min() > WALL - 0.5


def test_outside_surface_is_unchanged(casts):
    scan, _, _, hollow, _ = casts
    d, _ = cKDTree(hollow.vertices).query(scan.vertices)
    assert d.max() < 1e-6                     # every scan point is still on the cast


def test_hollow_cast_uses_much_less_material(casts):
    _, solid, _, hollow, report = casts
    assert hollow.volume < 0.8 * solid.volume
    assert report["hollow"] is True


def test_solid_cast_report_is_unchanged_when_not_hollow(casts):
    _, _, solid_report, _, _ = casts
    assert solid_report["hollow"] is False
    assert "saved_pct" not in solid_report and "solid_volume" not in solid_report


def test_wall_too_thick_for_the_cast_gives_a_clear_error():
    with pytest.raises(ValueError, match="[Ww]all thickness"):
        core.make_cast(horseshoe(), 8, 0, 4, hollow_mm=6.0)


def _after_stl_save(mesh):
    import io
    import trimesh
    return trimesh.load(io.BytesIO(mesh.export(file_type="stl")), file_type="stl")


@pytest.mark.parametrize("scan", [horseshoe(), horseshoe(width=10, n=1500, rows=140)],
                         ids=["small", "scan-sized"])
def test_hollow_cast_is_still_watertight_after_saving_as_stl(scan):
    hollow, report = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL)
    again = _after_stl_save(hollow)
    assert again.is_watertight and again.is_winding_consistent


@pytest.mark.parametrize("turn", [0, 30, 115])
def test_hollow_cast_has_no_near_twin_points(turn):
    """Points closer than 1 micron merge when an STL is read (it stores low-precision numbers),
    which would tear the shell open in the slicer."""
    import trimesh
    scan = horseshoe(width=11, n=1500, rows=140)
    scan.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn), [0, 0, 1]))
    hollow, report = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL)
    assert report["watertight"]
    assert not cKDTree(hollow.vertices).query_pairs(1e-3)
    assert _after_stl_save(hollow).is_watertight


def test_repaired_hollow_cast_is_still_marked_hollow(monkeypatch):
    real = core.hollow_out

    def leaky(*args, **kwargs):
        shell = real(*args, **kwargs)
        shell.update_faces(np.arange(1, len(shell.faces)))     # tear one small hole
        return shell
    monkeypatch.setattr(core, "hollow_out", leaky)
    cast, report = core.make_cast(horseshoe(), 8, 0, 4, hollow_mm=WALL)
    assert report["repaired"] and report["watertight"]
    assert report["hollow"] is True


# ---------------------------------------------------------------- a smooth inside

def toothy(width=11.0):
    """A scan-sized arch with a row of tooth-like bumps on top."""
    m = horseshoe(width=width, n=1500, rows=140)
    v = m.vertices.copy()
    r = np.linalg.norm(v[:, :2], axis=1)
    f = np.clip((r - 25) / width, -0.5, 0.5)
    ang = np.arctan2(v[:, 1], v[:, 0])
    v[:, 2] += 2.5 * ((0.5 + 0.5 * np.cos(ang * 14)) ** 4) * (1 - (2 * f) ** 2)
    m.vertices = v
    return m


def _inside_points(solid, hollow):
    z_base = solid.vertices[:, 2].min()
    d, _ = cKDTree(solid.vertices).query(hollow.vertices)
    return (d > 1e-6) & (hollow.vertices[:, 2] > z_base + 0.3)


def sharpest_creases(solid, hollow):
    """On the steep inside walls (where grid steps would show as bands), the bend between
    neighbouring triangles that only 1% exceed (degrees)."""
    new = _inside_points(solid, hollow)
    inner_face = new[hollow.faces].all(1) & (np.abs(hollow.face_normals[:, 2]) < 0.3)
    adj = hollow.face_adjacency
    both = inner_face[adj[:, 0]] & inner_face[adj[:, 1]]
    return float(np.percentile(np.degrees(hollow.face_adjacency_angles[both]), 99))


def roof_up_and_down(solid, hollow):
    """How far the hollow's roof rises and falls along the middle of the arch (mm)."""
    v = hollow.vertices[_inside_points(solid, hollow)]
    v = v[np.abs(np.linalg.norm(v[:, :2], axis=1) - 25) < 0.6]
    ang = np.arctan2(v[:, 1], v[:, 0])
    v, ang = v[np.abs(ang) < 2.0], ang[np.abs(ang) < 2.0]
    bins = np.digitize(ang, np.linspace(-2.0, 2.0, 161))
    tops = np.array([v[bins == b, 2].max() for b in np.unique(bins)])
    return float(tops.max() - tops.min())


def thinnest_wall(solid, hollow):
    z_base = solid.vertices[:, 2].min()
    tri = solid.vertices[solid.faces]
    walls = solid.submesh([~np.all(np.abs(tri[:, :, 2] - z_base) < 1e-9, axis=1)], append=True)
    inner = hollow.vertices[_inside_points(solid, hollow) & (hollow.vertices[:, 2] > z_base + 0.5)]
    d, _ = cKDTree(walls.sample(300_000)).query(inner)
    return float(d.min())


@pytest.fixture(scope="module")
def toothy_casts():
    scan = toothy()
    solid, _ = core.make_cast(scan, 8, 0, 4)
    out = {"solid": solid}
    for r in (0, 3):
        out[r], out[f"report{r}"] = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL, inner_smooth_mm=r)
    return out


def test_inside_has_no_grid_steps(toothy_casts):
    s = toothy_casts["solid"]
    assert sharpest_creases(s, toothy_casts[0]) < 7.5       # ~10.5 deg without the smoothing
    assert sharpest_creases(s, toothy_casts[3]) < 6.0       # default: rounded and smoothed


def test_inside_smoothing_stops_the_roof_copying_the_teeth(toothy_casts):
    s = toothy_casts["solid"]
    following = roof_up_and_down(s, toothy_casts[0])
    smoothed = roof_up_and_down(s, toothy_casts[3])
    assert following > 1.2                      # with no smoothing the roof follows the teeth
    assert smoothed < 0.6 and smoothed < following / 2


@pytest.mark.parametrize("r", [0, 3])
def test_wall_is_never_thinner_than_chosen(toothy_casts, r):
    assert toothy_casts[f"report{r}"]["watertight"]
    assert thinnest_wall(toothy_casts["solid"], toothy_casts[r]) > WALL - 0.15


def test_inside_smoothing_defaults_to_3_mm():
    import inspect
    assert inspect.signature(core.make_cast).parameters["inner_smooth_mm"].default == 3.0


# ---------------------------------------------------------------- adaptive inside smoothing

def real_shaped_arch(front=7.0, back=12.0, radius=25.0, sweep=1.5 * np.pi, n=1500, rows=120, height=6.0):
    """Like a real arch: wide at the back, narrow at the front (angle 0), with tooth bumps."""
    import trimesh
    t = np.linspace(-sweep / 2, sweep / 2, n)
    width = front + (back - front) * (np.abs(t) / (sweep / 2)) ** 1.2
    teeth = 2.5 * (0.5 + 0.5 * np.cos(t * 14)) ** 4
    verts = []
    for f in np.linspace(-0.5, 0.5, rows):
        r = radius + f * width
        z = (height + teeth) * (1 - (2 * f) ** 2)
        verts.append(np.column_stack([r * np.cos(t), r * np.sin(t), z]))
    verts = np.vstack(verts)
    k, i = np.meshgrid(np.arange(rows - 1), np.arange(n - 1), indexing="ij")
    a, b = (k * n + i).ravel(), ((k + 1) * n + i).ravel()
    faces = np.vstack([np.column_stack([a, b, b + 1]), np.column_stack([a, b + 1, a + 1])])
    return trimesh.Trimesh(verts, faces)


@pytest.fixture(scope="module")
def narrow_front():
    scan = real_shaped_arch()
    solid, _ = core.make_cast(scan, 8, 0, 4)
    out = {"solid": solid}
    for r in (0, 3):
        out[r], out[f"report{r}"] = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL, inner_smooth_mm=r)
    return out


def _along_the_arch(solid, height, angles):
    z = solid.vertices[:, 2].min() + height
    return np.column_stack([25 * np.cos(angles), 25 * np.sin(angles), np.full(len(angles), z)])


def test_hollow_stays_open_at_the_narrow_front(narrow_front):
    front = _along_the_arch(narrow_front["solid"], 3.0, np.radians([0.0, 5.0, -5.0]))
    assert inside(narrow_front["solid"], front).all()
    assert not inside(narrow_front[3], front).any()        # hollow there, not solid


def test_hollow_runs_all_the_way_round(narrow_front):
    pts = _along_the_arch(narrow_front["solid"], 3.0, np.radians(np.arange(-125, 126, 5)))
    assert not inside(narrow_front[3], pts).any()


def test_roof_does_not_ripple_with_the_teeth_anywhere(narrow_front):
    """Ripple = how far the roof strays from its own smoothed line (over one tooth's length).
    A gentle rise from the narrow front to the wider back is fine; tooth bumps are not."""
    s = narrow_front["solid"]

    def ripple(hollow):
        v = hollow.vertices[_inside_points(s, hollow)]
        v = v[np.abs(np.linalg.norm(v[:, :2], axis=1) - 25) < 0.6]
        ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        edges = np.arange(-120, 121, 2)
        roof = np.array([v[(ang >= a) & (ang < a + 2), 2].max() for a in edges[:-1]])
        trend = np.convolve(roof, np.ones(13) / 13, mode="valid")
        return float(np.std(roof[6:-6] - trend))
    # Most of this arch is too narrow for the 3 mm ball, so smaller balls (which round less)
    # are used there by design; full-strength rounding is checked on the even arch above.
    assert ripple(narrow_front[3]) < 0.6 * ripple(narrow_front[0])


@pytest.mark.parametrize("r", [0, 3])
def test_narrow_front_cast_is_sound(narrow_front, r):
    assert narrow_front[f"report{r}"]["watertight"]
    assert _after_stl_save(narrow_front[r]).is_watertight
    assert thinnest_wall(narrow_front["solid"], narrow_front[r]) > WALL - 0.15


# ---------------------------------------------------------------- the bottom ring

def _flat_bottom_area(mesh, z_base):
    tri = mesh.vertices[mesh.faces]
    flat = np.all(np.abs(tri[:, :, 2] - z_base) < 1e-5, axis=1)
    return float(mesh.area_faces[flat].sum())


def _clean(scan):
    scan.merge_vertices()                         # as opening a scan file does
    scan.update_faces(scan.nondegenerate_faces())
    scan.remove_unreferenced_vertices()
    return scan


@pytest.mark.parametrize("cut_at", [-12.0, -14.0, -16.0])
def test_bottom_ring_never_folds_over_itself(cut_at):
    """Ends cut off with sharp corners: the flat ring closing the bottom must lie flat, one
    layer thick: no bigger than the solid cast's footprint, and no triangle over another."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    scan = _clean(real_shaped_arch().slice_plane([cut_at, 0, 0], [1, 0, 0]))
    solid, _ = core.make_cast(scan, 8, 0, 4)
    hollow, report = core.make_cast(scan, 8, 0, 4, hollow_mm=WALL)
    z_base = solid.vertices[:, 2].min()
    assert report["watertight"]
    ring = _flat_bottom_area(hollow, z_base)
    assert ring < _flat_bottom_area(solid, z_base)
    tri = hollow.vertices[hollow.faces]
    flat = tri[np.all(np.abs(tri[:, :, 2] - z_base) < 1e-5, axis=1)]
    covered = unary_union([Polygon(t[:, :2]) for t in flat]).area
    assert ring == pytest.approx(covered, rel=1e-3)          # summed area = covered area


def test_rounding_stops_once_nothing_more_can_reach_the_bottom():
    hollow = np.ones((6, 4, 4), bool)
    kept = hollow.copy()
    nothing = np.zeros_like(hollow)
    assert not core._can_still_reach_bottom(hollow, kept, nothing, 2, 1.0, 0.5)   # all kept
    kept[:] = False
    kept[2:] = True                       # the bottom two layers are still waiting...
    assert not core._can_still_reach_bottom(hollow, kept, nothing, 2, 1.0, 0.5)   # ...but too close
    assert core._can_still_reach_bottom(hollow, kept, nothing, 2, 0.4, 0.5)       # far enough


@pytest.mark.parametrize("fill", [0.0, 0.3, 0.98, 1.0])
def test_fast_distance_matches_scipy(fill):
    from scipy.ndimage import distance_transform_edt
    mask = np.random.default_rng(1).random((20, 30, 25)) < fill
    assert np.allclose(core._distance(mask, 0.15), distance_transform_edt(mask, sampling=0.15), atol=1e-5)


def test_cached_rebuilds_match_full_builds_and_skip_finished_steps(monkeypatch):
    scan = real_shaped_arch()
    calls = {"solid": 0, "wall": 0}
    real_build, real_measure = core.build_cast, core._measure_depth

    def counted_build(*a, **k):
        calls["solid"] += 1
        return real_build(*a, **k)

    def counted_measure(*a, **k):
        calls["wall"] += 1
        return real_measure(*a, **k)

    monkeypatch.setattr(core, "build_cast", counted_build)
    monkeypatch.setattr(core, "_measure_depth", counted_measure)
    cache = {}
    settings = [dict(hollow_mm=2.0, inner_smooth_mm=3.0, drain_holes=2),
                dict(hollow_mm=2.0, inner_smooth_mm=3.0, drain_holes=4),    # holes only
                dict(hollow_mm=2.0, inner_smooth_mm=1.5, drain_holes=4),    # inside smoothing
                dict(hollow_mm=2.5, inner_smooth_mm=1.5, drain_holes=4),    # wall
                dict(hollow_mm=0)]                                          # solid again
    for kw in settings:
        cached, rep_c = core.make_cast(scan, 8, 0, 4, cache=cache, **kw)
        full, rep_f = core.make_cast(scan, 8, 0, 4, **kw)
        assert np.array_equal(cached.vertices, full.vertices)
        assert np.array_equal(cached.faces, full.faces)
        assert {k: v for k, v in rep_c.items() if k != "drain_at"} == \
               {k: v for k, v in rep_f.items() if k != "drain_at"}
    # with the cache: the solid once (hollow or not), the wall once per wall thickness.
    # The uncached builds add one solid per setting and one wall per hollow setting.
    assert calls["solid"] == 1 + len(settings)
    assert calls["wall"] == 2 + 4


def test_cache_is_not_reused_for_a_different_scan():
    cache = {}
    a = real_shaped_arch()
    core.make_cast(a, 8, 0, 4, cache=cache, hollow_mm=2.0)
    b = a.copy()
    b.vertices = b.vertices * 1.05
    cached, _ = core.make_cast(b, 8, 0, 4, cache=cache, hollow_mm=2.0)
    full, _ = core.make_cast(b, 8, 0, 4, hollow_mm=2.0)
    assert np.array_equal(cached.vertices, full.vertices)
