"""The drain-hole planner: holes stay apart, each one is checked open, and a hole that
would touch the scan is not cut. Synthetic geometry only (an uneven arch, seen at several turns)."""
from itertools import combinations
import numpy as np
import pytest
import trimesh
from shapely import LineString, Point, union_all
import scan2cast_core as c
import scan2cast_text as tx


def asymmetric(skew=5.5):
    t = np.linspace(-1, 1, 121)
    x = 15.25*(1.55*t - .55*t**3)
    y = 27.06*(1-t**2) + skew*t + 3.93*np.exp(-((t+.25)/.18)**2)
    r = 5.49 + .73*t**2 + 5.56*np.exp(-((t+.61)/.19)**2)
    rim = union_all([Point(a, b).buffer(d,quad_segs=6) for a,b,d in zip(x,y,r)])
    rim = rim.buffer(1).buffer(-1).simplify(.13)
    outer = trimesh.creation.extrude_polygon(rim,12,engine="earcut")
    inner = trimesh.creation.extrude_polygon(rim.buffer(-2),11,engine="earcut").apply_translation([0,0,-1])
    return tx._to_mesh(tx._to_solid(outer)-tx._to_solid(inner))


@pytest.mark.parametrize("turn", [0, 46, 115, 197])
def test_four_distinct_crossings(turn):
    m = asymmetric().apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn),[0,0,1]))
    cut, r = c.add_drain_holes(m, 4, 4)
    assert r['drain_verified'] and r['drain_holes'] == 4
    assert r['drain_clearance_mm'] >= 8
    assert c.verify_vents(cut,r) and not c.verify_vents(m,r)
    for z in c._test_heights(4):
        diff = c._drain_section(m,z).difference(c._drain_section(cut,z))
        pieces = [g for g in getattr(diff, 'geoms', [diff]) if g.area>.05]
        assert len(pieces)==4
        assert min(g.distance(h) for g,h in combinations(pieces,2)) >= 8-1e-4


def test_spacing_can_reduce_count():
    _, r = c.add_drain_holes(asymmetric(), 4, 4, gap_mm=100)
    assert r['drain_requested']==4 and r['drain_holes']==1


def test_prevent_cut_near_low_scan_triangles():
    m=asymmetric()
    fake_scan=trimesh.creation.box(extents=[160,160,.2]).apply_translation([0,0,2])
    out,r=c.add_drain_holes(m,4,4,scan=fake_scan)
    assert out is m and not r['drain_verified'] and r['unvented_pockets']==1


@pytest.mark.parametrize('size', [1.5, 2.5, 3.5])
def test_different_widths(size):
    cut, r=c.add_drain_holes(asymmetric(),4,size)
    assert r['drain_verified'] and r['drain_holes']==4
    assert c.verify_vents(cut,r)
