import os
import time

import numpy as np
import pytest
import trimesh

import scan2cast_core as core
from conftest import horseshoe


# ---------------------------------------------------------------- face orientation

def scrambled(mesh, seed=0, share=0.3):
    m = mesh.copy()
    rng = np.random.default_rng(seed)
    flip = rng.random(len(m.faces)) < share
    f = m.faces.copy()
    f[flip] = f[flip][:, ::-1]
    m.faces = f
    return m


def test_orient_faces_fixes_scrambled_cast():
    cast = core.build_cast(horseshoe(), 8, 0, 4)
    bad = scrambled(cast)
    assert not bad.is_winding_consistent
    core.orient_faces(bad)
    assert bad.is_winding_consistent and bad.volume > 0
    # same triangles, only their direction may change
    assert np.array_equal(np.sort(np.sort(bad.faces, 1), 0), np.sort(np.sort(cast.faces, 1), 0))


def test_orient_faces_turns_inside_out_solid_outward():
    box = trimesh.creation.box()
    box.invert()
    assert box.volume < 0
    core.orient_faces(box)
    assert box.volume > 0


def test_orient_faces_handles_several_bodies():
    a = scrambled(trimesh.creation.icosphere(), 1)
    b = trimesh.creation.box().apply_translation([5, 0, 0])
    b.invert()
    both = trimesh.util.concatenate([a, b])
    core.orient_faces(both)
    for part in both.split(only_watertight=False):
        assert part.is_winding_consistent and part.volume > 0


def test_cast_build_is_fast_on_scan_sized_mesh():
    scan = horseshoe(width=11, n=1000, rows=100)          # ~200k triangles, like a real scan
    t = time.perf_counter()
    solid, report = core.make_cast(scan, 8, 0, 4)
    took = time.perf_counter() - t
    assert report["watertight"] and report["winding_ok"]
    assert took < 10, f"cast took {took:.1f} s"


# ---------------------------------------------------------------- threads

def test_cpu_threads_matches_processor():
    assert core.cpu_threads() == (os.cpu_count() or 1)


def test_use_all_threads_sets_numeric_libraries(monkeypatch):
    for var in core.THREAD_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    n = core.use_all_threads()
    assert n == core.cpu_threads()
    for var in core.THREAD_ENV_VARS:
        assert os.environ[var] == str(n)


def test_use_all_threads_respects_user_override(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    core.use_all_threads()
    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_build_all_runs_arches_in_parallel_with_same_result():
    import scan2cast as app
    jobs = {"upper": horseshoe(), "lower": horseshoe(width=8)}
    seq = app.build_all(jobs, (8, 0, 4), lambda *a: None, workers=1)
    par = app.build_all(jobs, (8, 0, 4), lambda *a: None, workers=2)
    for role in jobs:
        assert np.array_equal(seq[role][0].faces, par[role][0].faces)
        assert np.allclose(seq[role][0].vertices, par[role][0].vertices)


def test_3d_view_and_qt_use_all_threads():
    import scan2cast as app
    from vtkmodules.vtkCommonCore import vtkSMPTools
    n = app.use_all_threads_in_libraries()
    assert n == core.cpu_threads()
    assert vtkSMPTools.GetBackend() == "STDThread"
    assert vtkSMPTools.GetEstimatedNumberOfThreads() == n
    assert app.QtCore.QThreadPool.globalInstance().maxThreadCount() == n
