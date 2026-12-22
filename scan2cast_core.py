"""Scan2Cast geometry: turn open intraoral scans into closed, printable casts.

This module has no GUI code, so it can be tested and reused on its own.
"""
import os
import re

MESH_EXTS = (".stl", ".ply", ".obj", ".off")

# Environment variables that set how many threads the numeric libraries (BLAS, OpenMP) use.
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "NUMEXPR_MAX_THREADS", "VECLIB_MAXIMUM_THREADS")


def cpu_threads():
    """Number of hardware threads of this processor (e.g. 12 on a 6-core/12-thread CPU)."""
    return os.cpu_count() or 1


def use_all_threads():
    """Let the numeric libraries use every hardware thread. Call before heavy work starts
    (ideally before numpy is imported). A value the user already set is kept.
    Returns the thread count."""
    n = cpu_threads()
    for var in THREAD_ENV_VARS:
        os.environ.setdefault(var, str(n))
    return n


# Must run before numpy is imported: the thread settings are read once, at import.
THREADS = use_all_threads()

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import mapbox_earcut as earcut  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402


class Cancelled(Exception):
    """Raised from a progress callback to stop cast generation."""


# ---------------------------------------------------------------- loading

def face_pieces(F):
    """Label which separate piece each triangle belongs to (triangles sharing an edge are
    in the same piece). Returns (number of pieces, label per triangle)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    F = np.asarray(F)
    nf = len(F)
    E = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = E.min(1).astype(np.int64) * (int(F.max()) + 1) + E.max(1)
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]           # neighbouring entries = one shared edge
    a, b = order[:-1][same] // 3, order[1:][same] // 3
    G = coo_matrix((np.ones(len(a)), (a, b)), shape=(nf, nf))
    return connected_components(G, directed=False)


def largest_part(m):
    """Keep only the biggest piece of a scan, dropping stray bits the scanner left.
    A scan that is already one piece (the usual case) is returned as it is, uncopied."""
    if len(m.faces) == 0:
        raise ValueError("The mesh is empty.")
    n, label = face_pieces(m.faces)
    if n > 1:
        keep = label == np.argmax(np.bincount(label))
        m.update_faces(keep)
    if np.count_nonzero(np.bincount(m.faces.ravel(), minlength=len(m.vertices))) < len(m.vertices):
        m.remove_unreferenced_vertices()
    return m


def boundary_loops(m):
    loops = [l[:-1] for l in m.outline().discrete if len(l) > 4]
    loops.sort(key=len, reverse=True)
    if not loops:
        raise ValueError("No open boundary found - the scan is already closed or empty.")
    return loops


GAP_MAX_EDGES = 40   # open loops up to this many edges, besides the scan's edge, are gaps


def fill_small_gaps(m, max_edges=GAP_MAX_EDGES):
    """Close small gaps inside a scan (a missing triangle or a few), keeping the scan's
    outer edge open: each small open loop gets a fan of triangles around its middle,
    facing the same way as the scan. In place; returns how many gaps were closed.

    Done once when a scan is opened, so every Generate starts from a sound scan instead of
    repairing the whole cast each time."""
    F = np.asarray(m.faces)
    E = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n = len(m.vertices)
    key = np.minimum(E[:, 0], E[:, 1]).astype(np.int64) * n + np.maximum(E[:, 0], E[:, 1])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    open_e = E[cnt[inv] == 1]
    if len(open_e) == 0:
        return 0
    nxt = {}
    for a, b in open_e.tolist():
        if a in nxt:                              # a point on two open loops: leave it alone
            nxt[a] = -1
        else:
            nxt[a] = b
    loops, seen = [], set()
    for start in list(nxt):
        if start in seen or nxt[start] < 0:
            continue
        loop, v = [], start
        while v not in seen and v in nxt and nxt[v] >= 0 and len(loop) <= max_edges + 1:
            seen.add(v); loop.append(v); v = nxt[v]
        if v == start and 3 <= len(loop) <= max_edges:
            loops.append(loop)
    edge_len = max((len(e.points) - 1 for e in m.outline().entities), default=0)
    loops = [l for l in loops if len(l) < edge_len]       # never the scan's outer edge
    if not loops:
        return 0
    V = np.asarray(m.vertices)
    new_v, new_f = [], []
    for loop in loops:
        c = n + len(new_v)
        new_v.append(V[loop].mean(0))
        # the scan runs a -> b along its open edge; the fill runs b -> a, so it faces the same way
        new_f += [[b, a, c] for a, b in zip(loop, loop[1:] + loop[:1])]
    colours = m.visual.vertex_colors if m.visual.kind == "vertex" else None
    m.visual = trimesh.visual.ColorVisuals()      # set aside while the points change
    m.vertices = np.vstack([V, new_v])
    m.faces = np.vstack([F, new_f])
    if colours is not None and len(colours) == n:   # each new point: its gap's average colour
        extra = [colours[l].mean(0) for l in loops]
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.vstack([colours, extra]).astype(np.uint8))
    return len(loops)


def load_raw(path):
    m = trimesh.load(path, force="mesh")
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"No triangles found in {os.path.basename(path)}.")
    m = largest_part(m)
    fill_small_gaps(m)
    return m


# ---------------------------------------------------------------- opposing jaw

_ROLE_WORDS = {"upper": "upper", "maxillary": "upper", "maxilla": "upper", "u": "upper",
               "lower": "lower", "mandibular": "lower", "mandible": "lower", "l": "lower"}
_ROLE_RE = re.compile(
    r"(?<![a-z])(maxillary|mandibular|maxilla|mandible|upper|lower|u|l)(?=jaw|arch|[^a-z]|$)",
    re.IGNORECASE)


def _role_and_key(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    found = list(_ROLE_RE.finditer(stem))
    if not found:
        return None, None
    hit = found[-1]                               # the jaw word is usually last
    key = (stem[:hit.start()] + "#" + stem[hit.end():]).lower()
    return _ROLE_WORDS[hit.group(1).lower()], key


def detect_role(path):
    """'upper', 'lower' or None, from words like upper/maxillary/UpperJaw/_u in the file name."""
    return _role_and_key(path)[0]


def find_opposing(path):
    """Mesh files in the same folder whose name is this one's with the jaw word swapped."""
    role, key = _role_and_key(path)
    if role is None:
        return []
    folder = os.path.dirname(os.path.abspath(path))
    me = os.path.normcase(os.path.abspath(path))
    out = []
    for name in sorted(os.listdir(folder)):
        full = os.path.join(folder, name)
        if (os.path.splitext(name)[1].lower() not in MESH_EXTS
                or os.path.normcase(full) == me or not os.path.isfile(full)):
            continue
        r, k = _role_and_key(name)
        if r is not None and r != role and k == key:
            out.append(full)
    return out


# ---------------------------------------------------------------- alignment

def rot180x():
    return trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])


def flip(m):
    m = m.copy()
    m.apply_transform(rot180x())
    return m


def compute_frame(raw):
    """ONE shared transform for all loaded arches, so their bite relationship is kept."""
    allv = np.vstack([m.vertices for m in raw.values()])
    c = allv.mean(axis=0)
    _, vec = np.linalg.eigh(np.cov((allv - c).T))      # ascending variance
    R = np.vstack([vec[:, 2], vec[:, 1], vec[:, 0]])   # thinnest axis -> Z (occlusal)
    if np.linalg.det(R) < 0:
        R[2] *= -1
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ c
    return T


def back_is_above(m):
    try:
        outer = boundary_loops(m)[0]
    except ValueError:
        return False
    return outer[:, 2].mean() > m.vertices[:, 2].mean()


def needs_flip(scans):
    """Convention: upper arch above the lower one (upper teeth point down)."""
    up, lo = scans.get("upper"), scans.get("lower")
    if up is not None and lo is not None:
        d = up.vertices[:, 2].mean() - lo.vertices[:, 2].mean()
        if abs(d) > 1.0:
            return d < 0
    if up is not None:
        return not back_is_above(up)
    return back_is_above(lo)


def align(raw, extra_flip=False):
    """Move all arches into one shared frame: Z = biting direction, upper above lower."""
    T = compute_frame(raw)

    def apply(t):
        out = {}
        for r, m in raw.items():
            c = m.copy()
            c.apply_transform(t)
            out[r] = c
        return out

    if needs_flip(apply(T)):
        T = rot180x() @ T
    if extra_flip:
        T = rot180x() @ T
    return apply(T)


# ---------------------------------------------------------------- cast building

def triangulate(pts2d):
    idx = earcut.triangulate_float64(
        np.ascontiguousarray(pts2d, dtype=np.float64),
        np.array([len(pts2d)], dtype=np.uint32))
    return idx.reshape(-1, 3)


def _resample(curve, m):
    """Resample a closed 3D loop to m points evenly spaced by arc length."""
    c = np.vstack([curve, curve[:1]])
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.linspace(0, d[-1], m, endpoint=False)
    pts = np.column_stack([np.interp(t, d, c[:, k]) for k in range(3)])
    return pts, d / d[-1]


def _zipper(n, m, t_a, offset_b):
    """Triangle strip joining a fine loop A (n pts, indices 0..n-1) to a coarse loop B
    (m pts, indices offset_b..). t_a = arc-length fraction of each A point (len n+1)."""
    t_b = np.arange(m + 1) / m
    faces, i, j = [], 0, 0
    while i < n or j < m:
        if i < n and (j >= m or t_a[i + 1] <= t_b[j + 1]):
            faces.append([i, (i + 1) % n, offset_b + j % m])
            i += 1
        else:
            faces.append([i % n, offset_b + (j + 1) % m, offset_b + j])
            j += 1
    return np.array(faces)


def build_skirt(outer, z_base, smooth_mm):
    """Wall from the ragged scan edge down to a flat base.
    Only the first thin band touches the ragged edge; everything below is a clean,
    evenly sampled, smooth outline so the surface has no streaks."""
    n = len(outer)
    closed = np.vstack([outer, outer[:1]])
    mean_seg = np.linalg.norm(np.diff(closed, axis=0), axis=1).mean()
    perimeter = mean_seg * n
    smooth_mm = max(smooth_mm, 2.0)               # below ~2 mm the wall would copy scan noise
    m = int(np.clip(perimeter / 0.6, 64, 4000))
    K, V = 4, 2                                   # transition rings, vertical rings
    # The smoothing band may use at most half the height between the scan edge and the base,
    # otherwise its last ring reaches (or passes) the base and the wall folds onto itself.
    room = outer[:, 2].min() - z_base
    drop = min(max(1.0, 0.4 * smooth_mm), 0.5 * room)

    def smooth(mm):
        return gaussian_filter1d(outer, max(mm / mean_seg, 1e-3), axis=0, mode="wrap")

    rings = []
    t_a = None
    for k in range(1, K + 1):
        w = k / K
        curve = smooth(smooth_mm * w)
        pts, frac = _resample(curve, m)
        if k == 1:
            t_a = frac                             # arc fraction of each A point along this curve
        pts = pts.copy()
        pts[:, 2] -= drop * w
        rings.append(pts)
    last = rings[-1]
    for q in range(1, V + 1):
        r = last.copy()
        r[:, 2] = last[:, 2] * (1 - q / V) + z_base * (q / V)
        rings.append(r)

    verts = np.vstack([outer] + rings)
    faces = [_zipper(n, m, t_a, n)]
    for k in range(len(rings) - 1):
        a0 = n + k * m
        b0 = n + (k + 1) * m
        i = np.arange(m)
        j = (i + 1) % m
        faces.append(np.column_stack([a0 + i, a0 + j, b0 + j]))
        faces.append(np.column_stack([a0 + i, b0 + j, b0 + i]))
    cap = triangulate(rings[-1][:, :2]) + n + (len(rings) - 1) * m
    faces.append(cap)
    return verts, np.vstack(faces)


def build_cast(mesh, base_mm, trim_mm, smooth_mm=3.0, progress=None, with_report=False):
    """Close an open scan (teeth up) into a solid cast with a flat base.

    progress(fraction, message) is called as work advances; it may raise Cancelled.
    """
    def report(f, msg):
        if progress is not None:
            progress(f, msg)

    report(0.05, "Preparing scan")
    m = mesh.copy()

    # Optional flat trim to remove excess material below the gingival margin
    if trim_mm > 0:
        z0, z1 = m.vertices[:, 2].min(), m.vertices[:, 2].max()
        err = ValueError(f"Trim height {trim_mm:g} mm removes the whole scan "
                         f"(it is only {z1 - z0:.1f} mm tall). Use a smaller trim height.")
        if trim_mm >= z1 - z0:
            raise err
        m = m.slice_plane([0, 0, z0 + trim_mm], [0, 0, 1], cap=False)
        if m is None or len(m.faces) == 0:
            raise err
        m.merge_vertices()
        m = largest_part(m)
        report(0.15, "Trimmed")

    report(0.25, "Finding the scan edge")
    loops = boundary_loops(m)
    outer = loops[0]
    z_base = m.vertices[:, 2].min() - base_mm

    report(0.35, "Building the base wall")
    verts, faces = build_skirt(outer, z_base, smooth_mm)
    parts = [trimesh.Trimesh(verts, faces, process=False)]

    report(0.6, "Filling small holes")
    for loop in loops[1:]:
        k = len(loop)
        c = loop.mean(axis=0)
        v = np.vstack([loop, c])
        f = [[i, (i + 1) % k, k] for i in range(k)]
        parts.append(trimesh.Trimesh(v, f, process=False))

    report(0.75, "Joining and orienting surfaces")
    solid = trimesh.util.concatenate([m] + parts)
    solid.merge_vertices()
    checked = orient_faces(solid)
    report(1.0, "Done")
    return (solid, checked) if with_report else solid


# ---------------------------------------------------------------- face orientation

def orient_faces(mesh):
    """Make every triangle face the same way, pointing outwards. In place.

    Does the job of trimesh.repair.fix_winding + fix_normals with array operations
    (about 60 s -> under a second on a 400k-triangle scan). Returns the same printability
    report as check_cast(mesh), worked out from what this pass already found, so a fresh
    cast doesn't have to be checked a second time.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    F = np.asarray(mesh.faces).copy()
    nf = len(F)
    if nf == 0:
        return {"watertight": False, "open_edges": 0, "winding_ok": False, "volume": 0.0}

    # every edge of every triangle, in triangle order: edge i belongs to triangle i // 3
    E = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    lo, hi = E.min(1).astype(np.int64), E.max(1).astype(np.int64)
    key = lo * (int(F.max()) + 1) + hi
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    counts = np.diff(np.r_[starts, len(ks)])
    pair = starts[counts == 2]                      # edges shared by exactly two triangles
    e0, e1 = order[pair], order[pair + 1]
    a, b = e0 // 3, e1 // 3                         # the two triangles
    # neighbours agree when they run along their shared edge in opposite directions
    disagree = E[e0, 0] == E[e1, 0]

    G = coo_matrix((np.ones(len(a)), (a, b)), shape=(nf, nf)).tocsr()
    n_bodies, body = connected_components(G, directed=False)
    pk = np.minimum(a, b).astype(np.int64) * nf + np.maximum(a, b)
    by_pk = np.argsort(pk)
    pk_sorted = pk[by_pk]

    flip = [False] * nf
    roots = np.unique(body, return_index=True)[1] if disagree.any() else []   # already agree
    for root in roots:
        bfs, pred = breadth_first_order(G, int(root), directed=False, return_predecessors=True)
        child = bfs[1:]
        parent = pred[child]
        k = np.minimum(child, parent).astype(np.int64) * nf + np.maximum(child, parent)
        dis = disagree[by_pk[np.searchsorted(pk_sorted, k)]]
        # a face flips if its BFS parent flipped XOR the two disagree; parents come first
        for c, p, d in zip(child.tolist(), parent.tolist(), dis.tolist()):
            flip[c] = flip[p] ^ d
    flip = np.array(flip, dtype=bool)
    F[flip] = F[flip][:, ::-1]

    # point each body outwards: its signed volume must be positive
    V = np.asarray(mesh.vertices)
    tet = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) / 6.0
    body_vol = np.bincount(body, weights=tet, minlength=n_bodies)
    turn = (body_vol < 0)[body]
    F[turn] = F[turn][:, ::-1]
    mesh.faces = F

    watertight = bool(np.all(counts == 2))
    # flipping a triangle reverses its edges; both neighbours share a body, so turns cancel
    winding_ok = not np.any(disagree ^ flip[a] ^ flip[b])
    return {
        "watertight": watertight,
        "open_edges": int(np.count_nonzero(counts == 1)),
        "winding_ok": bool(winding_ok),
        "volume": float(np.abs(body_vol).sum()) if watertight else 0.0,
    }


# ---------------------------------------------------------------- hollow casts

def _loops(m):
    """Every closed boundary loop of a mesh, as point arrays (no repeated end point)."""
    out = m.outline()
    return [l[:-1] for l in out.discrete if len(l) > 3] if out is not None else []


def weld(mesh, tol=1e-3):
    """Merge points closer than tol mm (default 1 micron) into one, and drop the triangles
    that collapse. STL files store low-precision numbers, so such near-twin points would be
    merged anyway when the file is read, tearing the surface in the slicer. In place."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    V = np.asarray(mesh.vertices)
    pairs = cKDTree(V).query_pairs(tol, output_type="ndarray")
    if len(pairs) == 0:
        return mesh
    G = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(V), len(V)))
    _, group = connected_components(G, directed=False)
    first = np.full(group.max() + 1, -1)
    first[group[::-1]] = np.arange(len(V))[::-1]       # lowest point index in each group
    F = first[group][np.asarray(mesh.faces)]
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F = F[ok]
    # two triangles collapsed onto the same three points form a zero-thickness fin: drop both
    key = np.sort(F, axis=1).astype(np.int64)
    n = int(key.max()) + 1 if len(key) else 1
    if n < 2_000_000:                                  # one number per triangle: much faster
        key = (key[:, 0] * n + key[:, 1]) * n + key[:, 2]
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    else:
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    F = F[cnt[inv.ravel()] == 1]
    mesh.faces = F
    mesh.remove_unreferenced_vertices()
    return mesh


def _signed_area(loop):
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _stitch(outer, inner):
    """Triangles joining two roughly parallel closed loops (a flat band between them).
    Walks along both loops together, always taking the shorter link, so tiny or uneven
    segments don't matter. Vertices: outer first, then inner."""
    if (_signed_area(outer) > 0) != (_signed_area(inner) > 0):
        inner = inner[::-1]
    start = int(np.argmin(np.linalg.norm(inner[:, :2] - outer[0, :2], axis=1)))
    inner = np.roll(inner, -start, axis=0)
    n, m = len(outer), len(inner)
    faces, i, j = [], 0, 0
    while i < n or j < m:
        a, b = outer[i % n, :2], inner[j % m, :2]
        go_outer = j >= m or (i < n and np.sum((outer[(i + 1) % n, :2] - b) ** 2)
                                <= np.sum((inner[(j + 1) % m, :2] - a) ** 2))
        if go_outer:
            faces.append([i % n, (i + 1) % n, n + j % m])
            i += 1
        else:
            faces.append([i % n, n + (j + 1) % m, n + j % m])
            j += 1
    return np.vstack([outer, inner]), np.array(faces)


def _ring_faces(rim, holes):
    """Triangles for the flat ring between the outer base loop and the hollow's opening(s),
    using the loops' own points (vertices: rim first, then each hole). Returns (pts, faces).

    The ring must lie flat, one layer thick: its triangles' area has to match the ring's
    true area. Tried in order until one passes: manifold's robust triangulator, then the
    walk along both loops (one hole), then earcut."""
    from shapely.geometry import Polygon
    pts = np.vstack([rim] + list(holes))
    try:
        true_area = Polygon(rim[:, :2], [h[:, :2] for h in holes]).buffer(0).area
    except Exception:
        true_area = None

    def lies_flat(faces):
        faces = np.asarray(faces).reshape(-1, 3)
        if not len(faces) or true_area is None:
            return len(faces) > 0
        t = pts[faces][:, :, :2]
        u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
        return abs(area - true_area) <= 1e-3 * true_area + 1e-6

    # rim counter-clockwise, holes clockwise; remember where each point sits in `pts`
    ccw, order, at = [], [], 0
    for loop, want_ccw in zip([rim] + list(holes), [True] + [False] * len(holes)):
        idx = np.arange(at, at + len(loop))
        at += len(loop)
        if (_signed_area(loop) > 0) != want_ccw:
            loop, idx = loop[::-1], idx[::-1]
        ccw.append(loop)
        order.append(idx)
    try:
        import manifold3d as mf
        tri = np.asarray(mf.triangulate([np.ascontiguousarray(l[:, :2], dtype=np.float64) for l in ccw]))
        faces = np.concatenate(order)[tri]            # back to the points as stacked above
        if lies_flat(faces):
            return pts, faces
    except Exception:
        pass
    if len(holes) == 1:
        p2, faces = _stitch(rim, holes[0])
        if lies_flat(faces):
            return p2, faces
    ends = np.cumsum([len(rim)] + [len(h) for h in holes]).astype(np.uint32)
    faces = earcut.triangulate_float64(np.ascontiguousarray(pts[:, :2], dtype=np.float64), ends)
    return pts, np.asarray(faces).reshape(-1, 3)


ROUND_GAP_MM = 1.0   # mm a new area must be away from the hollow to be judged on its own
ROUND_STEPS_MM = (2.5, 2.0, 1.5, 1.0, 0.5)   # smaller balls tried for narrower parts


def _distance(mask, h):
    """Distance (mm) from each True cube of a 3D grid of cubes h mm wide to the nearest False
    one: scipy's distance_transform_edt, worked out on all CPU threads by the edt library
    when it is installed (same answers, several times faster)."""
    mask = np.asarray(mask, dtype=bool)
    try:
        import edt
    except ImportError:
        edt = None
    if edt is None or mask.all():                 # no False cube: edt says inf, scipy doesn't
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(mask, sampling=h)
    return edt.edt(np.ascontiguousarray(mask), anisotropy=(h, h, h), parallel=os.cpu_count() or 1)


def _can_still_reach_bottom(hollow, kept, rejected, k_base, gap, h):
    """Whether a smaller ball could still add anything: only areas reaching the open bottom
    are added, judged by their parts more than `gap` from the hollow kept so far. If no such
    unjudged cube is left in the bottom layers, none will be later (they only get fewer).
    The arrays are the bottom layers of the grid, with a little extra above."""
    waiting = (hollow & ~kept & ~rejected)[:k_base]
    if not waiting.any():
        return False
    if not kept.any():
        return True
    far = _distance(~kept, h)[:k_base] > gap
    return bool((waiting & far).any())


def _round_inside(room, r_max, h, k_base, report=lambda f, msg: None):
    """Round the hollow (room > 0) like balls rolled around inside it, up to r_max mm.

    Each part of the hollow gets the biggest ball that fits there: first r_max, then smaller
    balls for narrower parts (such as the front of an arch). A smaller ball would also creep
    back into the dents the teeth leave, so a newly reached area is only added if it goes down
    to the open bottom (grid layers below k_base), like the front of an arch does; dents and
    strips hanging from the roof stay filled. They are judged by their parts at least 1 mm
    from the hollow found so far (so a thin strip can't link them up), then grown back by 1 mm.

    This runs on a grid twice as coarse (the balls are at least 0.5 mm; 8x fewer cubes, much
    faster). The result is scaled back up, and still capped by the fine room field.
    Returns a new room field; the hollow only shrinks, so walls never get thinner.
    """
    from scipy.ndimage import gaussian_filter, label, zoom
    if r_max <= 0:
        return room
    fine_room, fine_shape = room, room.shape
    room = room[::2, ::2, ::2]
    h, k_base = 2 * h, max(1, k_base // 2)
    hollow = room > 0
    radii = [r_max] + [r for r in ROUND_STEPS_MM if r < r_max]
    gap = ROUND_GAP_MM
    kept = np.zeros_like(hollow)
    rejected = np.zeros_like(hollow)               # turned down for a bigger ball: stays out
    slab = k_base + int(np.ceil(gap / h)) + 2      # the bottom layers, plus room to measure gap
    for k, r in enumerate(radii):
        if k and not _can_still_reach_bottom(hollow[:slab], kept[:slab], rejected[:slab],
                                             k_base, gap, h):
            break                                  # nothing a smaller ball finds could be added
        centre = room > r                          # where a ball of radius r fits
        if not centre.any():
            continue
        report(0.4 + 0.15 * k / len(radii), f"Rounding the inside ({r:g} mm)")
        reached = (_distance(~centre, h) - 0.5 * h < r) & hollow
        new = reached & ~kept & ~rejected
        if kept.any() and new.any():
            seed = new & (_distance(~kept, h) > gap)
            parts, n = label(seed)
            to_bottom = np.zeros(n + 1, dtype=bool)
            to_bottom[np.unique(parts[:k_base])] = True
            to_bottom[0] = False
            seed = to_bottom[parts]
            accepted = new & (_distance(~seed, h) <= gap + h) if seed.any() \
                else np.zeros_like(new)
            rejected |= new & ~accepted
            new = accepted
        kept |= new
    if not kept.any():                             # too narrow even for the smallest ball
        return fine_room
    edge = np.where(kept, _distance(kept, h) - 0.5 * h,
                    0.5 * h - _distance(~kept, h))
    edge = gaussian_filter(edge.astype(np.float32), 1.0)
    edge = zoom(edge, [f / c for f, c in zip(fine_shape, edge.shape)], order=1, grid_mode=False)
    edge = gaussian_filter(edge[:fine_shape[0], :fine_shape[1], :fine_shape[2]], 1.0)  # no kinks
    return np.minimum(fine_room, edge)             # never more hollow than the wall allows


def hollow_out(solid, wall_mm, inner_smooth_mm=3.0, progress=None, cache=None):
    """Turn a solid cast into a shell with walls wall_mm thick, open underneath.

    The outside stays exactly as it was. The inside surface is built from a 3D grid: the
    cast is filled into small cubes, each cube's depth below the outside is measured, and
    the inside surface is drawn where that depth equals the wall thickness, so the wall
    can't fold through itself. Raises ValueError if the wall leaves no room for a hollow.

    inner_smooth_mm rounds the inside like a ball of that radius rolled around in the hollow:
    bumps and grooves smaller than the ball (the teeth) are filled in, so the inside doesn't
    copy them. The wall only gets thicker where that happens, never thinner. 0 = no rounding.

    cache: optional dict kept between calls for the same solid (see make_cast). The measured
    wall depth is kept in it, so a new inside smoothing only redoes the steps after it.
    """
    def report(f, msg):
        if progress is not None:
            progress(f, msg)

    V, F = np.asarray(solid.vertices), np.asarray(solid.faces)
    z_base = float(V[:, 2].min())
    too_thick = ValueError(f"Wall thickness {wall_mm:g} mm is too thick for this cast: no room "
                           "is left for a hollow inside. Use a thinner wall or a thicker base.")

    kept = cache.get("depth") if cache is not None else None
    if kept is not None and kept[0] == wall_mm:
        h, lo, dims, k_base, depth = kept[1]
    else:
        h, lo, dims, k_base, depth = _measure_depth(solid, wall_mm, report)
        if cache is not None:
            cache["depth"] = (wall_mm, (h, lo, dims, k_base, depth))
    margin = 0.05                                   # keeps the final smoothing from thinning the wall
    room = depth - (wall_mm + margin)               # > 0: may be hollow

    # 2b. round the inside with the biggest ball that fits each part of the hollow
    room = _round_inside(room, float(inner_smooth_mm or 0), h, k_base, report)
    return _finish_hollow(solid, room, h, lo, dims, z_base, too_thick, report)


def _measure_depth(solid, wall_mm, report):
    """Steps 1-2 of hollow_out: (h, lo, dims, k_base, depth) - the grid and each cube's
    depth below the outside surface."""
    import pyvista as pv
    from scipy.ndimage import gaussian_filter
    from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil
    V = np.asarray(solid.vertices)
    z_base = float(V[:, 2].min())
    # 1. fill the cast into a grid of cubes; extend it below the base, so the hollow is
    #    measured from the side walls only and comes out open underneath
    report(0.05, "Filling the cast into a 3D grid")
    h = float(np.clip(wall_mm / 8.0, 0.15, 0.3))
    lo = V.min(0) - 2 * h
    hi = V.max(0) + 2 * h
    # half a cube off the base plane, so no grid layer lies exactly on the cut made below
    lo[2] = z_base - (np.ceil(wall_mm / h) + 4.5) * h
    dims = (np.ceil((hi - lo) / h).astype(int) + 1)
    stencil = vtkPolyDataToImageStencil()
    stencil.SetInputData(pv.wrap(solid))
    stencil.SetOutputOrigin(*lo)
    stencil.SetOutputSpacing(h, h, h)
    stencil.SetOutputWholeExtent(0, dims[0] - 1, 0, dims[1] - 1, 0, dims[2] - 1)
    to_image = vtkImageStencilToImage()
    to_image.SetInputConnection(stencil.GetOutputPort())
    to_image.SetInsideValue(1)
    to_image.SetOutsideValue(0)
    to_image.SetOutputScalarTypeToUnsignedChar()
    to_image.Update()
    grid = pv.wrap(to_image.GetOutput())
    inside = np.asarray(grid.point_data.active_scalars).reshape(dims[::-1]).astype(bool)
    zs = lo[2] + h * np.arange(dims[2])
    k_base = int(np.searchsorted(zs, z_base + 0.5 * h))
    inside[:k_base] = inside[k_base]

    # 2. depth of every cube below the outside surface, measured from both sides of the
    #    surface so it lies between grid points instead of snapping to them (no steps)
    report(0.3, "Measuring the wall")
    depth = np.where(inside,
                     _distance(inside, h) - 0.5 * h,
                     0.5 * h - _distance(~inside, h)).astype(np.float32)
    depth = gaussian_filter(depth, 1.0)
    return h, lo, dims, k_base, depth


def _finish_hollow(solid, room, h, lo, dims, z_base, too_thick, report):
    """Steps 3-5 of hollow_out: the inside surface, the open bottom and the joined shell."""
    import pyvista as pv
    V, F = np.asarray(solid.vertices), np.asarray(solid.faces)
    # 3. the inside surface: the edge of the hollow, then smoothed without shrinking
    report(0.6, "Drawing the inside surface")
    grid = pv.ImageData(dimensions=dims, spacing=(h, h, h), origin=lo)
    grid.point_data["room"] = room.ravel()
    surf = grid.contour([0.0], scalars="room", method="flying_edges").triangulate().clean()
    if surf.n_cells == 0:
        raise too_thick
    surf = surf.smooth_taubin(n_iter=60, pass_band=0.02, boundary_smoothing=False,
                              non_manifold_smoothing=True, normalize_coordinates=True)
    inner = trimesh.Trimesh(np.asarray(surf.points, dtype=np.float64),
                            np.asarray(surf.faces).reshape(-1, 4)[:, 1:], process=True)
    # keep only the hollow(s) that open at the bottom; closed bubbles stay solid
    n, label = face_pieces(inner.faces)
    low = np.full(n, np.inf)
    np.minimum.at(low, label, inner.vertices[inner.faces[:, 0], 2])
    reach = low < z_base
    if not reach.any():
        raise too_thick
    inner.update_faces(reach[label])
    inner.remove_unreferenced_vertices()

    # 4. cut both surfaces at the base: the bottom becomes a flat ring the width of the wall
    report(0.8, "Opening the bottom")
    inner = inner.slice_plane([0, 0, z_base], [0, 0, 1], cap=False)
    if inner is None or len(inner.faces) == 0:
        raise too_thick
    iv = inner.vertices.copy()
    iv[np.abs(iv[:, 2] - z_base) < 1e-6, 2] = z_base
    inner.vertices = iv
    inner.merge_vertices()          # the cut leaves a copy of each new point per triangle
    weld(inner)                     # and some points only a fraction of a micron apart
    iv = inner.vertices.copy()      # welding may keep a twin just above the base: put it back
    iv[np.abs(iv[:, 2] - z_base) < 2e-3, 2] = z_base
    inner.vertices = iv
    holes = [l for l in _loops(inner) if np.allclose(l[:, 2], z_base)]

    outer = solid.copy()
    on_base = np.all(np.abs(V[F][:, :, 2] - z_base) < 1e-9, axis=1)
    outer.update_faces(~on_base)
    outer.remove_unreferenced_vertices()
    rims = sorted(_loops(outer), key=len, reverse=True)
    if not rims or not holes:
        raise too_thick
    pts, tri = _ring_faces(rims[0], holes)
    pts = pts.copy()
    pts[:, 2] = z_base
    ring = trimesh.Trimesh(pts, np.asarray(tri).reshape(-1, 3), process=False)

    # 5. one closed shell, every triangle facing out
    report(0.95, "Joining the shell")
    shell = trimesh.util.concatenate([outer, inner, ring])
    shell.merge_vertices()
    return weld(shell)


# ---------------------------------------------------------------- drain holes

DRAIN_MAX = 4
DRAIN_CHECK_MM = 0.3      # height above the bottom where holes are planned and checked


def _ring_points(ring, step=0.2):
    """Points every `step` mm along a shapely ring."""
    n = max(8, int(ring.length / step))
    return np.array([ring.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n)])


def _ray_hits(origin, d, ring, reach=60.0):
    """Distances along the ray origin + t*d (t > 0) where it crosses the ring, nearest first."""
    from shapely.geometry import LineString
    hit = LineString([origin, origin + d * reach]).intersection(ring)
    pts = [g.coords[0] for g in getattr(hit, "geoms", [hit]) if not g.is_empty and g.geom_type == "Point"]
    return sorted(float(np.dot(np.asarray(q) - origin, d)) for q in pts)


def _slice_shape(mesh, z):
    """The cast's material where the plane at height z cuts it, as a shapely shape (or None)."""
    from shapely.geometry import Polygon
    section = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    if section is None:
        return None
    shape = None
    for loop in section.discrete:
        if len(loop) < 4:
            continue
        ring = Polygon(loop[:, :2]).buffer(0)
        shape = ring if shape is None else shape.symmetric_difference(ring)
    return None if shape is None or shape.is_empty else shape


DRAIN_GAP_MM = 8.0  # design spacing for the flat-base prototype, not a material limit
SCAN_BUFFER_MM = 0.50


def _drain_section(mesh, z):
    """Slice just the triangles that cross the test plane."""
    heights = np.asarray(mesh.vertices)[:, 2][mesh.faces]
    use = (heights.min(1) <= z + 1e-6) & (heights.max(1) >= z - 1e-6)
    if not use.any():
        return None
    return _slice_shape(mesh.submesh([use], append=True, repair=False), z)


def _test_heights(d):
    return sorted(set([0.05, DRAIN_CHECK_MM, 0.25 * d, 0.4 * d]))


def _drain_sections(mesh, z_base, size):
    return [(h, _drain_section(mesh, z_base + h)) for h in _test_heights(size)]


def _pockets(section):
    from shapely.geometry import Polygon
    if section is None:
        return []
    return [Polygon(r) for g in getattr(section, "geoms", [section])
            if g.geom_type == 'Polygon' for r in g.interiors if Polygon(r).area > 1e-5]


def _open_path(slices, start, end, size):
    """Sample a 90%-width corridor, including both ends. No fluid-flow claim."""
    from shapely.geometry import LineString
    axis = LineString([start[:2], end[:2]])
    for h, material in slices:
        if material is None:
            return False
        radius = 0.90 * np.sqrt(max(0.0, (size / 2)**2 - (h + 0.05)**2))
        if radius <= 0 or material.intersection(axis.buffer(radius, cap_style="flat")).area > 0.005:
            return False
    return True


def verify_vents(mesh, info):
    """Verify the actual output in print coordinates, after every geometry change."""
    n = info.get("drain_holes", 0)
    if not n or n != len(info.get("drain_at", [])) or info.get("unvented_pockets", 0):
        return False
    size = info["drain_mm"]
    sections = _drain_sections(mesh, float(mesh.bounds[0, 2]), size)
    if any(s is None or any(p.area > 0.05 for p in _pockets(s)) for _, s in sections[:2]):
        return False
    return all(_open_path(sections, a, b, size) for a, b in info["drain_at"])


def _drill_plan(cast, count, size_mm, z_base, gap_mm=DRAIN_GAP_MM, scan=None):
    """Flat-plate notches. Select outer wall sites by sector, then find short crossings.
    A gap is the minimum between swept tools, not the distance between exit points.
    """
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points
    shape = _drain_section(cast, z_base + DRAIN_CHECK_MM)
    pockets = _pockets(shape)
    if not pockets:
        return [], 0
    parts = [g for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon"]
    samples = np.vstack([_ring_points(g.exterior, .45)[:-1] for g in parts])
    hull = np.asarray(shape.convex_hull.exterior.coords)[:-1]
    vec = np.roll(hull, -1, axis=0) - hull
    idx = int(np.argmax(np.linalg.norm(vec, axis=1)))
    a, b = hull[idx], hull[(idx+1) % len(hull)]
    mid = (a+b) / 2
    side = (b-a) / np.linalg.norm(b-a)
    front = np.array([-side[1], side[0]])
    if (samples-mid).mean(0) @ front < 0:
        front = -front
    arch = shape.distance(Point(mid)) > 1.0
    if not arch:
        mid = samples.mean(0)
        side, front = np.linalg.svd(samples-mid, full_matrices=False)[2]
    x, y = (samples-mid) @ side, (samples-mid) @ front
    span = max(float(y.max()), 1e-6)
    radius = size_mm/2
    # A bounding-box test is deliberately conservative. Reject a cut if a low
    # scan triangle may be within 0.5 mm of its envelope, even at a thin base.
    blockers = None
    if scan is not None:
        v, f = np.asarray(scan.vertices), np.asarray(scan.faces)
        low = v[:, 2] <= z_base + radius - .05 + SCAN_BUFFER_MM
        if low.any():
            tris = v[f[low[f].any(1)], :2]
            blockers = (tris.min(1), tris.max(1))

    plan, axes, used = [], [], set()
    def candidate(i, k, direction):
        q = samples[i]
        pk = pockets[k]
        p = np.array(nearest_points(Point(q), pk.exterior)[1].coords[0])
        thickness = float(np.linalg.norm(q-p))
        if not 0.1 < thickness < 12:
            return None
        d = (q-p)/thickness
        if direction is not None and d @ direction < .45:
            return None
        across = np.array([-d[1],d[0]])*(radius+.16)
        # Inner and outer ends must clear the entire mouth of this notch.
        # Refuse a different wall, a grazing path or a path that crosses twice.
        start = end = None
        for t in np.arange(.5, size_mm+1.1, .3):
            u = p-d*t
            if pk.contains(LineString([u-across,u+across])):
                start = u
                break
        if start is None:
            return None
        for t in np.arange(.5, size_mm+1.1, .3):
            u = q+d*t
            if not shape.intersects(LineString([u-across,u+across])):
                end = u
                break
        if end is None:
            return None
        axis = LineString([start,end])
        if any(axis.distance(other) < size_mm+gap_mm for other in axes):
            return None
        if blockers is not None:
            pad = radius + SCAN_BUFFER_MM
            inside = ((blockers[1] >= np.minimum(start,end)-pad) &
                      (blockers[0] <= np.maximum(start,end)+pad)).all(1)
            if inside.any():
                return None
        for t in (0., .96, -.96):
            wall = shape.intersection(LineString([start+t*across,end+t*across]))
            if wall.geom_type != "LineString" or wall.is_empty or wall.length > 1.65*thickness+.7:
                return None
        return (k, start, end, thickness), axis

    def place(region, priority, direction=None, only=None):
        index = np.flatnonzero(region)
        for i in index[np.argsort(priority[index], kind='stable')]:
            if any(ax.distance(Point(samples[i])) < size_mm+gap_mm for ax in axes):
                continue
            if only is None:
                k = min(range(len(pockets)), key=lambda j: pockets[j].distance(Point(samples[i])))
            else:
                k = only
            choice = candidate(i, k, direction)
            if choice is not None:
                hole, axis = choice
                plan.append(hole)
                axes.append(axis)
                used.add(k)
                return True
        return False

    # Rear pair. For a closed outline use two opposite ends of its major axis.
    for sign in (-1.,1.):
        if len(plan) >= min(2, count):
            break
        if arch:
            target = a if sign < 0 else b
            region = (sign*x>0) & (y < .31*span)
            place(region, np.linalg.norm(samples-target,axis=1), -front)
        else:
            place(sign*x>0, -sign*x+.25*np.abs(y), sign*side)

    # Cover separate cavities before adding optional openings. Never crowd a site
    # or silently reduce the specified width to reach a requested count.
    for k, pk in enumerate(pockets):
        if k in used or len(plan)>=DRAIN_MAX:
            continue
        centre = np.asarray(pk.representative_point().coords[0])
        place(np.ones(len(x),bool),np.linalg.norm(samples-centre,axis=1),only=k)
    for sign in (-1.,1.):
        if len(plan)>=count:
            break
        if arch:
            # Mid-flank strip, measured perpendicular to the opening of the U.
            # Choose outward-facing cheek wall, never a ray back toward a heel.
            region=(sign*x>0)&(y>=.32*span)&(y<=.72*span)
            place(region, np.abs(y-.52*span)-.35*sign*x,sign*side)
        else:
            place(sign*y>0, -sign*y+.25*np.abs(x), sign*front)
    return plan, len(pockets)


def add_drain_holes(cast, count, size_mm, z_base=None, gap_mm=DRAIN_GAP_MM, scan=None):
    """Cut up to `count` drain holes through the base wall of a hollow cast, so it doesn't
    seal against the build plate. Each hole is a half-circle arch size_mm wide, open right down
    to the bottom edge, so resin drains from the very first printed layer. Returns (cast, info):
    'drain_holes' (how many were cut), 'drain_at' (each hole's start inside the hollow and end
    outside, on the base plane) and 'unvented_pockets' (parts of the hollow with no hole)."""
    from shapely.geometry import LineString
    count = int(max(0, min(count, DRAIN_MAX)))
    info = {"drain_holes": 0, "drain_at": [], "unvented_pockets": 0}
    if not np.isfinite(gap_mm) or gap_mm < 0 or not 1.5 <= size_mm <= 4:
        raise ValueError("Check drain size and spacing.")
    info.update(drain_requested=count, drain_mm=float(size_mm), drain_gap_mm=float(gap_mm),
                drain_verified=False, drain_pockets=None)
    if count == 0:
        return cast, info
    if z_base is None:
        z_base = float(cast.vertices[:, 2].min())
    plan, n_pockets = _drill_plan(cast, count, size_mm, z_base, gap_mm, scan)
    info["drain_pockets"] = n_pockets
    info["unvented_pockets"] = n_pockets
    if not plan:
        return cast, info
    import manifold3d as mf

    def solid_of(mesh):                       # full double precision, unlike trimesh's float32
        return mf.Manifold(mf.Mesh64(vert_properties=np.asarray(mesh.vertices, np.float64),
                                     tri_verts=np.asarray(mesh.faces, np.uint64)))

    def as_mesh(body):
        out = body.to_mesh64()
        return trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts),
                               process=False)
    body = solid_of(cast)
    if body.status() != mf.Error.NoError:
        return cast, info
    # a round cutter whose centre sits just under the base plane: only its top half is in the
    # cast, which leaves a half-circle arch with nothing under it
    zc = z_base - 0.05
    drills = [solid_of(trimesh.creation.cylinder(radius=size_mm / 2, sections=48,
                                                 segment=[[*h[1], zc], [*h[2], zc]])) for h in plan]
    tunnel = 0.5 * np.pi * (size_mm / 2) ** 2

    def open_holes(mesh, which):
        """Which of these holes are open across their whole width, hollow to outside."""
        sections = _drain_sections(mesh, z_base, size_mm)
        return [i for i in which if _open_path(sections, plan[i][1], plan[i][2], size_mm)]

    def cut_with(which):
        """Cut these holes; (cut, mesh) if every one is clean, else None. Clean means: open
        across its whole width, no new handle, and no more taken away than a half-circle
        tunnel through that wall (anything more would be a groove along the inside)."""
        cut = body - mf.Manifold.batch_boolean([drills[i] for i in which], mf.OpType.Add)
        if cut.status() != mf.Error.NoError or cut.is_empty() or cut.genus() != body.genus():
            return None
        allowed = sum(tunnel * (1.5 * plan[i][3] + size_mm) for i in which)
        if body.volume() - cut.volume() > allowed:
            return None
        holed = as_mesh(cut)
        return (cut, holed) if open_holes(holed, which) == list(which) else None

    keep = list(range(len(plan)))
    done = cut_with(keep)
    if done is None:                          # find the hole(s) that didn't come out clean
        keep = [i for i in keep if cut_with([i]) is not None]
        done = cut_with(keep) if keep else None
        if done is None:
            return cast, info
    cut, holed = done
    shape = (len(holed.vertices), len(holed.faces))
    euler = shape[0] - shape[1] / 2                        # closed surface: E = 3F/2
    weld(holed)                                            # the cut leaves a few near-twin points
    if (len(holed.vertices), len(holed.faces)) != shape and not (
            holed.is_watertight and len(holed.vertices) - len(holed.faces) / 2 == euler):
        return cast, info                                  # never hand back a damaged cast
    if not _sound(check_cast(holed)):
        return cast, info
    axes = [LineString([plan[i][1], plan[i][2]]) for i in keep]
    bounds = [one.distance(two)-size_mm for j, one in enumerate(axes) for two in axes[j+1:]]
    info["drain_clearance_mm"] = min(bounds, default=None)
    info["volume"] = float(holed.volume)
    info["drain_at"] = [([*map(float, plan[i][1]), zc], [*map(float, plan[i][2]), zc]) for i in keep]
    info["drain_holes"] = len(keep)
    info["unvented_pockets"] = n_pockets - len({plan[i][0] for i in keep})
    info["drain_verified"] = verify_vents(holed, info)
    return holed, info


# ---------------------------------------------------------------- printability

def check_cast(mesh):
    """Printability report: watertight, consistent winding, positive volume."""
    open_edges = len(trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1))
    watertight = bool(mesh.is_watertight)
    return {
        "watertight": watertight,
        "open_edges": open_edges,
        "winding_ok": bool(mesh.is_winding_consistent),
        "volume": float(mesh.volume) if watertight else 0.0,
    }


def repair_cast(mesh):
    """Try to close small gaps left in a cast. Returns a repaired copy."""
    m = mesh.copy()
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(m)
    orient_faces(m)
    return m


def _sound(report):
    return bool(report["watertight"] and report["winding_ok"] and np.isfinite(report["volume"]) and report["volume"] > 0)


def _try_repair(mesh, report):
    """One automatic repair attempt if the mesh isn't sound: (mesh, report, repaired)."""
    if _sound(report):
        return mesh, report, False
    fixed = repair_cast(mesh)
    fixed_report = check_cast(fixed)
    if _sound(fixed_report):
        return fixed, fixed_report, True
    return mesh, report, False


def _solid_stage(scan, base_mm, trim_mm, smooth_mm, progress, cache, repair=False):
    """build_cast (then one repair attempt if `repair`), kept in `cache` for this scan and
    these settings. Returns (solid, report, repaired); the solid is the caller's own copy."""
    key = None
    if cache is not None:
        key = (_fingerprint(scan), float(base_mm), float(trim_mm), float(smooth_mm), repair)
        if cache.get("solid_key") == key:
            solid, report, repaired = cache["solid"]
            if progress is not None:
                progress(1.0, "Solid cast ready")
            return solid.copy(), dict(report), repaired
    solid, report = build_cast(scan, base_mm, trim_mm, smooth_mm, progress, with_report=True)
    repaired = False
    if repair:
        solid, report, repaired = _try_repair(solid, report)
    if cache is not None:
        cache.clear()                              # a new solid: nothing measured on the old one fits
        cache["solid_key"], cache["solid"] = key, (solid, dict(report), repaired)
        solid = solid.copy()
    return solid, report, repaired


def _fingerprint(mesh):
    import hashlib
    d = hashlib.blake2b(digest_size=16)
    d.update(np.ascontiguousarray(mesh.vertices).tobytes())
    d.update(np.ascontiguousarray(mesh.faces).tobytes())
    return d.hexdigest()


def make_cast(scan, base_mm, trim_mm, smooth_mm, hollow_mm=0, inner_smooth_mm=3.0, progress=None,
              drain_holes=0, drain_mm=4.0, cache=None, drain_gap_mm=DRAIN_GAP_MM):
    """build_cast + watertight check, with one automatic repair attempt.
    hollow_mm > 0 makes a hollow cast with walls that thick, open underneath;
    inner_smooth_mm rounds its inside (see hollow_out); drain_holes (up to 4) of drain_mm across
    are drilled through its base wall (see add_drain_holes). Solid casts get no holes.
    Returns (solid, report); report['repaired'] says whether a repair was needed.
    report['hollow'] says whether the cast is hollow.

    cache: optional dict kept by the caller for one jaw between builds. The solid cast is
    kept in it (for this exact scan and base settings), and for hollow casts the measured
    wall too, so changing only later settings skips the steps before them. The casts come
    out exactly as without it."""
    if hollow_mm and hollow_mm > 0:
        def part(lo, hi):
            if progress is None:
                return None
            return lambda f, msg: progress(lo + (hi - lo) * f, "Solid cast ready" if msg == "Done" else msg)
        # close small gaps in the scan (a missing triangle or two) before hollowing, so the
        # hollow shell and its drain holes are built on a sound cast
        solid, report, fixed_solid = _solid_stage(scan, base_mm, trim_mm, smooth_mm,
                                                  part(0, 0.4), cache, repair=True)
        if not _sound(report):
            raise ValueError("The solid could not be closed and oriented. Repair the scan before hollowing.")
        z_base = float(solid.vertices[:, 2].min())
        shell_key = (float(hollow_mm), float(inner_smooth_mm or 0))
        if cache is not None and cache.get("shell_key") == shell_key:
            shell, shell_report, fixed_shell = cache["shell"]       # only the holes changed
            solid, report = shell.copy(), dict(shell_report)
        else:
            solid = hollow_out(solid, hollow_mm, inner_smooth_mm, part(0.4, 0.92), cache=cache)
            solid, report, fixed_shell = _try_repair(solid, orient_faces(solid))
            if cache is not None:
                cache["shell_key"], cache["shell"] = shell_key, (solid, dict(report), fixed_shell)
                solid = solid.copy()
        drain = {"drain_holes": 0, "drain_at": [], "unvented_pockets": 0}
        repaired = fixed_solid or fixed_shell
        if drain_holes and _sound(report):
            if progress is not None:
                progress(0.94, "Cutting drain holes")
            solid, drain = add_drain_holes(solid, drain_holes, drain_mm, z_base, drain_gap_mm, scan)
            if "volume" in drain:            # the cutter's output is closed and oriented outwards
                report["volume"] = drain.pop("volume")
        if progress is not None:
            progress(1.0, "Done")
    else:
        solid, report, repaired = _solid_stage(scan, base_mm, trim_mm, smooth_mm, progress,
                                               cache, repair=True)
        drain = {"drain_holes": 0, "drain_at": [], "unvented_pockets": 0}
    solid, report, fixed_now = _try_repair(solid, report)
    report = dict(report, repaired=repaired or fixed_now)
    report["hollow"] = bool(hollow_mm and hollow_mm > 0)
    report["drain_mm"] = float(drain_mm)
    report.update(drain)
    if report["hollow"]:
        report.setdefault("drain_verified", False)
        report.setdefault("drain_requested", int(drain_holes))
        report.setdefault("drain_pockets", None)
        if fixed_now:
            report["drain_verified"] = verify_vents(solid, report)
    return solid, report
