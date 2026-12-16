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


def load_raw(path):
    m = trimesh.load(path, force="mesh")
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"No triangles found in {os.path.basename(path)}.")
    return largest_part(m)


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
    for root in np.unique(body, return_index=True)[1]:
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
    key = np.sort(F, axis=1)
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


ROUND_GAP_MM = 1.0   # mm a new area must be away from the hollow to be judged on its own
ROUND_STEPS_MM = (2.5, 2.0, 1.5, 1.0, 0.5)   # smaller balls tried for narrower parts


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
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label, zoom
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
    for k, r in enumerate(radii):
        centre = room > r                          # where a ball of radius r fits
        if not centre.any():
            continue
        report(0.4 + 0.15 * k / len(radii), f"Rounding the inside ({r:g} mm)")
        reached = (distance_transform_edt(~centre, sampling=h) - 0.5 * h < r) & hollow
        new = reached & ~kept & ~rejected
        if kept.any() and new.any():
            seed = new & (distance_transform_edt(~kept, sampling=h) > gap)
            parts, n = label(seed)
            to_bottom = np.zeros(n + 1, dtype=bool)
            to_bottom[np.unique(parts[:k_base])] = True
            to_bottom[0] = False
            seed = to_bottom[parts]
            accepted = new & (distance_transform_edt(~seed, sampling=h) <= gap + h) if seed.any() \
                else np.zeros_like(new)
            rejected |= new & ~accepted
            new = accepted
        kept |= new
    if not kept.any():                             # too narrow even for the smallest ball
        return fine_room
    edge = np.where(kept, distance_transform_edt(kept, sampling=h) - 0.5 * h,
                    0.5 * h - distance_transform_edt(~kept, sampling=h))
    edge = gaussian_filter(edge.astype(np.float32), 1.0)
    edge = zoom(edge, [f / c for f, c in zip(fine_shape, edge.shape)], order=1, grid_mode=False)
    edge = gaussian_filter(edge[:fine_shape[0], :fine_shape[1], :fine_shape[2]], 1.0)  # no kinks
    return np.minimum(fine_room, edge)             # never more hollow than the wall allows


def hollow_out(solid, wall_mm, inner_smooth_mm=3.0, progress=None):
    """Turn a solid cast into a shell with walls wall_mm thick, open underneath.

    The outside stays exactly as it was. The inside surface is built from a 3D grid: the
    cast is filled into small cubes, each cube's depth below the outside is measured, and
    the inside surface is drawn where that depth equals the wall thickness, so the wall
    can't fold through itself. Raises ValueError if the wall leaves no room for a hollow.

    inner_smooth_mm rounds the inside like a ball of that radius rolled around in the hollow:
    bumps and grooves smaller than the ball (the teeth) are filled in, so the inside doesn't
    copy them. The wall only gets thicker where that happens, never thinner. 0 = no rounding.
    """
    import pyvista as pv
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil

    def report(f, msg):
        if progress is not None:
            progress(f, msg)

    V, F = np.asarray(solid.vertices), np.asarray(solid.faces)
    z_base = float(V[:, 2].min())
    too_thick = ValueError(f"Wall thickness {wall_mm:g} mm is too thick for this cast: no room "
                           "is left for a hollow inside. Use a thinner wall or a thicker base.")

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
                     distance_transform_edt(inside, sampling=h) - 0.5 * h,
                     0.5 * h - distance_transform_edt(~inside, sampling=h)).astype(np.float32)
    depth = gaussian_filter(depth, 1.0)
    margin = 0.05                                   # keeps the final smoothing from thinning the wall
    room = depth - (wall_mm + margin)               # > 0: may be hollow

    # 2b. round the inside with the biggest ball that fits each part of the hollow
    room = _round_inside(room, float(inner_smooth_mm or 0), h, k_base, report)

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
    rim = rims[0]
    if len(holes) == 1:
        pts, tri = _stitch(rim, holes[0])
    else:                                       # several hollows: triangulate the ring with holes
        pts = np.vstack([rim] + holes)
        ends = np.cumsum([len(rim)] + [len(l) for l in holes]).astype(np.uint32)
        tri = earcut.triangulate_float64(np.ascontiguousarray(pts[:, :2], dtype=np.float64), ends)
    pts = pts.copy()
    pts[:, 2] = z_base
    ring = trimesh.Trimesh(pts, np.asarray(tri).reshape(-1, 3), process=False)

    # 5. one closed shell, every triangle facing out
    report(0.95, "Joining the shell")
    shell = trimesh.util.concatenate([outer, inner, ring])
    shell.merge_vertices()
    return weld(shell)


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


def make_cast(scan, base_mm, trim_mm, smooth_mm, hollow_mm=0, inner_smooth_mm=3.0, progress=None):
    """build_cast + watertight check, with one automatic repair attempt.
    hollow_mm > 0 makes a hollow cast with walls that thick, open underneath;
    inner_smooth_mm rounds its inside (see hollow_out).
    Returns (solid, report); report['repaired'] says whether a repair was needed.
    report['hollow'] says whether the cast is hollow."""
    if hollow_mm and hollow_mm > 0:
        def part(lo, hi):
            if progress is None:
                return None
            return lambda f, msg: progress(lo + (hi - lo) * f, "Solid cast ready" if msg == "Done" else msg)
        solid, report = build_cast(scan, base_mm, trim_mm, smooth_mm, part(0, 0.4), with_report=True)
        solid = hollow_out(solid, hollow_mm, inner_smooth_mm, part(0.4, 0.95))
        report = orient_faces(solid)
        if progress is not None:
            progress(1.0, "Done")
    else:
        solid, report = build_cast(scan, base_mm, trim_mm, smooth_mm, progress, with_report=True)
    report["repaired"] = False
    if not (report["watertight"] and report["winding_ok"]):
        fixed = repair_cast(solid)
        fixed_report = check_cast(fixed)
        if fixed_report["watertight"]:
            solid, report = fixed, dict(fixed_report, repaired=True)
    report["hollow"] = bool(hollow_mm and hollow_mm > 0)
    return solid, report
