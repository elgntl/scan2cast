"""
Raised and engraved text on finished casts.

Everything here works in a cast's own frame (teeth up, base down, as in Window.cast_local).
A Label says what to write and where: `anchor` is a point on the cast's surface, and the
letters are bent around the surface from there. "Up" for the letters is up as the user sees
it, so the upper cast (shown upside down in the bite) gets its own up direction.
"""
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

import scan2cast_core as core

FONT = "Arial"
STEP = 0.25            # mm between the points where the surface under the text is measured
REACH = 4.0            # mm the surface may rise or fall under one label
EMBED = 0.3            # mm raised letters sink into the cast, so the two merge cleanly
MIN_WALL_MM = 1.0      # mm of wall an engraving must leave on a hollow cast
BOTTOM_GAP_MM = 0.2    # mm the lowest letter must stay above the bottom of the cast
OUTSIDE, INSIDE, UNDER = 0, 1, 2       # which part of a cast a point of its surface is on


class TextError(ValueError):
    """This text can't be put here; the message says why, in words for the user."""


class UnderCast(TextError):
    def __init__(self, short=0.0):
        super().__init__("Text can't go under the cast. Keep it on the side.")
        self.short = short          # mm the lowest letter is below where it may be, if known


class OffEdge(TextError):
    def __init__(self):
        super().__init__("Part of the text is off the edge of the cast. "
                         "Move it, turn it or make it smaller.")


class InsideHollow(TextError):
    def __init__(self):
        super().__init__("Text can't go inside the hollow part or a drain hole. "
                         "Keep it on the outside.")


@dataclass
class Label:
    text: str
    style: str             # "raised" or "engraved"
    size: float            # letter height, mm
    depth: float           # how far it sticks out or cuts in, mm
    anchor: np.ndarray     # point on the cast surface the text is centred on
    angle: float = 0.0     # degrees, anticlockwise as the reader sees it


def text_outline(text, size):
    """The letters as a flat shapely shape in mm, centred on (0, 0), capitals `size` mm tall."""
    from PySide6 import QtGui
    from shapely import affinity
    from shapely.geometry import Polygon
    if not text.strip():
        raise TextError("Type the text first.")
    font = QtGui.QFont(FONT)
    font.setPixelSize(100)
    font.setBold(True)
    path = QtGui.QPainterPath()
    path.addText(0, 0, font, text)         # Qt joins and orders Arabic letters itself
    path = path.simplified()               # joined letters overlap: make them one outline
    shape = Polygon()
    for poly in path.toSubpathPolygons():
        xy = np.array([(q.x(), -q.y()) for q in poly])
        if len(xy) > 3:
            shape = shape.symmetric_difference(Polygon(xy).buffer(0))
    if shape.is_empty:
        raise TextError("This text has no letters that can be drawn.")
    scale = size / QtGui.QFontMetricsF(font).capHeight()
    shape = affinity.scale(shape, scale, scale, origin=(0, 0))
    x0, y0, x1, y1 = shape.bounds
    return affinity.translate(shape, -(x0 + x1) / 2, -(y0 + y1) / 2)


class Surface:
    """A cast prepared for quick questions: where does this ray hit it, which way does it face."""

    def __init__(self, mesh, drains=(), drain_mm=4.0):
        import pyvista as pv
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
        self.mesh = mesh
        self.drains, self.drain_mm = list(drains), drain_mm
        self._zones = None
        V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
        faces = np.hstack([np.full((len(F), 1), 3), F]).ravel()
        self._poly = pv.PolyData(V, faces)
        self._loc = vtkStaticCellLocator()
        self._loc.SetDataSet(self._poly)
        self._loc.BuildLocator()
        tri = V[F]
        self._cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])   # normal * 2 * area
        self._centres = tri.mean(axis=1)
        self._tree = cKDTree(self._centres)
        self.zmin = float(V[:, 2].min())
        self._front = None

    def hit(self, start, end):
        """First point where the segment start -> end meets the cast, or None."""
        from vtkmodules.vtkCommonCore import mutable
        t, sub = mutable(0.0), mutable(0)
        x, pc = [0.0] * 3, [0.0] * 3
        if self._loc.IntersectWithLine(list(map(float, start)), list(map(float, end)),
                                       1e-9, t, x, pc, sub):
            return np.array(x)
        return None

    def normal(self, point, radius=1.0):
        """Which way the surface faces around `point`, averaged over `radius` mm."""
        ref = self._cross[self._nearest(point)[1]]       # nearest surface, not nearest centre
        ref = ref / max(np.linalg.norm(ref), 1e-12)
        near = self._tree.query_ball_point(point, radius)
        n = self._cross[near]
        unit = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        total = n[unit @ ref > 0.6].sum(axis=0)          # don't average around a sharp edge
        length = np.linalg.norm(total)
        return total / length if length > 1e-12 else ref

    def distance(self, point):
        from vtkmodules.vtkCommonCore import mutable
        x = [0.0] * 3
        cell, sub, d2 = mutable(0), mutable(0), mutable(0.0)
        self._loc.FindClosestPoint(list(map(float, point)), x, cell, sub, d2)
        return float(np.sqrt(d2.get()))

    def _nearest(self, point):
        from vtkmodules.vtkCommonCore import mutable
        x = [0.0] * 3
        cell, sub, d2 = mutable(0), mutable(0), mutable(0.0)
        self._loc.FindClosestPoint(list(map(float, point)), x, cell, sub, d2)
        return np.array(x), int(cell.get())

    def closest(self, point):
        return self._nearest(point)[0]

    def zone(self, point):
        """OUTSIDE, INSIDE (the hollow and its drain holes) or UNDER (the flat bottom)."""
        if self._zones is None:
            self._zones = self._find_zones()
        return int(self._zones[self._nearest(point)[1]])

    def _find_zones(self):
        """Without the bottom and the drain holes, the outside of a hollow cast and its inside
        no longer touch. The outside is the piece with the top of the teeth on it."""
        F = np.asarray(self.mesh.faces)
        z = np.asarray(self.mesh.vertices)[:, 2][F]
        down = self._cross[:, 2] < -0.7 * np.linalg.norm(self._cross, axis=1)
        under = down & (z.max(axis=1) < self.zmin + 0.05)
        cut = under.copy()
        for a, b in self.drains:
            a, b = np.asarray(a, float), np.asarray(b, float)
            rel = self._centres - a
            along = np.clip(rel @ (b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
            cut |= np.linalg.norm(rel - along[:, None] * (b - a), axis=1) < self.drain_mm / 2 + 0.15
        zones = np.full(len(F), INSIDE, np.int8)
        zones[under] = UNDER
        rest = np.flatnonzero(~cut)
        if len(rest):
            _, piece = core.face_pieces(F[rest])
            zones[rest[piece == piece[np.argmax(z[rest].max(axis=1))]]] = OUTSIDE
        return zones


def up_of(role):
    """'Up' as the user sees it, in the cast's own frame. Upper casts are shown flipped."""
    return np.array([0.0, 0.0, -1.0 if role == "upper" else 1.0])


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def front_direction(surface):
    """Horizontal direction towards the front teeth. The open back of the arch is the longest
    straight side of the outline's convex hull; the front is away from it."""
    if surface._front is None:
        from scipy.spatial import ConvexHull
        xy = np.asarray(surface.mesh.vertices)[:, :2]
        hull = xy[ConvexHull(xy).vertices]
        edges = np.roll(hull, -1, axis=0) - hull
        i = int(np.argmax(np.linalg.norm(edges, axis=1)))
        out = _unit(np.array([edges[i, 1], -edges[i, 0]]))       # outwards, hull is anticlockwise
        surface._front = np.array([-out[0], -out[1], 0.0])
    return surface._front


def reading_frame(surface, anchor, role):
    """(right, up, outward) for text at `anchor`, before the label's own rotation."""
    n = surface.normal(anchor)
    up = up_of(role) if abs(n[2]) < 0.8 else front_direction(surface)
    b = _unit(up - n * np.dot(up, n))
    return np.cross(b, n), b, n


def _walk(surface, anchor, b, n0, direction, length):
    """Points and outward directions every STEP mm along the surface from `anchor`, staying
    in the plane square to b - this is what bends a line of text around a curved wall."""
    pts, normals = [anchor], [_unit(n0 - b * np.dot(n0, b))]
    for _ in range(int(np.ceil(length / STEP)) + 1):
        p, n = pts[-1], normals[-1]
        q = p + direction * STEP * np.cross(b, n)
        h = surface.hit(q + n * 1.5, q - n * 1.5)
        if h is None:                              # off the edge: carry on straight
            pts.append(q)
            normals.append(n)
            continue
        m = surface.normal(h)
        m = m - b * np.dot(m, b)
        if np.linalg.norm(m) < 0.3 or np.dot(_unit(m), n) < 0.8:   # a sharp turn: don't follow it
            m = n
        pts.append(h)
        normals.append(_unit(0.5 * n + 0.5 * _unit(m)))
    return np.array(pts), np.array(normals)


class _Wrap:
    """Maps flat text coordinates (u right, v up, w out of the surface) onto the cast."""

    def __init__(self, surface, label, role):
        from shapely import affinity, contains_xy
        self.shape = affinity.rotate(text_outline(label.text, label.size), label.angle,
                                     origin=(0, 0))
        anchor = surface.closest(label.anchor)
        _, self.b, n0 = reading_frame(surface, anchor, role)
        self.outward = n0
        x0, y0, x1, y1 = self.shape.bounds
        right_p, right_n = _walk(surface, anchor, self.b, n0, +1, x1 + 1)
        left_p, left_n = _walk(surface, anchor, self.b, n0, -1, -x0 + 1)
        self.c = np.vstack([left_p[:0:-1], right_p])
        self.n = np.vstack([left_n[:0:-1], right_n])
        self.u0 = -(len(left_p) - 1) * STEP
        self.v0 = y0 - 1
        nu, nv = len(self.c), int(np.ceil((y1 - y0 + 2) / STEP)) + 1
        us = self.u0 + STEP * np.arange(nu)
        vs = self.v0 + STEP * np.arange(nv)
        U, V = np.meshgrid(us, vs, indexing="ij")
        self.needed = contains_xy(self.shape.buffer(STEP), U, V)
        height = np.full((nu, nv), np.nan)
        for i, j in zip(*np.nonzero(self.needed)):
            base = self.c[i] + vs[j] * self.b
            h = surface.hit(base + self.n[i] * REACH, base - self.n[i] * REACH)
            if h is not None:
                height[i, j] = np.dot(h - base, self.n[i])
        found = np.isfinite(height)
        self.missing = 1 - found[self.needed].mean() if self.needed.any() else 1.0
        if not found.any() or self.missing > 0.2:
            raise OffEdge()
        nearest = ndimage.distance_transform_edt(~found, return_distances=False,
                                                 return_indices=True)
        self.height = height[tuple(nearest)]
        samples = np.argwhere(found & self.needed)
        base = self.c[samples[:, 0]] + vs[samples[:, 1], None] * self.b
        self.points = base + self.n[samples[:, 0]] * height[found & self.needed][:, None]
        self.point_normals = self.n[samples[:, 0]]

    def map(self, uvw):
        u, v, w = uvw[:, 0], uvw[:, 1], uvw[:, 2]
        fu, fv = (u - self.u0) / STEP, (v - self.v0) / STEP
        c = np.column_stack([ndimage.map_coordinates(self.c[:, k], [fu], order=1, mode="nearest")
                             for k in range(3)])
        n = np.column_stack([ndimage.map_coordinates(self.n[:, k], [fu], order=1, mode="nearest")
                             for k in range(3)])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        s = ndimage.map_coordinates(self.height, [fu, fv], order=1, mode="nearest")
        return c + v[:, None] * self.b + n * (s + w)[:, None]

    def to_uvw(self, points):
        """The reverse of map(): where points near the text lie, as (u, v, height off the surface)."""
        if not hasattr(self, "_tree"):
            self._tree = cKDTree(self.c)
        c0 = self.c[int(round(-self.u0 / STEP))]
        v = (points - c0) @ self.b
        q = points - v[:, None] * self.b
        _, i = self._tree.query(q)
        d = q - self.c[i]
        u = self.u0 + i * STEP + np.einsum("ij,ij->i", d, np.cross(self.b, self.n[i]))
        s = ndimage.map_coordinates(self.height, [(u - self.u0) / STEP, (v - self.v0) / STEP],
                                    order=1, mode="nearest")
        return u, v, np.einsum("ij,ij->i", d, self.n[i]) - s

    def flat(self, low, high, grow=0.0):
        """The letters as a closed solid in flat text coordinates, `low` to `high` mm thick."""
        import manifold3d as mf
        from shapely.geometry.polygon import orient
        shape = self.shape.buffer(grow) if grow else self.shape
        shape = shape.simplify(0.01)
        rings = []
        for g in getattr(shape, "geoms", [shape]):
            if g.is_empty or g.area < 1e-4:
                continue
            g = orient(g, 1.0)
            rings += [np.asarray(r.coords)[:-1] for r in [g.exterior, *g.interiors]]
        solid = mf.CrossSection(rings).extrude(high - low).translate((0.0, 0.0, low))
        return solid.refine_to_length(0.5)

    def solid(self, low, high, grow=0.0):
        """The letters as a closed solid on the cast, from `low` to `high` mm off its surface."""
        return self.flat(low, high, grow).warp_batch(lambda pts: self.map(np.asarray(pts)))


def _to_mesh(body):
    out = body.to_mesh64()
    return trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts),
                           process=False)


def _to_solid(mesh):
    import manifold3d as mf
    return mf.Manifold(mf.Mesh64(vert_properties=np.asarray(mesh.vertices, np.float64),
                                 tri_verts=np.asarray(mesh.faces, np.uint64)))


def letters_mesh(surface, label, role, low=None, high=None):
    """Just the letters of one label, bent onto the cast (for the preview and for picking)."""
    wrap = _Wrap(surface, label, role)
    if low is None:
        low, high = (-EMBED, label.depth) if label.style == "raised" else (-0.05, 0.12)
    return _to_mesh(wrap.solid(low, high))


def _wall_under(surface, wrap):
    """The thinnest the cast is, in mm, under the letters."""
    every = max(1, len(wrap.points) // 400)
    found = []
    for p, n in zip(wrap.points[::every], wrap.point_normals[::every]):
        h = surface.hit(p - n * 0.05, p - n * 40)
        if h is not None:
            found.append(np.linalg.norm(h - p))
    return float(np.percentile(found, 3)) if found else np.inf


def _survives_stl(mesh):
    """Whether the mesh is still closed once its points are stored as STL stores them."""
    back = trimesh.Trimesh(np.asarray(mesh.vertices, np.float32), mesh.faces.copy())
    return bool(back.is_watertight and back.is_winding_consistent)


@dataclass
class Look:
    """A label worked out on its cast: where its letters lie and how deep they will really be."""
    label: Label
    wrap: _Wrap
    depth: float
    notes: list


def place_letters(surface, label, role, hollow=False):
    """The Look of `label` on this cast. Raises TextError if it can't be made there.
    The 3D view and the export both go through here, so they always agree."""
    where = surface.zone(label.anchor)
    if where == UNDER:
        raise UnderCast()
    if where == INSIDE:
        raise InsideHollow()
    wrap = _Wrap(surface, label, role)
    _check_outside(surface, wrap)
    raised = label.style == "raised"
    depth, notes = label.depth, []
    if not raised and hollow:
        wall = _wall_under(surface, wrap)
        room = round(wall - MIN_WALL_MM, 1)
        if room < 0.2:
            raise TextError(f"The wall is only {wall:.1f} mm here, too thin to engrave. "
                            "Choose Raised, or move the text to a thicker part.")
        if depth > room:
            depth = room
            notes.append(f"Engraved {depth:.1f} mm deep here, to leave {MIN_WALL_MM:g} mm of wall.")
    return Look(label, wrap, depth, notes)


def _check_outside(surface, wrap):
    """Raises if any real part of the text reaches under the cast or into the hollow."""
    shape = wrap.shape
    rim = np.vstack([np.asarray(g.exterior.coords) for g in getattr(shape, "geoms", [shape])])
    lowest = wrap.map(np.column_stack([rim, np.zeros(len(rim))]))[:, 2].min()
    if lowest < surface.zmin + BOTTOM_GAP_MM:
        raise UnderCast(surface.zmin + BOTTOM_GAP_MM - lowest)
    every = max(1, len(wrap.points) // 150)
    zones = np.array([surface.zone(p) for p in wrap.points[::every]])
    if (zones == UNDER).mean() > 0.02:
        raise UnderCast()
    if (zones == INSIDE).mean() > 0.03:
        raise InsideHollow()


def letters_of(look):
    """What to draw for the letters themselves: the raised letters, or the floor and sides
    of the engraved ones."""
    if look.label.style == "raised":
        return _to_mesh(look.wrap.solid(-EMBED, look.depth))
    flat = _to_mesh(look.wrap.flat(-look.depth, 0.0))
    lid = (flat.vertices[flat.faces][:, :, 2] > -1e-6).all(axis=1)     # leave the top open
    return trimesh.Trimesh(look.wrap.map(np.asarray(flat.vertices)), flat.faces[~lid][:, ::-1],
                           process=False)


def frame_of(look, margin=0.8):
    """A closed line around the text, lying on the cast, to show which text is selected."""
    x0, y0, x1, y1 = look.wrap.shape.bounds
    x0, y0, x1, y1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
    pts = []
    for a, b in zip(corners[:-1], corners[1:]):
        n = max(2, int(np.linalg.norm(b - a) / 0.5))
        pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    uv = np.vstack(pts + [corners[:1]])
    out = look.depth if look.label.style == "raised" else 0.0
    return look.wrap.map(np.column_stack([uv, np.full(len(uv), out + 0.15)]))


def _refine(tris, normals, boxes, max_edge):
    """Split the triangles that are near the text until they are fine enough to cut letters in."""
    done_t, done_n = [], []
    while len(tris):
        lo, hi = tris.min(axis=1), tris.max(axis=1)
        near = np.zeros(len(tris), bool)
        for a, b in boxes:
            near |= ((hi >= a) & (lo <= b)).all(axis=1)
        edge = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1)
        split = near & (edge > max_edge)
        done_t.append(tris[~split])
        done_n.append(normals[~split])
        out = []
        for x in (tris[split], normals[split]):
            a, b, c = x[:, 0], x[:, 1], x[:, 2]
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            out.append(np.concatenate([np.stack(t, axis=1) for t in
                                       ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]))
        tris, normals = out
    return np.concatenate(done_t), np.concatenate(done_n)


class LiveCut:
    """Cuts engraved letters into a cast *for display*, fast enough to follow the mouse.

    Nothing here is printed - the export does a proper solid cut. The cast is split into
    `rest`, which is big and only changes when a text moves to a new area, and `patch`,
    the small part around the texts, which is re-cut on every move."""

    MARGIN = 5.0        # mm a text can move before `rest` has to be split again
    RES = 0.06          # mm, resolution of the letter outlines in the cut

    def __init__(self, mesh):
        import pyvista as pv
        base = pv.wrap(mesh).compute_normals(split_vertices=True, feature_angle=30,
                                             cell_normals=False)
        self.P = np.asarray(base.points, float)
        self.N = np.asarray(base.point_data["Normals"], float)
        self.F = base.faces.reshape(-1, 4)[:, 1:]
        tri = self.P[self.F]
        self.fmin, self.fmax = tri.min(axis=1), tri.max(axis=1)
        self.windows, self.inside, self.rest = [], None, None
        self._fields = {}

    def _part(self, faces):
        used, inverse = np.unique(self.F[faces], return_inverse=True)
        return self.P[used], self.N[used], inverse.reshape(-1, 3)

    def _field(self, shape):
        """Signed distance to the letters' outline on a grid: negative inside a letter."""
        key = shape.wkb
        if key not in self._fields:
            from shapely import contains_xy
            x0, y0, x1, y1 = shape.bounds
            xs, ys = np.arange(x0 - 1, x1 + 1, self.RES), np.arange(y0 - 1, y1 + 1, self.RES)
            inside = contains_xy(shape, *np.meshgrid(xs, ys, indexing="ij"))
            d = (ndimage.distance_transform_edt(~inside)
                 - ndimage.distance_transform_edt(inside)) * self.RES
            if len(self._fields) > 24:
                self._fields.clear()
            self._fields[key] = (d, xs[0], ys[0])
        return self._fields[key]

    def update(self, looks):
        """(rest, patch) for these engraved texts, each as (points, normals, faces).
        `rest` is the very same object as last time if it hasn't changed."""
        import pyvista as pv
        boxes = [(k.wrap.points.min(0) - 1.0, k.wrap.points.max(0) + 1.0) for k in looks]
        covered = all(any((lo >= a).all() and (hi <= b).all() for a, b in self.windows)
                      for lo, hi in boxes)
        if self.rest is None or not covered or len(self.windows) != len(boxes):
            self.windows = [(lo - self.MARGIN, hi + self.MARGIN) for lo, hi in boxes]
            self.inside = np.zeros(len(self.F), bool)
            for a, b in self.windows:
                self.inside |= ((self.fmax >= a) & (self.fmin <= b)).all(axis=1)
            self.rest = self._part(~self.inside)
        window = np.flatnonzero(self.inside)
        near = np.zeros(len(window), bool)
        for lo, hi in boxes:
            near |= ((self.fmax[window] >= lo) & (self.fmin[window] <= hi)).all(axis=1)
        chosen, others = window[near], window[~near]

        tris, normals = _refine(self.P[self.F[chosen]], self.N[self.F[chosen]], boxes, 0.45)
        pts, nrm = tris.reshape(-1, 3), normals.reshape(-1, 3)
        value = np.full(len(pts), 5.0)
        for look, (lo, hi) in zip(looks, boxes):
            here = ((pts >= lo) & (pts <= hi)).all(axis=1)
            if not here.any():
                continue
            u, v, w = look.wrap.to_uvw(pts[here])
            field, x0, y0 = self._field(look.wrap.shape)
            d = ndimage.map_coordinates(field, [(u - x0) / self.RES, (v - y0) / self.RES],
                                        order=1, mode="constant", cval=5.0)
            d[np.abs(w) > 0.8] = 5.0               # some other surface behind or in front
            value[here] = np.minimum(value[here], d)

        corner = value.reshape(-1, 3)
        touched = (corner < 0.3).any(axis=1)
        keep_p, keep_n = [tris[~touched].reshape(-1, 3)], [normals[~touched].reshape(-1, 3)]
        if touched.any():
            flat = tris[touched].reshape(-1, 3)
            poly = pv.PolyData(flat, np.hstack([np.full((len(flat) // 3, 1), 3),
                                                np.arange(len(flat)).reshape(-1, 3)]).ravel())
            poly.point_data["Normals"] = normals[touched].reshape(-1, 3)
            poly.point_data["letters"] = corner[touched].ravel()
            poly = poly.clip_scalar(scalars="letters", value=0.0, invert=False).triangulate()
            if poly.n_cells:
                idx = poly.faces.reshape(-1, 4)[:, 1:].ravel()
                keep_p.append(np.asarray(poly.points, float)[idx])
                keep_n.append(np.asarray(poly.point_data["Normals"], float)[idx])
        cut_p, cut_n = np.concatenate(keep_p), np.concatenate(keep_n)
        cut_n = cut_n / np.maximum(np.linalg.norm(cut_n, axis=1, keepdims=True), 1e-12)
        o_p, o_n, o_f = self._part(others)
        P = np.concatenate([cut_p, o_p])
        N = np.concatenate([cut_n, o_n])
        F = np.concatenate([np.arange(len(cut_p)).reshape(-1, 3), o_f + len(cut_p)])
        return self.rest, (P, N, F)


def _merge_one(mesh, surface, label, role, hollow):
    look = place_letters(surface, label, role, hollow)
    body = _to_solid(mesh)
    # letters that touch at a single point can leave a pinch that STL tears open;
    # making them a hair fatter or thinner separates it
    for grow in (0.0, 0.02, -0.02, 0.04):
        if label.style == "raised":
            merged = body + look.wrap.solid(-EMBED, look.depth, grow)
        else:
            merged = body - look.wrap.solid(-look.depth, 0.5, grow)
        out = core.weld(_to_mesh(merged))
        if _survives_stl(out):
            return out, look.notes
    raise TextError("This text couldn't be merged cleanly here. Try moving it a little.")


def apply_labels(cast, surface, labels, role, hollow=False):
    """A copy of `cast` with every label merged in, and a list of notes for each label.
    `surface` is Surface(cast): text is placed on the plain cast, not on other text."""
    out, notes = cast, []
    for label in labels:
        out, said = _merge_one(out, surface, label, role, hollow)
        notes.append(said)
    return (out.copy() if out is cast else out), notes


def check_label(surface, label, role, scan_points=None, drains=(), drain_mm=4.0):
    """Warnings for a label that can be made but maybe shouldn't go here."""
    wrap = _Wrap(surface, label, role)
    pts = wrap.points
    notes = []
    if scan_points is not None and len(scan_points) and len(pts):
        d, _ = cKDTree(scan_points).query(pts, distance_upper_bound=0.6)
        if np.isfinite(d).mean() > 0.15:
            notes.append("This text is on the teeth or gums, so it changes the scanned surface.")
    for a, b in drains:
        a, b = np.asarray(a, float), np.asarray(b, float)
        along = np.clip((pts - a) @ (b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
        if (np.linalg.norm(pts - (a + along[:, None] * (b - a)), axis=1)
                < drain_mm / 2 + 0.3).any():
            notes.append("This text is over a drain hole and may block it.")
            break
    if wrap.missing > 0.03:
        notes.append("Part of the text hangs over an edge or a hole.")
    return notes


SPOTS = ("front", "back", "left", "right")


def quick_spot(surface, spot, role, size=4.0):
    """A ready-made place for text: 'front', 'back', 'left' or 'right' (the patient's)."""
    V = np.asarray(surface.mesh.vertices)
    lo, hi = V.min(0), V.max(0)
    mid = (lo + hi) / 2
    front = front_direction(surface)
    right = np.cross(front, up_of(role))
    d = {"front": front, "back": -front, "right": right, "left": -right}[spot]
    far = float(np.linalg.norm(hi - lo))
    z = surface.zmin + max(size / 2 + 1.0, 4.0)
    for height in (z, z + 2, z - 1, z + 5):
        start = np.array([mid[0], mid[1], height])
        # the back looks right through: between the two sides of an arch there may be no
        # cast until the inside of the front
        h = surface.hit(start + d * far, start - d * far if spot == "back" else start)
        if h is not None:
            return h
    raise TextError(f"Couldn't find a place for text on the {spot}. Click on the cast instead.")


def anchor_for(surface, point, role, u, v):
    """Where a text's anchor must be for the spot (u, v) of the text to lie on `point`.
    Measured along the surface, so it stays true however much the wall curves."""
    p = nudge(surface, point, role, 0, -v) if v else np.asarray(point, float)
    steps = max(1, int(np.ceil(abs(u) / 0.5)))
    for _ in range(steps):               # a little at a time, turning with the wall
        p = nudge(surface, p, role, -u / steps, 0)
    return p


def nudge(surface, anchor, role, du, dv):
    """`anchor` moved du mm right and dv mm up along the surface (as the reader sees it)."""
    right, up, n = reading_frame(surface, anchor, role)
    p = np.asarray(anchor, float)
    steps = max(1, int(np.ceil(max(abs(du), abs(dv)) / 0.5)))
    for _ in range(steps):
        q = p + (right * du + up * dv) / steps
        h = surface.hit(q + n * 2.5, q - n * 2.5)
        if h is None:
            break
        p = h
    return p
