"""
The 'Text on casts' panel of Scan2Cast, and the mouse handling that goes with it.

TextController owns the texts the user has added. Each text has a copy per cast it is on
(Place: where and at what angle). While the user edits, the letters are drawn on top of the
cast in their final look: raised letters in the cast's colour, engraved letters cut into
the drawing. The solid merge for the STL is made silently in the background and is never
swapped onto the screen.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets

import scan2cast_core as core
import scan2cast_text as tx

ROLES = ("upper", "lower")
NUDGE_MM = 0.5
FRAME = "#3d8bfd"
MATERIAL = dict(ambient=0.25, diffuse=0.8, specular=0.35, specular_power=25)
TURN_DEG_PER_S = 70.0      # how fast the view turns with the text held right at its edge


def turn_speed(x, grab_x, width):
    """Degrees a second the view should turn while a text is dragged with the mouse at `x`
    (px from the left of a view `width` px wide): positive to the right, 0 away from the
    edges. `grab_x` is where the text was picked up; only pushing outwards from there counts."""
    edge = max(40.0, 0.14 * width)
    right, left = (x - (width - edge)) / edge, (edge - x) / edge
    if right > 0 and x > grab_x + 15:
        return TURN_DEG_PER_S * min(1.0, right)
    if left > 0 and x < grab_x - 15:
        return -TURN_DEG_PER_S * min(1.0, left)
    return 0.0


@dataclass
class Place:
    anchor: np.ndarray
    angle: float = 0.0


@dataclass
class TextItem:
    text: str = "Your text"
    style: str = "raised"
    size: float = 4.0
    depth: float = 0.6
    places: dict = field(default_factory=dict)        # role -> Place

    @property
    def cast(self):
        return "both" if len(self.places) == 2 else next(iter(self.places), "")

    def label(self, role):
        p = self.places[role]
        return tx.Label(self.text, self.style, self.size, self.depth, p.anchor.copy(), p.angle)


class TextPanel(QtWidgets.QWidget):
    """The controls. They only show things and report clicks; TextController does the work."""

    def __init__(self):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.b_add = QtWidgets.QPushButton("+ Add text")
        self.b_add.setToolTip("Write a name, a case number or anything else on the casts.\n"
                              "Generate the casts first.")
        lay.addWidget(self.b_add)
        self.list = QtWidgets.QListWidget()
        self.list.setToolTip("Your texts. Pick one to change or move it.")
        self.list.setMaximumHeight(92)
        lay.addWidget(self.list)

        self.editor = QtWidgets.QWidget()
        ed = QtWidgets.QVBoxLayout(self.editor)
        ed.setContentsMargins(0, 0, 0, 0)
        ed.setSpacing(8)
        self.text_edit = QtWidgets.QLineEdit()
        self.text_edit.setPlaceholderText("Type anything…")
        self.text_edit.setToolTip("The words on the cast: English, Arabic, numbers.")
        ed.addWidget(self.text_edit)

        row = QtWidgets.QHBoxLayout()
        self.casts = {}
        for key, name in (("upper", "Upper"), ("lower", "Lower"), ("both", "Both")):
            b = QtWidgets.QRadioButton(name)
            self.casts[key] = b
            row.addWidget(b)
        self.cast_group = QtWidgets.QButtonGroup(self)
        for b in self.casts.values():
            self.cast_group.addButton(b)
        ed.addLayout(row)

        self.move_who = QtWidgets.QComboBox()
        for key, name in (("both", "Move both copies"), ("upper", "Move the upper copy"),
                          ("lower", "Move the lower copy")):
            self.move_who.addItem(name, key)
        self.move_who.setToolTip("Which copy the position, arrows and rotation change.\n"
                                 "Dragging a copy with the mouse always moves just that one.")
        ed.addWidget(self.move_who)

        ed.addWidget(QtWidgets.QLabel("Position"))
        self.b_place = QtWidgets.QPushButton("Click on the cast to place")
        self.b_place.setCheckable(True)
        self.b_place.setToolTip("Press this, then click the spot on a cast where the text should go.\n"
                                "You can also drag the text with the mouse.")
        ed.addWidget(self.b_place)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        self.spots = {}
        tips = {"front": "In front of the front teeth.", "back": "At the back of the arch.",
                "left": "The patient's left side.", "right": "The patient's right side."}
        for k, (key, name) in enumerate((("front", "Front"), ("back", "Back"),
                                         ("left", "Left"), ("right", "Right"))):
            b = QtWidgets.QPushButton(name)
            b.setToolTip(tips[key])
            self.spots[key] = b
            grid.addWidget(b, k // 2, k % 2)
        ed.addLayout(grid)

        ed.addWidget(QtWidgets.QLabel("Nudge"))
        pad = QtWidgets.QGridLayout()
        pad.setSpacing(4)
        self.arrows = {}
        for sign, (r, c), step in (("↑", (0, 1), (0, 1)), ("←", (1, 0), (-1, 0)),
                                   ("→", (1, 2), (1, 0)), ("↓", (2, 1), (0, -1))):
            b = QtWidgets.QPushButton(sign)
            b.setFixedSize(46, 32)
            b.setAutoRepeat(True)
            b.setToolTip(f"Move the text {NUDGE_MM:g} mm.")
            self.arrows[step] = b
            pad.addWidget(b, r, c)
        holder = QtWidgets.QHBoxLayout()
        holder.addStretch(1)
        holder.addLayout(pad)
        holder.addStretch(1)
        ed.addLayout(holder)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignLeft)
        self.angle = QtWidgets.QSpinBox()
        self.angle.setRange(-180, 180)
        self.angle.setSingleStep(5)
        self.angle.setWrapping(True)
        self.angle.setSuffix("°")
        self.angle.setToolTip("Turn the text.")
        form.addRow("Rotate", self.angle)
        style_row = QtWidgets.QHBoxLayout()
        self.raised = QtWidgets.QRadioButton("Raised")
        self.raised.setToolTip("Elevation: the letters stick out of the cast.")
        self.engraved = QtWidgets.QRadioButton("Engraved")
        self.engraved.setToolTip("Depression: the letters are cut into the cast.")
        self.style_group = QtWidgets.QButtonGroup(self)
        for b in (self.raised, self.engraved):
            self.style_group.addButton(b)
            style_row.addWidget(b)
        form.addRow(style_row)
        self.size = QtWidgets.QDoubleSpinBox()
        self.size.setRange(2, 15)
        self.size.setSingleStep(0.5)
        self.size.setSuffix(" mm")
        self.size.setToolTip("How tall the letters are (2-15 mm).")
        form.addRow("Size", self.size)
        self.depth = QtWidgets.QDoubleSpinBox()
        self.depth.setRange(0.2, 2)
        self.depth.setSingleStep(0.1)
        self.depth.setSuffix(" mm")
        self.depth.setToolTip("How far the letters stick out or cut in (0.2-2 mm).")
        form.addRow("Depth", self.depth)
        ed.addLayout(form)

        self.message = QtWidgets.QLabel(wordWrap=True)
        ed.addWidget(self.message)
        self.b_delete = QtWidgets.QPushButton("Delete this text")
        ed.addWidget(self.b_delete)
        lay.addWidget(self.editor)


class TextController(QtCore.QObject):
    def __init__(self, window, to_pv, colors):
        super().__init__(window)
        self.w, self.to_pv, self.colors = window, to_pv, colors
        self.items = []
        self.index = -1
        self.panel = TextPanel()
        self._surfaces = {}        # role -> (cast mesh, Surface of it)
        self._looks = {}           # (id(item), role) -> (label key, Look or None, error)
        self._cuts = {}            # role -> (cast mesh, LiveCut of it)
        self._drawn = {}           # actor name -> what it currently shows
        self._merged = {}          # role -> (merge key, mesh or None, {item index: messages})
        self._job = None           # (role, merge key, future) while a merge runs
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="text")
        self._drag = None          # (item, role, (u, v) of the held spot) while dragging
        self._held_at = None       # (role, point, normal) where the mouse last met the cast
        self._mouse = None         # where the mouse is while dragging, in view pixels
        self._grab_x = None        # where it was when the text was picked up
        self._turn_timer = QtCore.QTimer(self)
        self._turn_timer.setInterval(30)
        self._turn_timer.timeout.connect(self._turn_tick)
        self._turn_clock = QtCore.QElapsedTimer()
        self._click = False        # a placing click is in progress
        self._away = None          # where a click that hit no text started
        self._move_to = None       # latest mouse position of a drag, not handled yet
        self._filling = False
        self._scan_points = {}
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._tick)
        self._quiet = QtCore.QElapsedTimer()
        self._quiet.start()

        p = self.panel
        p.b_add.clicked.connect(self.add)
        p.b_delete.clicked.connect(self.delete)
        p.list.currentRowChanged.connect(self._select)
        p.text_edit.textChanged.connect(lambda s: self._set("text", s))
        p.raised.toggled.connect(lambda on: on and self._set("style", "raised"))
        p.engraved.toggled.connect(lambda on: on and self._set("style", "engraved"))
        p.size.valueChanged.connect(lambda v: self._set("size", float(v)))
        p.depth.valueChanged.connect(lambda v: self._set("depth", float(v)))
        p.angle.valueChanged.connect(self._set_angle)
        for key, b in p.casts.items():
            b.clicked.connect(lambda _=False, k=key: self.set_cast(k))
        p.move_who.currentIndexChanged.connect(lambda _: self._fill())
        for key, b in p.spots.items():
            b.clicked.connect(lambda _=False, k=key: self.spot(k))
        for (du, dv), b in p.arrows.items():
            b.clicked.connect(lambda _=False, u=du, v=dv: self.nudge(u, v))
        self._fill()

    # ---- what there is
    def selected(self):
        return self.items[self.index] if 0 <= self.index < len(self.items) else None

    def surface(self, role):
        cast = self.w.cast_local[role]
        kept = self._surfaces.get(role)
        if kept is None or kept[0] is not cast:
            kept = self._surfaces[role] = (cast, tx.Surface(cast, *self._drains(role)))
        return kept[1]

    def _drains(self, role):
        report = self.w.reports.get(role, {})
        return report.get("drain_at", []), report.get("drain_mm", 4.0)

    def _problem(self, it, role, place):
        """The TextError that putting `it` at `place` would give, or None if it's fine there.
        A fine place is remembered, so drawing it next doesn't work it out again."""
        lab = tx.Label(it.text, it.style, it.size, it.depth, place.anchor.copy(), place.angle)
        try:
            look = tx.place_letters(self.surface(role), lab, role, self._hollow(role))
        except tx.TextError as e:
            return e
        self._looks[(id(it), role)] = (self._look_key(lab, role), look, "")
        return None

    def _keep_above(self, it):
        """A text that now hangs under the cast (it got bigger, say) slides up until it doesn't."""
        for role, place in it.places.items():
            if role not in self.w.cast_local or not isinstance(
                    self._problem(it, role, place), tx.UnderCast):
                continue
            up = -1 if role == "upper" else 1         # away from the base, as the reader sees it
            for k in range(1, 31):
                moved = Place(tx.nudge(self.surface(role), place.anchor, role, 0, up * k * 0.5),
                              place.angle)
                if self._problem(it, role, moved) is None:
                    place.anchor = moved.anchor
                    break

    def _hollow(self, role):
        return bool(self.w.reports.get(role, {}).get("hollow"))

    def _targets(self, it):
        """The copies of `it` that the position controls act on."""
        who = self.panel.move_who.currentData()
        if len(it.places) == 2 and who in ROLES:
            return [who]
        return [r for r in it.places if r in self.w.cast_local]

    # ---- editing
    def add(self):
        roles = [r for r in ROLES if r in self.w.cast_local]
        if not roles:
            return
        it = TextItem()
        role = roles[0]
        place = self._first_spot(role, it)
        it.places[role] = place
        self._keep_above(it)
        self.items.append(it)
        self.index = len(self.items) - 1
        self._reset_move_who()
        self._changed()
        self.panel.text_edit.setFocus()
        self.panel.text_edit.selectAll()

    def _first_spot(self, role, it):
        s = self.surface(role)
        for spot in ("front", "right", "left", "back"):
            try:
                return Place(tx.quick_spot(s, spot, role, size=it.size))
            except tx.TextError:
                continue
        V = np.asarray(s.mesh.vertices)
        return Place(V[np.argmax(V @ tx.front_direction(s))].copy())

    def delete(self):
        if self.selected() is None:
            return
        del self.items[self.index]
        self.index = min(self.index, len(self.items) - 1)
        self._looks.clear()
        self._reset_move_who()
        self._changed()

    def clear(self):
        self.items, self.index = [], -1
        self.panel.text_edit.clear()
        self.panel.message.clear()
        self._looks.clear()
        self._cuts.clear()
        self._merged.clear()
        self._surfaces.clear()
        self._scan_points.clear()
        self._drag = self._mouse = self._grab_x = None
        self._turn_timer.stop()
        self.panel.b_place.setChecked(False)
        self._fill()

    def _select(self, row):
        if self._filling or row == self.index:
            return
        self.index = row
        self._reset_move_who()
        self._fill()
        self.refresh_view()

    def deselect(self):
        """Put the text down: no frame, no settings open. The text itself stays."""
        self.index = -1
        self._fill()
        self.refresh_view()

    def _reset_move_who(self):
        box = self.panel.move_who
        box.blockSignals(True)
        box.setCurrentIndex(0)
        box.blockSignals(False)

    def _set(self, name, value):
        it = self.selected()
        if self._filling or it is None or getattr(it, name) == value:
            return
        setattr(it, name, value)
        if name in ("text", "size"):
            self._keep_above(it)
        self._changed()

    def _set_angle(self, value):
        it = self.selected()
        if self._filling or it is None:
            return
        refused = None
        for role in self._targets(it):
            place = it.places[role]
            turned = Place(place.anchor, float(value))
            problem = self._problem(it, role, turned)
            if problem and self._problem(it, role, place) is None:
                refused = problem
            else:
                place.angle = float(value)
        self._changed()
        if refused:
            self._say([], [str(refused)])

    def set_cast(self, key):
        it = self.selected()
        if it is None:
            return
        have = [r for r in ROLES if r in self.w.cast_local]
        want = have if key == "both" else [key] if key in have else []
        if not want:
            return
        old = dict(it.places)
        it.places = {}
        for role in want:
            if role in old:
                it.places[role] = old[role]
            elif old:
                src = next(iter(old))
                it.places[role] = Place(self._matching(src, old[src].anchor, role, it),
                                        old[src].angle)
            else:
                it.places[role] = self._first_spot(role, it)
        self._keep_above(it)
        self._reset_move_who()
        self._changed()

    def _matching(self, src, anchor, dst, it):
        """The spot on cast `dst` that corresponds to `anchor` on cast `src`: the same side
        of the arch, at the same height above the base."""
        s, d = self.surface(src), self.surface(dst)
        a, b = np.asarray(s.mesh.vertices), np.asarray(d.mesh.vertices)
        ca, cb = (a.min(0) + a.max(0)) / 2, (b.min(0) + b.max(0)) / 2
        out = anchor[:2] - ca[:2]
        out = out / max(np.linalg.norm(out), 1e-9)
        if src != dst:
            out[1] = -out[1]                 # the upper's frame is flipped about x
        z = d.zmin + (anchor[2] - s.zmin)
        far = float(np.linalg.norm(b.max(0) - b.min(0)))
        start = np.array([cb[0], cb[1], z])
        h = d.hit(start + np.r_[out, 0] * far, start - np.r_[out, 0] * far)
        return h if h is not None else self._first_spot(dst, it).anchor

    def set_move_who(self, key):
        box = self.panel.move_who
        box.setCurrentIndex(box.findData(key))

    def spot(self, key):
        it = self.selected()
        if it is None:
            return
        problem = ""
        for role in self._targets(it):
            try:
                it.places[role].anchor = tx.quick_spot(self.surface(role), key, role,
                                                       size=it.size)
            except tx.TextError as e:
                problem = str(e)
        self._keep_above(it)
        self._changed()
        if problem:
            self._say([], [problem])

    def nudge(self, du, dv):
        it = self.selected()
        if it is None:
            return
        refused = None
        for role in self._targets(it):
            p = it.places[role]
            moved = Place(tx.nudge(self.surface(role), p.anchor, role, du * NUDGE_MM, dv * NUDGE_MM),
                          p.angle)
            problem = self._problem(it, role, moved)
            if problem and self._problem(it, role, p) is None:
                refused = problem
            else:
                p.anchor = moved.anchor
        self._changed()
        if refused:
            self._say([], [str(refused)])

    # ---- keeping panel and 3D view in step
    def _changed(self):
        self._quiet.restart()
        self._fill()
        self.refresh_view()
        self._timer.start()

    def _fill(self):
        """Show the current texts and the selected one's settings in the panel."""
        p = self.panel
        self._filling = True
        try:
            p.list.clear()
            for it in self.items:
                p.list.addItem(f"{it.text.strip() or '(empty)'}   ·   {it.cast}")
            p.list.setVisible(bool(self.items))
            p.list.setCurrentRow(self.index)
            it = self.selected()
            p.editor.setVisible(it is not None)
            if it is None:
                return
            if p.text_edit.text() != it.text:
                p.text_edit.setText(it.text)
            have = [r for r in ROLES if r in self.w.cast_local]
            for key, b in p.casts.items():
                b.setEnabled(len(have) == 2 or key in have)
            if it.cast in p.casts:
                p.casts[it.cast].setChecked(True)
            p.move_who.setVisible(it.cast == "both")
            targets = self._targets(it) or list(it.places)
            if targets:
                p.angle.setValue(int(round(it.places[targets[0]].angle)))
            (p.raised if it.style == "raised" else p.engraved).setChecked(True)
            p.size.setValue(it.size)
            p.depth.setValue(it.depth)
        finally:
            self._filling = False
        self._describe()

    def _describe(self):
        """Errors (red) and warnings (amber) for the selected text."""
        it = self.selected()
        if it is None:
            return
        errors, warnings = [], []
        for role in it.places:
            if role not in self.w.cast_local or self._drag:
                continue
            _, _, error = self._look(it, role)
            if error:
                errors.append(error)
                continue
            done = self._merged.get(role)
            if done and done[0] == self._merge_key(role):
                for kind, message in done[2].get(self.index, []):
                    (errors if kind == "error" else warnings).append(message)
            drains = self.w.reports.get(role, {}).get("drain_at", [])
            try:
                warnings += tx.check_label(self.surface(role), it.label(role), role,
                                           scan_points=self._scan(role), drains=drains,
                                           drain_mm=self._drains(role)[1])
            except tx.TextError as e:
                errors.append(str(e))
        self._say(warnings, errors)

    def _say(self, warnings, errors):
        lines = [f"<span style='color:#ff6b6b'>✖ {m}</span>" for m in dict.fromkeys(errors)]
        lines += [f"<span style='color:#f5a524'>⚠ {m}</span>" for m in dict.fromkeys(warnings)]
        self.panel.message.setText("<br>".join(lines))
        self.panel.message.setVisible(bool(lines))

    def _scan(self, role):
        if role not in self._scan_points:
            job = self.w.jobs().get(role)
            self._scan_points[role] = None if job is None else np.asarray(job.vertices)
        return self._scan_points[role]

    def casts_changed(self):
        """New casts were generated: put every text back onto the new surface."""
        self._surfaces.clear()
        self._looks.clear()
        self._cuts.clear()
        self._merged.clear()
        for it in self.items:
            for role, place in it.places.items():
                if role in self.w.cast_local:
                    place.anchor = self.surface(role).closest(place.anchor)
        self._changed()

    def refresh_enabled(self):
        ok = bool(self.w.cast_local) and self.w._thread is None
        self.panel.b_add.setEnabled(ok)
        self.panel.editor.setEnabled(ok)

    # ---- what the 3D view shows
    def _look_key(self, lab, role):
        return (lab.text, lab.style, lab.size, lab.depth, lab.angle, lab.anchor.tobytes(),
                id(self.w.cast_local[role]))

    def _look(self, it, role):
        """(key, Look or None, error) for the copy of `it` on `role`, worked out once per change."""
        lab = it.label(role)
        key = self._look_key(lab, role)
        kept = self._looks.get((id(it), role))
        if kept is None or kept[0] != key:
            try:
                kept = (key, tx.place_letters(self.surface(role), lab, role, self._hollow(role)), "")
            except tx.TextError as e:
                kept = (key, None, str(e))
            self._looks[(id(it), role)] = kept
        return kept

    def _cut(self, role):
        cast = self.w.cast_local[role]
        kept = self._cuts.get(role)
        if kept is None or kept[0] is not cast:
            kept = self._cuts[role] = (cast, tx.LiveCut(cast))
        return kept[1]

    def _add(self, name, poly, role, color, **kw):
        actor = self.w.plotter.add_mesh(poly, color=color, name=name, reset_camera=False,
                                        render=False, **kw)
        if role == "upper":                      # upper casts are shown flipped into the bite
            actor.user_matrix = core.rot180x()
        return actor

    def _add_surface(self, name, part, role):
        """A piece of the cast, with the normals it had in the whole cast, so no seam shows."""
        P, N, F = part
        poly = pv.PolyData(P, np.hstack([np.full((len(F), 1), 3), F]).ravel())
        poly.point_data["Normals"] = N
        poly.point_data.active_normals_name = "Normals"
        actor = self._add(name, poly, role, self.colors[role], smooth_shading=False, **MATERIAL)
        actor.prop.interpolation = "Phong"

    def view_cleared(self):
        """The window has emptied the 3D view; nothing of ours is in it any more."""
        self._drawn = {}

    def refresh_view(self):
        """Bring the 3D view up to date with the texts. Only what changed is redrawn."""
        pl = self.w.plotter
        visible = {"upper": self.w.show_upper.isChecked(), "lower": self.w.show_lower.isChecked()}
        wanted = {}
        chosen = self.selected()
        for role in ROLES:
            if role not in self.w.cast_local or not visible[role]:
                continue
            engraved = []
            for n, it in enumerate(self.items):
                if role not in it.places:
                    continue
                key, look, _ = self._look(it, role)
                if look is None:
                    continue
                name = f"text-{n}-{role}"
                wanted[name] = key
                if self._drawn.get(name) != key:
                    self._add(name, self.to_pv(tx.letters_of(look)), role, self.colors[role],
                              smooth_shading=True, split_sharp_edges=True, **MATERIAL)
                if it.style == "engraved":
                    engraved.append((key, look))
                if it is chosen:
                    name = f"text-frame-{role}"
                    wanted[name] = key
                    if self._drawn.get(name) != key:
                        self._add(name, pv.lines_from_points(tx.frame_of(look)), role, FRAME,
                                  line_width=2, lighting=False)
            model = f"model-{role}"
            if engraved:
                name, key = f"textcut-{role}", tuple(k for k, _ in engraved)
                wanted[name] = key
                if self._drawn.get(name) != key:
                    rest, patch = self._cut(role).update([look for _, look in engraved])
                    if self._drawn.get(model) is not rest:
                        self._add_surface(model, rest, role)
                        self._drawn[model] = rest
                    self._add_surface(name, patch, role)
            elif self._drawn.pop(model, None) is not None:
                self.w.show_cast(role)           # the last engraving went: the plain cast again
        for name in [n for n in self._drawn if n.startswith("text") and n not in wanted]:
            pl.remove_actor(name, render=False)
            del self._drawn[name]
        self._drawn.update(wanted)
        pl.render()

    # ---- merging in the background
    def _merge_key(self, role):
        parts = []
        for n, it in enumerate(self.items):
            if role in it.places:     # the position is part of the key: results are filed by it
                p = it.places[role]
                parts.append((n, it.text, it.style, it.size, it.depth, p.angle, p.anchor.tobytes()))
        return (id(self.w.cast_local.get(role)), tuple(parts))

    def merged_cast(self, role):
        """The cast with its text merged in, if that is ready. Used for the export only."""
        done = self._merged.get(role)
        if done and done[1] is not None and done[0] == self._merge_key(role):
            return done[1]
        return self.w.cast_local[role]

    def _pending(self):
        for role in ROLES:
            if role not in self.w.cast_local:
                continue
            key = self._merge_key(role)
            done = self._merged.get(role)
            if key[1] and (done is None or done[0] != key):
                return role, key
        return None

    def _start(self, role, key):
        cast = self.w.cast_local[role]
        labels = [(n, it.label(role)) for n, it in enumerate(self.items) if role in it.places]
        hollow = self._hollow(role)
        drains = self._drains(role)

        def work():
            surface = tx.Surface(cast, *drains)  # its own: the window's one is in use
            out, said = cast, {}
            for n, lab in labels:
                try:
                    out, notes = tx.apply_labels(out, surface, [lab], role, hollow)
                except tx.TextError as e:
                    said[n] = [("error", str(e))]
                except Exception as e:  # noqa: BLE001 - shown to the user, never a crash
                    said[n] = [("error", f"This text couldn't be made here ({e}).")]
                else:
                    said[n] = [("warning", m) for m in notes[0]]
            return (None if out is cast else out), said

        self._job = (role, key, self._pool.submit(work))

    def _collect(self):
        role, key, future = self._job
        self._job = None
        mesh, said = future.result()
        if role in self.w.cast_local and key == self._merge_key(role):
            self._merged[role] = (key, mesh, said)      # only keep a result that is still current
            self._describe()

    def _tick(self):
        if self._job is not None:
            if self._job[2].done():
                self._collect()
            return
        if self._drag or self._quiet.elapsed() < 450:
            return
        todo = self._pending()
        if todo is None:
            self._timer.stop()
        else:
            self._start(*todo)

    def wait(self):
        """Finish all merging now (export, tests)."""
        while True:
            if self._job is not None:
                self._job[2].result()
                self._collect()
            todo = self._pending()
            if todo is None:
                return
            self._start(*todo)

    def for_export(self):
        """(role -> cast with its text, list of problems). Waits for merging to finish."""
        self.wait()
        out, problems = {}, []
        for role in self.w.cast_local:
            out[role] = self.merged_cast(role)
            done = self._merged.get(role)
            if not done or done[0] != self._merge_key(role):
                continue
            for n, messages in done[2].items():
                problems += [f"“{self.items[n].text}” on the {role} cast: {m}"
                             for kind, m in messages if kind == "error"]
        return out, problems

    # ---- mouse: rays come in the 3D view's frame (bite position)
    def _cast_hit(self, start, end, roles=ROLES):
        """(role, point in that cast's frame) where the ray first meets a visible cast."""
        best = None
        visible = {"upper": self.w.show_upper.isChecked(), "lower": self.w.show_lower.isChecked()}
        for role in roles:
            if role not in self.w.cast_local or not visible[role]:
                continue
            a, b = np.asarray(start, float), np.asarray(end, float)
            if role == "upper":
                R = core.rot180x()[:3, :3]
                a, b = R @ a, R @ b
            h = self.surface(role).hit(a, b)
            if h is not None:
                d = np.linalg.norm(h - a)
                if best is None or d < best[0]:
                    best = (d, role, h)
        return (best[1], best[2]) if best else None

    def press(self, start, end):
        """A left click along the ray start -> end. True if the text took it."""
        if not self.items or self.w._thread is not None:
            return False
        found = self._cast_hit(start, end)
        if found is None:
            return False
        role, point = found
        it = self.selected()
        if self.panel.b_place.isChecked() and it is not None:
            self._click = True
            angle = (it.places.get(role) or next(iter(it.places.values()))).angle
            problem = self._problem(it, role, Place(point, angle))
            if problem:                  # stay in placing mode, so the next click can be better
                self._say([], [str(problem)])
                return True
            self.panel.b_place.setChecked(False)
            if len(it.places) == 2:
                targets = self._targets(it)
                other = [r for r in targets if r != role]
                it.places[role].anchor = point
                for r in other if len(targets) == 2 else []:
                    match = Place(self._matching(role, point, r, it), it.places[r].angle)
                    if self._problem(it, r, match) is None:
                        it.places[r] = match
            else:
                angle = next(iter(it.places.values())).angle if it.places else 0.0
                it.places = {role: Place(point, angle)}
            self._changed()
            return True
        best = None
        for n, other in enumerate(self.items):
            if role not in other.places:
                continue
            _, look, _ = self._look(other, role)
            near = (np.min(np.linalg.norm(look.wrap.points - point, axis=1))
                    if look is not None else np.linalg.norm(other.places[role].anchor - point))
            if near < max(1.2, 0.35 * other.size) and (best is None or near < best[0]):
                best = (near, n)
        if best is None:
            return False
        self.index = best[1]
        it = self.selected()
        self._reset_move_who()
        if len(it.places) == 2:
            box = self.panel.move_who
            box.blockSignals(True)
            box.setCurrentIndex(box.findData(role))
            box.blockSignals(False)
        _, look, _ = self._look(it, role)
        held = (0.0, 0.0)                    # which spot of the text the mouse has hold of
        if look is not None:
            u, v, _ = look.wrap.to_uvw(point[None])
            held = (float(u[0]), float(v[0]))
        self._drag = (it, role, held)
        self._held_at = (role, point, self.surface(role).normal(point))
        self._mouse = self._grab_x = None
        self._turn_clock.start()
        self._turn_timer.start()
        self._fill()
        self.refresh_view()
        return True

    def drag(self, start, end):
        if self._drag is None:
            return
        it, role, held = self._drag
        single = len(it.places) == 1
        found = self._cast_hit(start, end, ROLES if single else (role,))
        if found is None:
            point = self._below(start, end, role)
            if point is None:
                return
            new_role = role
        else:
            new_role, point = found
        s = self.surface(new_role)
        zone = s.zone(point)
        if zone != tx.OUTSIDE:
            self._say([], [str(tx.UnderCast() if zone == tx.UNDER else tx.InsideHollow())])
            return
        self._held_at = (new_role, point, s.normal(point))
        anchor = tx.anchor_for(s, point, new_role, *held)
        place, problem = self._fit_above(it, new_role, Place(anchor, it.places[role].angle))
        if problem:                 # it can't go there: stay at the last spot where it could
            self._say([], [str(problem)])
            return
        self._say([], [])
        if new_role != role:                          # dragged across to the other cast
            del it.places[role]
            self._drag = (it, new_role, held)
        it.places[new_role] = place
        self._quiet.restart()
        self.refresh_view()

    def _below(self, start, end, role):
        """Where the mouse counts as being when it has slipped below the cast: straight up
        from it, on the bottom of the wall it was last over."""
        if self._held_at is None or self._held_at[0] != role:
            return None
        _, last, n = self._held_at
        a, b = np.asarray(start, float), np.asarray(end, float)
        if role == "upper":
            R = core.rot180x()[:3, :3]
            a, b = R @ a, R @ b
        facing = np.dot(b - a, n)
        if abs(facing) <= 1e-6 * np.linalg.norm(b - a):
            return None
        p = a + (b - a) * np.dot(last - a, n) / facing
        s = self.surface(role)
        if p[2] > s.zmin + 1.0 or np.linalg.norm((p - last)[:2]) > 15:
            return None                      # off the side or over the top: not this
        p[2] = s.zmin + 0.5
        return s.closest(p)

    def _fit_above(self, it, role, place):
        """(place, problem): `place` itself, or slid up just enough to clear the bottom."""
        problem = self._problem(it, role, place)
        s = self.surface(role)
        up = -1 if role == "upper" else 1
        for _ in range(4):
            if isinstance(problem, tx.UnderCast):
                lift = max(problem.short + 0.15, 0.5)
            elif isinstance(problem, tx.OffEdge) and place.anchor[2] < s.zmin + it.size:
                lift = 1.5
            else:
                break
            place = Place(tx.nudge(s, place.anchor, role, 0, up * lift), place.angle)
            problem = self._problem(it, role, place)
        return place, problem

    def _view_width(self):
        return self.w.plotter.interactor.width()

    def _turn_tick(self):
        dt = min(0.1, self._turn_clock.restart() / 1000)
        self.turn(dt)

    def turn(self, dt):
        """While a text is held near the left or right edge of the view, swing the camera
        round the cast so more of the wall comes into sight, and bring the text along."""
        if self._drag is None or self._mouse is None or self._grab_x is None:
            return
        speed = turn_speed(self._mouse.x(), self._grab_x, self._view_width())
        if not speed:
            return
        pl = self.w.plotter
        cam = pl.camera
        role = self._drag[1]
        V = np.asarray(self.surface(role).mesh.bounds, float)
        centre = V.mean(axis=0)
        if role == "upper":
            centre = core.rot180x()[:3, :3] @ centre
        pos, focal, up = (np.array(x, float) for x in (cam.position, cam.focal_point, cam.up))
        look = (focal - pos) / np.linalg.norm(focal - pos)
        axis = np.array([0.0, 0.0, 1.0]) if abs(look[2]) < 0.9 else up / np.linalg.norm(up)
        sign = 1 if np.dot(np.cross(axis, pos - centre), np.cross(look, up)) >= 0 else -1
        a = np.radians(speed * dt) * sign
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
        cam.position = tuple(centre + R @ (pos - centre))
        cam.focal_point = tuple(centre + R @ (focal - centre))
        cam.up = tuple(R @ up)
        pl.renderer.ResetCameraClippingRange()
        self._drag_to_mouse()
        pl.render()

    def _drag_to_mouse(self):
        """Move the held text to the cast under the mouse. While the view is turning the mouse
        is often out over the background, so then look inwards from it for the wall."""
        pos = self._mouse
        ray = self._ray(pos)
        width = self._view_width()
        speed = turn_speed(pos.x(), self._grab_x, width) if self._grab_x is not None else 0
        if speed:
            role = self._drag[1]
            step = width * (-0.03 if speed > 0 else 0.03)
            x = min(max(pos.x(), 0.0), width - 1.0)
            for _ in range(20):
                probe = self._ray(QtCore.QPointF(x, pos.y()))
                hit = self._cast_hit(*probe, (role,))
                if hit is not None and self.surface(role).zone(hit[1]) == tx.OUTSIDE:
                    # x is the cast's outline, where the wall is seen side-on. Carry the text
                    # half way in from there, where it can be read while the cast turns.
                    ray = probe
                    middle = self._screen_x(role)
                    inset = self._ray(QtCore.QPointF((x + middle) / 2, pos.y()))
                    if self._cast_hit(*inset, (role,)) is not None:
                        ray = inset
                    break
                x += step
        self.drag(*ray)

    def _screen_x(self, role):
        """Where the middle of this cast is across the view, in view pixels."""
        c = np.asarray(self.surface(role).mesh.bounds, float).mean(axis=0)
        if role == "upper":
            c = core.rot180x()[:3, :3] @ c
        ren = self.w.plotter.renderer
        ren.SetWorldPoint(*c, 1.0)
        ren.WorldToDisplay()
        return ren.GetDisplayPoint()[0] / self.w.plotter.interactor.devicePixelRatioF()

    def release(self):
        self._click = False
        self._turn_timer.stop()
        self._mouse = self._grab_x = None
        if self._drag is not None:
            self._drag = None
            self._changed()

    def _follow(self):
        """Move the dragged text to the newest mouse position. Positions that arrived while
        the last one was being drawn are skipped, so the text never lags behind the mouse."""
        if self._move_to is not None:
            self._mouse, self._move_to = self._move_to, None
            if self._drag is not None:
                self._drag_to_mouse()

    def _ray(self, pos):
        widget = self.w.plotter.interactor
        ratio = widget.devicePixelRatioF()
        x, y = pos.x() * ratio, (widget.height() - pos.y() - 1) * ratio
        ren = self.w.plotter.renderer
        ends = []
        for z in (0.0, 1.0):
            ren.SetDisplayPoint(x, y, z)
            ren.DisplayToWorld()
            q = np.array(ren.GetWorldPoint())
            ends.append(q[:3] / q[3])
        return ends

    def eventFilter(self, obj, event):
        kind = event.type()
        E = QtCore.QEvent.Type
        if kind in (E.MouseButtonPress, E.MouseButtonDblClick):
            if (event.button() == QtCore.Qt.LeftButton and self.items
                    and event.modifiers() == QtCore.Qt.NoModifier):
                taken = self.press(*self._ray(event.position()))
                if taken and self._drag is not None:
                    self._grab_x = event.position().x()
                self._away = None if taken else event.position()
                return taken
        elif kind == E.MouseMove:
            if self._drag is not None:
                if self._move_to is None:
                    QtCore.QTimer.singleShot(0, self._follow)
                self._move_to = QtCore.QPointF(event.position())
                return True
            if self._click:
                return True
        elif kind == E.MouseButtonRelease and event.button() == QtCore.Qt.LeftButton:
            if self._drag is not None or self._click:
                self._follow()
                self.release()
                return True
            away, self._away = self._away, None
            if (away is not None and self.index >= 0
                    and (event.position() - away).manhattanLength() < 4):
                self.deselect()          # a click beside the texts, not a drag of the camera
        return False
