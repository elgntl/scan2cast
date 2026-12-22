"""
Scan2Cast - turn upper and/or lower intraoral scans into printable casts (bite registration kept).

Install (Python 3.12 recommended):
    pip install -r requirements.txt

Run:
    python scan2cast.py
"""
import functools
import html
import io
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from PySide6 import QtCore, QtGui, QtWidgets

APP_NAME = "Scan2Cast"
SCAN_COLORS = {"upper": "#cfdcea", "lower": "#e6d9c0"}
CAST_COLORS = {"upper": "#dbe8f5", "lower": "#f4ecd8"}
OTHER = {"upper": "lower", "lower": "upper"}

C_BG, C_CARD, C_LINE = "#151a23", "#1f2633", "#2c3647"
C_TEXT, C_MUTED = "#e6ebf2", "#97a3b6"
C_ACCENT, C_OK, C_BAD, C_WARN = "#3d8bfd", "#3ecf8e", "#ff6b6b", "#f5a524"

STYLE = f"""
QMainWindow, QWidget#side {{ background: {C_BG}; }}
QWidget {{ color: {C_TEXT}; font-size: 10pt; }}
QScrollArea {{ border: none; background: {C_BG}; }}
QFrame#card {{ background: {C_CARD}; border: 1px solid {C_LINE}; border-radius: 10px; }}
QLabel#title {{ font-size: 17pt; font-weight: 700; }}
QLabel#subtitle, QLabel#hint {{ color: {C_MUTED}; font-size: 9pt; }}
QLabel#step {{ font-weight: 700; font-size: 11pt; }}
QLabel#stepnum {{ background: {C_ACCENT}; color: white; border-radius: 11px;
                  min-width: 22px; max-width: 22px; min-height: 22px; max-height: 22px;
                  qproperty-alignment: AlignCenter; font-weight: 700; }}
QPushButton {{ background: #2b3446; border: 1px solid {C_LINE}; border-radius: 7px;
               padding: 7px 10px; }}
QPushButton:hover {{ background: #35405a; }}
QPushButton:pressed {{ background: #232b3a; }}
QPushButton:disabled {{ color: #5d6878; }}
QPushButton#primary {{ background: {C_ACCENT}; border: none; color: white;
                       font-weight: 700; font-size: 11pt; padding: 10px; }}
QPushButton#primary:hover {{ background: #5a9dff; }}
QPushButton#primary:disabled {{ background: #2b4a75; color: #9bb4d6; }}
QPushButton#help {{ border-radius: 14px; min-width: 28px; max-width: 28px;
                    min-height: 28px; max-height: 28px; padding: 0; font-weight: 700; }}
QDoubleSpinBox {{ min-width: 90px; min-height: 26px; }}
QCheckBox, QRadioButton {{ spacing: 8px; }}
QLineEdit {{ background: #11151c; border: 1px solid {C_LINE}; border-radius: 6px; padding: 6px; }}
QListWidget {{ background: #11151c; border: 1px solid {C_LINE}; border-radius: 6px; }}
QListWidget::item {{ padding: 4px; }}
QListWidget::item:selected {{ background: {C_ACCENT}; color: white; }}
QPushButton:checked {{ background: {C_ACCENT}; color: white; }}
QScrollBar:vertical {{ background: {C_BG}; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {C_LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QDialog, QMessageBox, QProgressDialog {{ background: {C_CARD}; }}
QToolTip {{ background: #0f131a; color: {C_TEXT}; border: 1px solid {C_LINE}; padding: 6px; }}
QFrame#view {{ border: 1px solid {C_LINE}; border-radius: 10px; background: {C_BG}; }}
QProgressDialog QLabel {{ min-width: 320px; }}
QProgressBar {{ border: 1px solid {C_LINE}; border-radius: 6px; background: #151a23;
                text-align: center; height: 20px; }}
QProgressBar::chunk {{ background: {C_ACCENT}; border-radius: 5px; }}
*[coach="true"], QPushButton[coach="true"], QPushButton#primary[coach="true"],
QPushButton#help[coach="true"], QFrame#card[coach="true"], QFrame#view[coach="true"],
QDoubleSpinBox[coach="true"], QCheckBox[coach="true"] {{ border: 2px solid {C_WARN}; border-radius: 8px; }}
QDialog#coach {{ background: {C_CARD}; border: 2px solid {C_WARN}; border-radius: 10px; }}
"""


# ---------------------------------------------------------------- start-up splash

def make_splash():
    """A small 'Starting…' card, shown while the 3D and geometry libraries load."""
    w, h = 420, 200
    pix = QtGui.QPixmap(w, h)
    pix.fill(QtGui.QColor(C_CARD))
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(QtGui.QColor(C_LINE))
    p.drawRect(0, 0, w - 1, h - 1)
    p.fillRect(0, 0, w, 5, QtGui.QColor(C_ACCENT))
    font = QtGui.QFont()
    font.setPointSize(24)
    font.setBold(True)
    p.setFont(font)
    p.setPen(QtGui.QColor(C_TEXT))
    p.drawText(QtCore.QRect(0, 45, w, 50), QtCore.Qt.AlignCenter, APP_NAME)
    font.setPointSize(10)
    font.setBold(False)
    p.setFont(font)
    p.setPen(QtGui.QColor(C_MUTED))
    p.drawText(QtCore.QRect(0, 95, w, 30), QtCore.Qt.AlignCenter,
               "Intraoral scans to printable casts")
    p.end()
    splash = QtWidgets.QSplashScreen(pix)
    splash.showMessage("Starting…", QtCore.Qt.AlignBottom | QtCore.Qt.AlignHCenter,
                       QtGui.QColor(C_MUTED))
    splash.show()
    QtWidgets.QApplication.processEvents()
    return splash


SPLASH = None
if __name__ == "__main__":
    # Show something at once: the libraries imported below take a few seconds to load.
    _qapp = QtWidgets.QApplication(sys.argv)
    SPLASH = make_splash()

# Imported first on purpose: it tells the numeric libraries to use every CPU thread,
# which only works before numpy is loaded.
import scan2cast_core as core  # noqa: E402

import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
import trimesh  # noqa: E402
from pyvistaqt import QtInteractor  # noqa: E402

import scan2cast_batch_ui as batch_ui  # noqa: E402
import scan2cast_text_ui as text_ui  # noqa: E402


# ---------------------------------------------------------------- helpers

def apply_theme(app):
    """Dark Fusion theme, so native parts (popups, spin boxes, checkboxes) match the style sheet."""
    app.setStyle("Fusion")
    P = QtGui.QPalette
    pal = P()
    for role, color in ((P.Window, C_CARD), (P.WindowText, C_TEXT), (P.Base, "#11151c"),
                        (P.AlternateBase, C_CARD), (P.Text, C_TEXT), (P.Button, "#2b3446"),
                        (P.ButtonText, C_TEXT), (P.Highlight, C_ACCENT),
                        (P.HighlightedText, "#ffffff"), (P.ToolTipBase, "#0f131a"),
                        (P.ToolTipText, C_TEXT), (P.PlaceholderText, C_MUTED), (P.Link, C_ACCENT)):
        pal.setColor(role, QtGui.QColor(color))
    for role in (P.WindowText, P.Text, P.ButtonText):
        pal.setColor(P.Disabled, role, QtGui.QColor("#5d6878"))
    app.setPalette(pal)


def to_pv(m):
    faces = np.hstack([np.full((len(m.faces), 1), 3), m.faces]).ravel()
    return pv.PolyData(np.asarray(m.vertices, dtype=float), faces)


def open_edges_pv(m):
    """Open (non-watertight) edges as a line set, to show the user where a cast leaks."""
    idx = trimesh.grouping.group_rows(m.edges_sorted, require_count=1)
    if len(idx) == 0:
        return None
    e = m.edges_sorted[idx]
    lines = np.hstack([np.full((len(e), 1), 2), e]).ravel()
    return pv.PolyData(np.asarray(m.vertices, dtype=float), lines=lines)


def guard(fn):
    """Show errors from a button handler in a message box instead of crashing."""
    @functools.wraps(fn)
    def wrapper(self, *args):
        try:
            fn(self)
        except Exception as e:  # noqa: BLE001 - every error goes to the user
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(self, "Error", str(e))
    return wrapper


def write_group(files):
    """Write several files as one set: all of them, or none. files: path -> bytes.
    If one fails, a file this call made is removed again and a file it replaced is put back."""
    before, touched = {}, []
    try:
        for path, data in files.items():
            path = os.fspath(path)
            before[path] = None
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    before[path] = f.read()
            with open(path, "wb") as f:
                touched.append(path)
                f.write(data)
    except BaseException:
        for path in touched:
            try:
                if before[path] is None:
                    os.remove(path)
                else:
                    with open(path, "wb") as f:
                        f.write(before[path])
            except OSError:
                pass
        raise


def use_all_threads_in_libraries(n=core.THREADS):
    """Give the 3D view (VTK) and Qt's own worker pool every CPU thread."""
    try:
        from vtkmodules.vtkCommonCore import vtkSMPTools
        vtkSMPTools.SetBackend("STDThread")    # VTK starts on its one-thread backend
        vtkSMPTools.Initialize(n)
    except Exception:  # noqa: BLE001 - older VTK without SMP tools: keep its default
        pass
    QtCore.QThreadPool.globalInstance().setMaxThreadCount(n)
    return n


def build_all(jobs, params, progress, should_stop=lambda: False, workers=None, caches=None,
              drain_gap_mm=core.DRAIN_GAP_MM):
    """Build every cast. jobs: role -> teeth-up scan. progress(percent, text).
    Arches are built at the same time on separate threads (workers=1: one after another).
    caches: optional role -> dict, kept between builds so finished steps are reused."""
    roles = list(jobs)
    n = len(roles)
    if workers is None:
        workers = min(n, core.THREADS)
    done = dict.fromkeys(roles, 0.0)
    lock = threading.Lock()
    shown = [-1]
    failed = threading.Event()

    def step(role, f, msg):
        if should_stop() or failed.is_set():
            raise core.Cancelled()
        with lock:
            done[role] = f
            pct = int(round(100 * sum(done.values()) / n))
            if pct < shown[0]:
                return
            shown[0] = pct
        progress(pct, f"{role.title()} arch: {msg}")

    def one(role):
        try:
            # base, trim, smooth[, wall, inside smoothing, drain holes, hole size]
            defaults = (0, 3.0, 0, 4.0)          # solid, 3 mm, no drain holes, 4 mm
            base, trim, smooth, wall, inner, holes, hole_mm = (*params, *defaults[len(params) - 3:])
            return core.make_cast(jobs[role], base, trim, smooth, wall, inner,
                                  progress=lambda f, msg: step(role, f, msg),
                                  drain_holes=holes, drain_mm=hole_mm, drain_gap_mm=drain_gap_mm,
                                  cache=None if caches is None else caches.setdefault(role, {}))
        except BaseException:
            failed.set()          # stop the other arch too
            raise

    if workers <= 1 or n <= 1:
        return {role: one(role) for role in roles}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cast") as pool:
        futures = {role: pool.submit(one, role) for role in roles}
        results, error = {}, None
        for role, future in futures.items():
            try:
                results[role] = future.result()
            except core.Cancelled:
                continue                 # one arch stopping because the other failed is not the cause
            except Exception as e:  # noqa: BLE001
                error = error or e
        if error is not None:
            raise error                  # the real error wins over a cancellation it caused
        if len(results) != n or should_stop():
            raise core.Cancelled()
        return results


class CastWorker(QtCore.QObject):
    progress = QtCore.Signal(int, str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(self, jobs, params, caches=None, gap=core.DRAIN_GAP_MM):
        super().__init__()
        self.gap = gap
        self.jobs, self.params, self.caches, self._stop = jobs, params, caches, False

    def stop(self):
        self._stop = True

    @QtCore.Slot()
    def run(self):
        try:
            result = build_all(self.jobs, self.params, self.progress.emit, lambda: self._stop,
                               caches=self.caches, drain_gap_mm=self.gap)
        except core.Cancelled:
            self.cancelled.emit()
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))
        else:
            self.done.emit(result)


# ---------------------------------------------------------------- tutorial

class Coach(QtWidgets.QDialog):
    """Step-by-step tour: highlights one control at a time and explains it."""

    def __init__(self, window, steps):
        super().__init__(window, QtCore.Qt.Tool | QtCore.Qt.FramelessWindowHint)
        self.setObjectName("coach")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.window_, self.steps, self.i, self.current = window, steps, 0, None
        self.setFixedWidth(340)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        self.counter = QtWidgets.QLabel(objectName="hint")
        self.title = QtWidgets.QLabel(objectName="step")
        self.body = QtWidgets.QLabel(wordWrap=True)
        self.body.setTextFormat(QtCore.Qt.RichText)
        row = QtWidgets.QHBoxLayout()
        self.skip = QtWidgets.QPushButton("Skip tour")
        self.back = QtWidgets.QPushButton("Back")
        self.next = QtWidgets.QPushButton("Next", objectName="primary")
        self.skip.clicked.connect(self.finish)
        self.back.clicked.connect(lambda: self.go(self.i - 1))
        self.next.clicked.connect(lambda: self.go(self.i + 1))
        row.addWidget(self.skip)
        row.addStretch(1)
        row.addWidget(self.back)
        row.addWidget(self.next)
        for w in (self.counter, self.title, self.body):
            lay.addWidget(w)
        lay.addSpacing(6)
        lay.addLayout(row)

    def start(self):
        self.go(0)
        self.show()

    def _mark(self, w, on):
        if w is not None:
            w.setProperty("coach", on)
            w.style().unpolish(w)
            w.style().polish(w)

    def go(self, i):
        if i >= len(self.steps):
            self.finish()
            return
        self.i = max(0, i)
        target, title, text = self.steps[self.i]
        self._mark(self.current, False)
        self.current = target
        self._mark(target, True)
        self.counter.setText(f"Step {self.i + 1} of {len(self.steps)}")
        self.title.setText(title)
        self.body.setText(text)
        self.back.setEnabled(self.i > 0)
        self.next.setText("Finish" if self.i == len(self.steps) - 1 else "Next")
        self.adjustSize()
        self.place(target)

    def place(self, target):
        win = self.window_.frameGeometry()
        if target is None:
            p = win.center() - QtCore.QPoint(self.width() // 2, self.height() // 2)
        else:
            tl = target.mapToGlobal(QtCore.QPoint(0, 0))
            if target.width() > win.width() // 2:            # big area (3D view): sit inside it
                p = tl + QtCore.QPoint(24, 24)
            else:                                            # sidebar control: sit to its right
                p = tl + QtCore.QPoint(target.width() + 16, 0)
        scr = self.screen().availableGeometry()
        p.setX(min(max(p.x(), scr.left()), scr.right() - self.width()))
        p.setY(min(max(p.y(), scr.top()), scr.bottom() - self.height()))
        self.move(p)

    def finish(self):
        self._mark(self.current, False)
        self.current = None
        QtCore.QSettings("ELGNTL", "Scan2Cast").setValue("tutorial_seen", True)
        self.close()

    def keyPressEvent(self, e):
        if e.key() == QtCore.Qt.Key_Escape:
            self.finish()
        else:
            super().keyPressEvent(e)


# ---------------------------------------------------------------- main window

class Window(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1300, 880)
        self.threads = use_all_threads_in_libraries()
        self.raw = {}          # role -> scan exactly as exported by the scanner
        self.paths = {}        # role -> file it came from
        self.scans = {}        # role -> scan in the shared aligned frame (bite position)
        self.cast_local = {}   # role -> cast with teeth up / base down (print orientation)
        self.reports = {}      # role -> watertight report of its cast
        self._built_settings = None  # settings the current casts were built with
        # per jaw: the solid cast and measured wall from the last build, reused when only later
        # settings change (each is tied to its exact scan, so a changed scan never reuses them)
        self._stage_caches = {}
        self.flip_extra = False
        self._thread = None
        self._build_ui()
        self.render()
        self.refresh_status()

    # ---- layout
    def _card(self, number, title):
        card = QtWidgets.QFrame(objectName="card")
        lay = QtWidgets.QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(8)
        head = QtWidgets.QHBoxLayout()
        if number:
            head.addWidget(QtWidgets.QLabel(str(number), objectName="stepnum"))
        head.addWidget(QtWidgets.QLabel(title, objectName="step"))
        head.addStretch(1)
        lay.addLayout(head)
        return card, lay

    def _spin(self, lo, hi, value, tip):
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setValue(value)
        s.setSingleStep(0.5)
        s.setSuffix(" mm")
        s.setToolTip(tip)
        return s

    def _build_ui(self):
        apply_theme(QtWidgets.QApplication.instance())
        self.setStyleSheet(STYLE)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        side = QtWidgets.QWidget(objectName="side")
        panel = QtWidgets.QVBoxLayout(side)
        panel.setContentsMargins(0, 0, 6, 0)
        panel.setSpacing(10)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        layout.addWidget(scroll, 0)

        self.view = QtWidgets.QFrame(objectName="view")
        vlay = QtWidgets.QVBoxLayout(self.view)
        vlay.setContentsMargins(2, 2, 2, 2)
        self.plotter = QtInteractor(self.view)
        vlay.addWidget(self.plotter.interactor)
        layout.addWidget(self.view, 1)

        # header
        head = QtWidgets.QHBoxLayout()
        titles = QtWidgets.QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(QtWidgets.QLabel("Scan2Cast", objectName="title"))
        titles.addWidget(QtWidgets.QLabel("Intraoral scans → printable casts", objectName="subtitle"))
        head.addLayout(titles)
        head.addStretch(1)
        self.b_help = QtWidgets.QPushButton("?", objectName="help")
        self.b_help.setToolTip("Show the step-by-step tutorial again.")
        self.b_help.clicked.connect(self.show_tutorial)
        head.addWidget(self.b_help)
        panel.addLayout(head)
        self.research = None
        self.b_research = QtWidgets.QPushButton("Research mode (whole folder)…")
        self.b_research.setToolTip("Make casts from every scan in a folder with the same settings,\n"
                                   "and get a results table and a picture of each case.")
        self.b_research.clicked.connect(self.open_research)
        panel.addWidget(self.b_research)

        # 1. load
        self.card_load, lay = self._card(1, "Load scans")
        self.b_up = QtWidgets.QPushButton("Open upper arch…")
        self.b_up.setToolTip("Open the upper (maxillary) scan: STL, PLY, OBJ or OFF.\n"
                             "If a matching lower scan is in the same folder, you'll be offered it too.")
        self.b_up.clicked.connect(self.open_upper)
        self.b_lo = QtWidgets.QPushButton("Open lower arch…")
        self.b_lo.setToolTip("Open the lower (mandibular) scan: STL, PLY, OBJ or OFF.\n"
                             "If a matching upper scan is in the same folder, you'll be offered it too.")
        self.b_lo.clicked.connect(self.open_lower)
        self.lbl_up = QtWidgets.QLabel(objectName="hint", wordWrap=True)
        self.lbl_lo = QtWidgets.QLabel(objectName="hint", wordWrap=True)
        for b, l in ((self.b_up, self.lbl_up), (self.b_lo, self.lbl_lo)):
            lay.addWidget(b)
            lay.addWidget(l)
        row = QtWidgets.QHBoxLayout()
        self.b_flip = QtWidgets.QPushButton("Flip up/down")
        self.b_flip.setToolTip("Turn both arches upside down together, if the upper arch\n"
                               "is not shown above the lower one. The bite is kept.")
        self.b_flip.clicked.connect(self.flip_scan)
        self.b_clear = QtWidgets.QPushButton("Clear all")
        self.b_clear.setToolTip("Remove all scans and casts and start again.")
        self.b_clear.clicked.connect(self.clear_all)
        row.addWidget(self.b_flip)
        row.addWidget(self.b_clear)
        lay.addLayout(row)
        panel.addWidget(self.card_load)

        # 2. settings
        self.card_set, lay = self._card(2, "Cast settings")
        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignLeft)
        self.base = self._spin(1, 50, 8, "How thick the flat base is, measured below the lowest\n"
                                         "point of the scan. 8 mm is a sturdy default.")
        self.trim = self._spin(0, 100, 0, "Cut away everything below this height above the lowest\n"
                                          "point of the scan. 0 = no trim.")
        self.smooth = self._spin(2, 20, 4, "How much the outline of the base wall is smoothed\n"
                                           "(2-20 mm). Teeth and gums are never altered.")
        form.addRow("Base thickness", self.base)
        form.addRow("Trim height", self.trim)
        form.addRow("Base smoothing", self.smooth)
        lay.addLayout(form)
        self.hollow_cb = QtWidgets.QCheckBox("Hollow cast (saves resin)")
        self.hollow_cb.setToolTip("On: each cast is a shell with walls of the thickness below,\n"
                                  "open underneath. The outside stays exactly the same.\n"
                                  "Off: solid casts.")
        self.wall = self._spin(1.5, 5, 2, "How thick the walls of a hollow cast are (1.5-5 mm).\n"
                                          "Thinner saves more resin; 2 mm is a sturdy default.")
        self.inner_smooth = self._spin(0, 6, 3, "The most the inside of a hollow cast is rounded (0-6 mm),\n"
                                                 "like a ball of this size rolled around inside it.\n"
                                                 "Narrow parts (like the front) automatically use a smaller ball,\n"
                                                 "so the hollow continues all the way round.\n"
                                                 "The wall only gets thicker where it rounds, never thinner. 0 = no rounding.")
        wall_row = QtWidgets.QFormLayout()
        wall_row.setLabelAlignment(QtCore.Qt.AlignLeft)
        wall_row.addRow("Wall thickness", self.wall)
        wall_row.addRow("Max inside smoothing", self.inner_smooth)
        self.drain_cb = QtWidgets.QCheckBox("Drain holes")
        self.drain_cb.setChecked(True)
        self.drain_cb.setToolTip("Cut small half-circle arches through the base wall of a hollow cast,\n"
                                 "open right down to the bottom edge, so it doesn't seal against the\n"
                                 "build plate like a suction cup. Resin drains from the first layer.")
        self.drain_count = QtWidgets.QSpinBox()
        self.drain_count.setRange(1, core.DRAIN_MAX)
        self.drain_count.setValue(2)
        self.drain_count.setToolTip("How many drain holes (1-4). 2 = one at each back end of the arch;\n"
                                    "3 and 4 add holes on the cheek side, halfway to the front.\n"
                                    "A separate part of the hollow that none of them reaches\n"
                                    "gets a hole of its own (up to 4 in all).")
        self.drain_size = self._spin(1.5, 4, 4, "How wide each drain hole is at the bottom (1.5-4 mm).\n"
                                                  "It is a half circle, so it is half as tall.")
        self.drain_gap = self._spin(2, 25, core.DRAIN_GAP_MM,
                                    "The smallest free space between two drain holes (2-25 mm), so they\n"
                                    "are never cut next to each other. If there is no room for the\n"
                                    "number you asked for, fewer holes are cut.")
        drain_row = QtWidgets.QFormLayout()
        drain_row.setLabelAlignment(QtCore.Qt.AlignLeft)
        drain_row.addRow("Number of holes", self.drain_count)
        drain_row.addRow("Hole size", self.drain_size)
        drain_row.addRow("Min. gap between", self.drain_gap)
        self.drain_cb.toggled.connect(self._update_drain_controls)
        self._update_drain_controls()
        # settings that only apply to hollow casts: shown only while Hollow cast is ticked
        self.hollow_box = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(self.hollow_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.addLayout(wall_row)
        box.addWidget(self.drain_cb)
        box.addLayout(drain_row)
        self.hollow_box.setVisible(self.hollow_cb.isChecked())
        self.hollow_cb.toggled.connect(self.hollow_box.setVisible)
        lay.addWidget(self.hollow_cb)
        lay.addWidget(self.hollow_box)
        self.b_gen = QtWidgets.QPushButton("Generate casts", objectName="primary")
        self.b_gen.setToolTip("Close each loaded scan into a cast with a flat base,\n"
                              "then check that it is watertight (printable).")
        self.b_gen.clicked.connect(self.generate)
        lay.addWidget(self.b_gen)
        panel.addWidget(self.card_set)

        # 3. text on the casts
        self.card_text, lay = self._card(3, "Text on casts")
        self.text = text_ui.TextController(self, to_pv, CAST_COLORS)
        lay.addWidget(self.text.panel)
        self.plotter.interactor.installEventFilter(self.text)
        panel.addWidget(self.card_text)

        # 4. export
        self.card_exp, lay = self._card(4, "Export")
        self.print_cb = QtWidgets.QCheckBox("Print orientation (base flat, teeth up)")
        self.print_cb.setChecked(False)
        self.print_cb.setToolTip("On: each cast is saved standing on its base at height 0, ready to print.\n"
                                 "Off: both casts are saved in the closed-bite position.")
        self.b_save = QtWidgets.QPushButton("Export STL files…")
        self.b_save.setToolTip("Save one STL per cast. '_upper' and '_lower' are added to the file name.")
        self.b_save.clicked.connect(self.export)
        lay.addWidget(self.print_cb)
        lay.addWidget(self.b_save)
        panel.addWidget(self.card_exp)

        # view
        self.card_view, lay = self._card(None, "View")
        row = QtWidgets.QHBoxLayout()
        self.show_upper = QtWidgets.QCheckBox("Upper")
        self.show_lower = QtWidgets.QCheckBox("Lower")
        for cb in (self.show_upper, self.show_lower):
            cb.setChecked(True)
            cb.setToolTip("Show or hide this arch in the 3D view. Export is not affected.")
            cb.toggled.connect(self.change_view)
            row.addWidget(cb)
        self.b_reset = QtWidgets.QPushButton("Reset view")
        self.b_reset.setToolTip("Put the camera back to the default angle.")
        self.b_reset.clicked.connect(lambda: self.render(reset=True))
        row.addStretch(1)
        lay.addLayout(row)
        cam_row = QtWidgets.QHBoxLayout()
        cam_row.addWidget(self.b_reset)
        self.b_under = QtWidgets.QPushButton("Look underneath")
        self.b_under.setToolTip("Turn the camera to the other side of the casts,\n"
                                "for example to see inside a hollow cast.")
        self.b_under.clicked.connect(self.look_underneath)
        cam_row.addWidget(self.b_under)
        lay.addLayout(cam_row)
        panel.addWidget(self.card_view)

        # status
        self.card_status, lay = self._card(None, "Status")
        for spin in (self.base, self.trim, self.smooth, self.wall, self.inner_smooth,
                     self.drain_count, self.drain_size, self.drain_gap):
            spin.valueChanged.connect(self._mark_stale)
        for cb in (self.drain_cb, self.hollow_cb):
            cb.toggled.connect(self._mark_stale)
        self.status = QtWidgets.QLabel(wordWrap=True)
        self.status.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.status)
        panel.addWidget(self.card_status)
        panel.addStretch(1)

    # ---- tutorial
    def tutorial_steps(self):
        return [
            (None, "Welcome to Scan2Cast",
             "This short tour shows what each control does. It takes about a minute.<br><br>"
             "Scan2Cast closes open intraoral scans into solid casts with a flat base, "
             "keeping the bite between the upper and lower arch."),
            (self.b_up, "Open the upper arch",
             "Pick the upper (maxillary) scan exported by your scanner: STL, PLY, OBJ or OFF.<br><br>"
             "If the same folder has a matching lower scan (for example <i>Smith_upper.stl</i> and "
             "<i>Smith_lower.stl</i>), you'll be asked whether to load it too."),
            (self.b_lo, "Open the lower arch",
             "Same for the lower (mandibular) scan. You can make a cast from one arch or both."),
            (self.b_flip, "Flip up/down",
             "Both arches are turned so the upper sits above the lower. If they appear upside down, "
             "press Flip. They turn together, so the bite is kept."),
            (self.b_clear, "Clear all", "Removes every scan and cast so you can start a new case."),
            (self.base, "Base thickness",
             "How thick the flat base is, below the lowest point of the scan."),
            (self.trim, "Trim height",
             "Cuts away excess gum and scan material below this height (measured up from the "
             "lowest point). Leave at 0 to keep everything."),
            (self.smooth, "Base smoothing",
             "Smooths the outline of the new base wall so it looks clean. Higher = rounder. "
             "The teeth and gums from the scan are never changed."),
            (self.hollow_cb, "Hollow cast",
             "Makes each cast a shell, open underneath, instead of solid: it prints with much "
             "less resin. The outside (teeth, gums, base wall) stays exactly the same. "
             "Its settings appear below it once it's ticked.<br><br>"
             "<b>Wall thickness</b> sets how thick the shell is. 2 mm is sturdy; thinner saves "
             "more resin.<br><br>"
             "<b>Max inside smoothing</b> rounds the inside so it doesn't copy the teeth, like a ball "
             "of that size rolled around inside. Narrow parts, such as the front of the arch, "
             "automatically use a smaller ball, so the hollow continues all the way round. The wall "
             "only gets thicker where it rounds, never thinner. 0 keeps an even wall that follows "
             "the teeth.<br><br>"
             "<b>Drain holes</b> are small half-circle arches cut through the base wall, open right "
             "down to the bottom edge, so resin drains from the very first printed layer. Printed "
             "flat on the build plate, a hollow cast would otherwise seal like a suction cup and "
             "trap liquid resin. 2 holes (one at each back end) is the default; 3 and "
             "4 add holes on the cheek side. A part of the hollow none of them reaches gets its own "
             "hole. Rinse the inside well after printing."),
            (self.b_gen, "Generate casts",
             "Builds the casts. A progress window shows how far along it is; you can cancel it.<br><br>"
             f"Each cast is then checked: <span style='color:{C_OK}'>✔ watertight</span> means it is "
             f"a closed solid and ready to print. <span style='color:{C_BAD}'>✖ not watertight</span> "
             "means it has gaps (shown as red lines in the 3D view)."),
            (self.card_text, "Text on casts",
             "Write a name, a case number or any sentence on your casts, in English or Arabic.<br><br>"
             "Press <b>Add text</b>, type, and pick <b>Upper</b>, <b>Lower</b> or <b>Both</b>. "
             "To move it, <b>drag</b> it on the cast (hold it near the edge of the view and the cast turns), press <b>Click on the cast to place</b>, use one "
             "of the ready spots (Front, Back, Left, Right) or nudge it with the arrows.<br><br>"
             "<b>Raised</b> letters stick out; <b>Engraved</b> letters are cut in. The text is part of "
             "the STL when you export."),
            (self.print_cb, "Print orientation",
             "On: each cast stands on its base, ready for your slicer.<br>"
             "Off: casts are saved in the closed-bite position, for articulating or checking the bite."),
            (self.b_save, "Export",
             "Saves one STL per cast. Pick a name like <i>Smith.stl</i> and you get "
             "<i>Smith_upper.stl</i> and <i>Smith_lower.stl</i>."),
            (self.b_research, "Research mode",
             "Makes casts from <b>every scan in a folder</b> with one set of settings. Pick the "
             "folder and where to save, check the settings and press <b>Start</b>.<br><br>"
             "The results copy your subfolders and file names. You also get <b>results.csv</b> "
             "(one line per jaw: status, size, resin volume, drain holes and notes) and a picture "
             "of each case to look through. Your scans are never changed."),
            (self.card_view, "View",
             "Show or hide each arch, reset the camera, or <b>Look underneath</b> to see the "
             "other side (for example, inside a hollow cast). This only affects what you see."),
            (self.view, "3D view",
             "Left-drag to rotate, right-drag or scroll to zoom, middle-drag (or Shift + left-drag) "
             "to move.<br><br>Scans are shown in grey-blue and beige; finished casts are lighter."),
            (self.card_status, "Status",
             "Shows what is loaded, the result of the watertight check, whether each cast is solid "
             "or hollow, its size, and any warnings."),
            (self.b_help, "Help", "Press <b>?</b> any time to see this tour again. Hover over any "
                                  "control for a short note on what it does."),
        ]

    def show_tutorial(self):
        if getattr(self, "coach", None) is not None:
            self.coach.finish()
        self.coach = Coach(self, self.tutorial_steps())
        self.coach.start()

    def maybe_show_tutorial(self):
        if not QtCore.QSettings("ELGNTL", "Scan2Cast").value("tutorial_seen", False, type=bool):
            self.show_tutorial()

    # ---- viewer
    def render(self, reset=True):
        visible = {"upper": self.show_upper.isChecked(), "lower": self.show_lower.isChecked()}
        self.plotter.clear()
        self.text.view_cleared()
        self.plotter.set_background("#10141c", top="#2a3446")
        shown = 0
        for role in ("lower", "upper"):
            if not visible[role]:
                continue
            if role in self.cast_local:
                m, color = self.cast_in_bite(role), CAST_COLORS[role]
            elif role in self.scans:
                m, color = self.scans[role], SCAN_COLORS[role]
            else:
                continue
            shown += 1
            self._add_model(role, m, color)
            if role in self.reports and not self.reports[role]["watertight"]:
                edges = open_edges_pv(m)
                if edges is not None:
                    self.plotter.add_mesh(edges, color=C_BAD, line_width=4)
        if not shown:
            self.plotter.add_text("Open a scan to begin", position="upper_left",
                                  font_size=12, color=C_MUTED)
        try:
            self.plotter.enable_lightkit()
        except Exception:  # noqa: BLE001 - lighting is cosmetic
            pass
        try:
            self.plotter.add_axes(color=C_MUTED)
        except Exception:  # noqa: BLE001
            pass
        self.text.refresh_view()
        if reset and shown:
            self.plotter.view_isometric()
            self.plotter.reset_camera()

    def _add_model(self, role, m, color):
        self.plotter.add_mesh(
            to_pv(m), color=color, smooth_shading=True, split_sharp_edges=True,
            ambient=0.25, diffuse=0.8, specular=0.35, specular_power=25,
            name=f"model-{role}", reset_camera=False, render=False)

    def show_cast(self, role):
        """Draw one cast again as it is without text, leaving the camera where it is."""
        shown = {"upper": self.show_upper, "lower": self.show_lower}[role].isChecked()
        if shown and role in self.cast_local:
            self._add_model(role, self.cast_in_bite(role), CAST_COLORS[role])
            self.plotter.render()

    def cast_in_bite(self, role, mesh=None):
        c = self.cast_local[role] if mesh is None else mesh
        return core.flip(c) if role == "upper" else c

    # ---- status
    def _settings(self):
        """Everything that changes the casts: the settings the user can see."""
        params = self.params()
        return params, (self.drain_gap.value() if params[5] else None)

    def _stale(self):
        """True when the casts on screen were built with other settings than the ones now set."""
        return bool(self.cast_local and self._built_settings is not None
                    and self._settings() != self._built_settings)

    def _mark_stale(self, *_):
        if self.cast_local:
            self.refresh_status()

    def refresh_status(self, extra=""):
        for role, lbl in (("upper", self.lbl_up), ("lower", self.lbl_lo)):
            if role in self.scans:
                name = html.escape(os.path.basename(self.paths.get(role, "")))
                lbl.setText(f"<span style='color:{C_OK}'>●</span> {name} · "
                            f"{len(self.scans[role].faces):,} faces")
            else:
                lbl.setText(f"<span style='color:{C_MUTED}'>○ not loaded</span>")
        has = bool(self.scans)
        self.b_gen.setEnabled(has and self._thread is None)
        stale = self._stale()
        self.b_save.setEnabled(bool(self.cast_local) and self._thread is None and not stale)
        self.b_gen.setText("Regenerate before export" if stale else "Generate casts")
        self.b_flip.setEnabled(has and self._thread is None)
        self.b_clear.setEnabled(has and self._thread is None)
        self.b_up.setEnabled(self._thread is None)
        self.b_lo.setEnabled(self._thread is None)
        self.b_research.setEnabled(self._thread is None)
        self.text.refresh_enabled()

        lines = []
        if not has:
            lines.append("Open the upper and/or lower scan to begin.")
            lines.append(f"<span style='color:{C_MUTED}'>Using all {self.threads} processor "
                         "threads.</span>")
        elif len(self.scans) == 2:
            d = self.scans["upper"].vertices.mean(0) - self.scans["lower"].vertices.mean(0)
            if np.linalg.norm(d[:2]) > 15:
                lines.append(f"<span style='color:{C_WARN}'>⚠ The two arches do not seem to share "
                             "a coordinate system. Export both from the same scanner case without "
                             "moving them.</span>")
            else:
                lines.append("Bite registration kept (both arches share one frame).")
        if has and not self.cast_local:
            lines.append("If the upper arch is not above the lower one, press Flip.")
        for role in ("upper", "lower"):
            if role not in self.cast_local:
                continue
            c, r = self.cast_local[role], self.reports[role]
            if core._sound(r):
                badge = f"<span style='color:{C_OK}'>✔ watertight</span>"
                if r["repaired"]:
                    badge += " (auto-repaired)"
                size = " × ".join(f"{x:.1f}" for x in c.extents)
                kind = "hollow" if r.get("hollow") else "solid"
                n = r.get("drain_holes", 0)
                if n:
                    kind += f" · {n} drain hole{'s' if n > 1 else ''}"
                if r.get("hollow") and r.get("drain_requested", 0):
                    wanted = r["drain_requested"]
                    if n != wanted:
                        kind += f" · <b>asked for {wanted}, cut {n}</b>"
                    if not r.get("drain_verified"):
                        kind += f"<br><span style='color:{C_WARN}'>Drain holes not verified as open</span>"
                if r.get("unvented_pockets"):
                    kind += (f" · <span style='color:{C_BAD}'>{r['unvented_pockets']} part(s) of the "
                             "hollow have no drain hole</span>")
                lines.append(f"<b>{role.title()} cast</b>: {badge}<br>{kind} · {size} mm")
            else:
                lines.append(f"<b>{role.title()} cast</b>: <span style='color:{C_BAD}'>✖ not "
                             f"watertight</span> ({r['open_edges']} open edges, shown in red). "
                             "Try more smoothing, a different trim height, or repair the scan.")
        if stale:
            lines.append(f"<span style='color:{C_WARN}'><b>Settings changed.</b> "
                         "Press Regenerate before you export.</span>")
        if extra:
            lines.append(extra)
        self.status.setText("<br><br>".join(lines))

    # ---- loading: one shared transform keeps the bite registration
    def refresh_frame(self):
        self.scans = core.align(self.raw, self.flip_extra)
        self.cast_local, self.reports = {}, {}
        self.text.clear()

    def load_files(self, files):
        """files: role -> path. Loads them, then re-aligns everything once."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            names = ", ".join(os.path.basename(p) for p in files.values())
            self.status.setText(f"Loading {names}…")
            QtWidgets.QApplication.processEvents()
            # read the files at the same time, one thread each
            with ThreadPoolExecutor(max_workers=len(files), thread_name_prefix="load") as pool:
                loading = {role: pool.submit(core.load_raw, path) for role, path in files.items()}
                loaded = {role: job.result() for role, job in loading.items()}
            for role, path in files.items():
                self.raw[role] = loaded[role]
                self.paths[role] = path
            self.flip_extra = False
            self.refresh_frame()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.render()
        self.refresh_status()

    def offer_opposing(self, role, path):
        """If the other arch isn't loaded yet and a matching file sits next to this one, offer it."""
        other = OTHER[role]
        if other in self.raw:
            return None
        found = core.find_opposing(path)
        if not found:
            return None
        if len(found) == 1:
            name = os.path.basename(found[0])
            ans = QtWidgets.QMessageBox.question(
                self, "Matching scan found",
                f"Found what looks like the {other} arch in the same folder:\n\n{name}\n\n"
                f"Load it as the {other} arch too?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
            return found[0] if ans == QtWidgets.QMessageBox.Yes else None
        names = [os.path.basename(p) for p in found]
        name, ok = QtWidgets.QInputDialog.getItem(
            self, "Matching scans found",
            f"Several files look like the {other} arch. Load one of them too?", names, 0, False)
        return found[names.index(name)] if ok else None

    def load_role(self, role):
        start = os.path.dirname(self.paths[OTHER[role]]) if OTHER[role] in self.paths else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Open {role} arch", start, "Meshes (*.stl *.ply *.obj *.off)")
        if not path:
            return
        other = OTHER[role]
        if other in self.paths and os.path.realpath(path) == os.path.realpath(self.paths[other]):
            raise ValueError(f"That file is already loaded as the {other} arch. "
                             f"Pick the file of the {role} arch.")
        if role in self.paths and other in self.paths:
            ans = QtWidgets.QMessageBox.question(
                self, "Replace this arch?",
                f"Replace the {role} arch with {os.path.basename(path)}?\n\n"
                f"The {other} arch ({os.path.basename(self.paths[other])}) stays loaded. Make sure "
                "both scans are from the same case, or press Clear all to start over.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return
        files = {role: path}
        partner = self.offer_opposing(role, path)
        if partner:
            files[OTHER[role]] = partner
        self.load_files(files)

    @guard
    def open_upper(self):
        self.load_role("upper")

    @guard
    def open_lower(self):
        self.load_role("lower")

    @guard
    def clear_all(self):
        self.raw, self.paths, self.scans, self.cast_local, self.reports = {}, {}, {}, {}, {}
        self._stage_caches = {}    # a running build keeps its own reference
        self.text.clear()
        self.flip_extra = False
        self.render()
        self.refresh_status()

    @guard
    def flip_scan(self):
        if not self.raw:
            return
        self.flip_extra = not self.flip_extra
        self.refresh_frame()
        self.render()
        self.refresh_status()

    @guard
    def change_view(self):
        self.render(reset=False)

    def look_underneath(self):
        cam = self.plotter.camera
        focus = np.array(cam.focal_point)
        cam.position = tuple(2 * focus - np.array(cam.position))
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # ---- casting (in a background thread, with a progress window)
    def _update_drain_controls(self, *_):
        for w in (self.drain_count, self.drain_size, self.drain_gap):
            w.setEnabled(self.drain_cb.isChecked())

    def params(self):
        hollow = self.hollow_cb.isChecked()
        wall = self.wall.value() if hollow else 0
        inner = self.inner_smooth.value() if hollow else 0
        holes = self.drain_count.value() if hollow and self.drain_cb.isChecked() else 0
        return (self.base.value(), self.trim.value(), self.smooth.value(), wall, inner,
                holes, self.drain_size.value())

    def jobs(self):
        # work in a teeth-up frame for both arches
        return {role: (core.flip(m) if role == "upper" else m.copy())
                for role, m in self.scans.items()}

    @guard
    def generate(self):
        if not self.scans:
            raise ValueError("Open a scan first.")
        if self._thread is not None:
            return
        # Nothing changed since the last build (casts are cleared whenever a scan changes):
        # keep them instead of building the same casts again.
        if (self.cast_local and set(self.cast_local) == set(self.scans)
                and self._built_settings == self._settings()):
            self.refresh_status(f"<span style='color:{C_OK}'>Casts are up to date: "
                                "nothing changed since they were generated.</span>")
            return
        self.cast_local, self.reports = {}, {}
        self._built_settings = self._settings()

        self.progress = QtWidgets.QProgressDialog("Starting…", "Cancel", 0, 100, self)
        self.progress.setWindowTitle("Generating casts")
        self.progress.setWindowModality(QtCore.Qt.WindowModal)
        self.progress.setMinimumDuration(0)
        self.progress.setAutoClose(False)
        self.progress.setAutoReset(False)
        self.progress.setValue(0)

        self._thread = QtCore.QThread(self)
        jobs = self.jobs()
        for role in set(self._stage_caches) - set(jobs):
            del self._stage_caches[role]           # that jaw was removed: free its memory
        self._worker = CastWorker(jobs, self.params(), self._stage_caches,
                                  self._built_settings[1] or core.DRAIN_GAP_MM)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        # Call stop() from this (GUI) thread: a queued signal to the worker would only be
        # delivered after the build finished, because the worker thread is busy building.
        self.progress.canceled.connect(self._cancel_build)
        for sig in (self._worker.done, self._worker.failed, self._worker.cancelled):
            sig.connect(self._thread.quit)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread_finished)
        self.refresh_status()
        self._thread.start()

    def _cancel_build(self):
        if self._thread is not None:
            self._worker.stop()

    def _on_progress(self, pct, text):
        # label first: setValue() on a modal dialog processes queued updates, which may be newer
        if pct >= self.progress.value():
            self.progress.setLabelText(text)
            self.progress.setValue(pct)

    def _thread_finished(self):
        self._thread.deleteLater()
        self._thread = None
        self.progress.close()
        self.refresh_status(getattr(self, "_extra", ""))
        self._extra = ""

    def _on_done(self, result):
        if self._worker._stop:               # cancelled while it was finishing: don't show it
            self._on_cancelled()
        else:
            self.apply_result(result)

    def apply_result(self, result):
        self.cast_local = {r: v[0] for r, v in result.items()}
        self.reports = {r: v[1] for r, v in result.items()}
        self.text.casts_changed()
        self.render()
        self._extra = ""
        self.refresh_status()

    def _on_failed(self, msg):
        self._extra = f"<span style='color:{C_BAD}'>Cast generation failed.</span>"
        QtWidgets.QMessageBox.critical(self, "Error", msg)

    def _on_cancelled(self):
        self._extra = "Cast generation cancelled."

    # ---- research mode (a whole folder)
    @guard
    def open_research(self):
        if self.research is None or not self.research.running:
            self.research = batch_ui.ResearchDialog(self)    # starts from the current settings
        self.research.open()

    # ---- export
    @guard
    def export(self):
        if not self.cast_local:
            raise ValueError("Generate the cast(s) first.")
        if self._stale():
            raise ValueError("The settings changed since the casts were generated. "
                             "Press Regenerate, then export.")
        leaky = [r for r in self.cast_local if not core._sound(self.reports[r])]
        if leaky:
            ans = QtWidgets.QMessageBox.warning(
                self, "Not watertight",
                f"The {' and '.join(leaky)} cast is not watertight, so it may fail to slice or "
                "print correctly.\n\nExport anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            casts, problems = self.text.for_export()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if problems:
            ans = QtWidgets.QMessageBox.warning(
                self, "Some text can't be added",
                "\n\n".join(problems) + "\n\nExport without it?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return
        drain_issues = []
        for role, r in self.reports.items():
            wanted = r.get("drain_requested", 0)
            if r.get("hollow") and wanted:
                if r.get("drain_holes", 0) != wanted:
                    drain_issues.append(f"{role.title()}: asked for {wanted} drain holes, "
                                        f"cut {r.get('drain_holes', 0)}.")
                if not r.get("drain_verified"):
                    drain_issues.append(f"{role.title()}: the drain holes could not be verified as open.")
        if drain_issues:
            ans = QtWidgets.QMessageBox.warning(
                self, "Check the drain holes",
                "\n".join(drain_issues) + "\n\nLook at them in your slicer before printing.\n\nExport anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return
        first = next(iter(self.paths.values()), "")
        suggestion = os.path.join(os.path.dirname(first), "case.stl") if first else "case.stl"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export - the arch name is added to the file name", suggestion, "STL (*.stl)")
        if not path:
            return
        base = path[:-4] if path.lower().endswith(".stl") else path
        # decide every file name first, and never touch one of the scans that were opened
        files = {role: f"{base}_{role}.stl" for role in casts}
        scans = {os.path.normcase(os.path.realpath(p)) for p in self.paths.values()}
        for fn in files.values():
            if os.path.normcase(os.path.realpath(fn)) in scans:
                raise ValueError(f"{os.path.basename(fn)} is one of the scan files you opened. "
                                 "Choose another name so the scan is not replaced.")
            if os.path.isdir(fn):
                raise ValueError(f"{os.path.basename(fn)} is a folder. Choose another name.")
        old = [os.path.basename(fn) for fn in files.values() if os.path.exists(fn)]
        if old:
            ans = QtWidgets.QMessageBox.question(
                self, "Replace files?", "These files already exist:\n\n" + "\n".join(old) +
                "\n\nReplace them?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return
        import trimesh        # here, not at the top: the splash screen must show before the heavy imports
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            data, failed = {}, []
            for role, local in casts.items():
                if self.print_cb.isChecked():
                    out = local.copy()
                    out.apply_translation([0, 0, -out.bounds[0, 2]])   # base on z = 0
                else:
                    out = self.cast_in_bite(role, local)                # closed-bite position
                data[files[role]] = out.export(file_type="stl")
                # read the file back, as the slicer will: it must still be a sound, closed solid
                # with its drain holes open (text can change that)
                again = trimesh.load(io.BytesIO(data[files[role]]), file_type="stl")
                if role not in leaky and not core._sound(core.check_cast(again)):
                    failed.append(f"The {role} file is not a sound closed solid after saving.")
                report = self.reports[role]
                if report.get("drain_verified"):
                    seen = again if self.print_cb.isChecked() else self.cast_in_bite(role, again)
                    if not core.verify_vents(seen, report):
                        failed.append(f"The {role} drain holes are no longer open in the saved file "
                                      "(check the text you added).")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if failed:
            ans = QtWidgets.QMessageBox.warning(
                self, "Check the saved files", "\n".join(failed) + "\n\nSave anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return
        write_group(data)
        self.refresh_status(f"<span style='color:{C_OK}'>Saved:</span> " +
                            ", ".join(html.escape(os.path.basename(fn)) for fn in data))

    def closeEvent(self, e):
        if self.research is not None and self.research.running:
            self.research.stop_and_wait()
        if self._thread is not None:
            self._worker.stop()
            self._thread.quit()
            self._thread.wait(5000)
        if getattr(self, "coach", None) is not None:
            self.coach.close()
        self.plotter.close()
        super().closeEvent(e)


def main():
    QtCore.QCoreApplication.setOrganizationName("ELGNTL")
    QtCore.QCoreApplication.setApplicationName("Scan2Cast")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    if SPLASH is not None:
        SPLASH.showMessage("Opening the 3D view…", QtCore.Qt.AlignBottom | QtCore.Qt.AlignHCenter,
                           QtGui.QColor(C_MUTED))
        app.processEvents()
    w = Window()
    w.show()
    if SPLASH is not None:
        SPLASH.finish(w)
    QtCore.QTimer.singleShot(400, w.maybe_show_tutorial)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()