"""Research mode: cast every scan in a folder with one set of settings. No Qt in here.

The results go into a new dated folder that copies the scans folder's subfolders and file names,
with a results table, the settings used and a picture of each case. The scans are only read.
"""
import csv
import datetime
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import trimesh

import scan2cast_core as core

# when a folder holds one name in several file types, this is which of them counts as "the first"
EXT_ORDER = (".stl", ".ply", ".obj", ".off")

COLUMNS = ("folder", "scan", "jaw", "saved_as", "status", "type", "watertight", "width_mm",
           "depth_mm", "height_mm", "volume_ml", "holes_asked", "holes_cut", "holes_verified",
           "seconds", "notes")


@dataclass
class Settings:
    """One set of settings, used for every case. The defaults are the main window's."""
    base: float = 8.0
    trim: float = 0.0
    smooth: float = 4.0
    hollow: bool = False
    wall: float = 2.0
    inner_smooth: float = 3.0
    drain: bool = True
    drain_holes: int = 2
    drain_size: float = 4.0
    drain_gap: float = core.DRAIN_GAP_MM
    print_orientation: bool = True
    save_all_types: bool = True     # scan1.stl and scan1.ply: build both, or only the first
    rename: bool = False            # save as Case_001, Case_002 ... instead of the real names


@dataclass
class Scan:
    path: str
    folder: str          # subfolder inside the scans folder, "" for the folder itself
    name: str            # file name, as it is on disk
    out: str             # file name the cast is saved as
    role: str            # "upper", "lower" or None when the name doesn't say


@dataclass
class Case:
    folder: str
    scans: list          # one scan, or an upper and its lower


@dataclass
class RunResult:
    run_dir: str
    built: int = 0       # casts saved (with or without warnings)
    warnings: int = 0    # of those, how many are marked for a look
    failed: int = 0
    not_built: int = 0   # left out because of the "only the first" choice
    cancelled: bool = False


# ---------------------------------------------------------------- finding the scans

def _pair(folder, scans):
    """Upper and lower files whose names differ only in the jaw word are one case."""
    used, cases = set(), []
    for scan in scans:
        if id(scan) in used:
            continue
        used.add(id(scan))
        group = [scan]
        if scan.role:
            key = core._role_and_key(scan.name)[1]
            for other in scans:
                if (id(other) not in used and other.role and other.role != scan.role
                        and core._role_and_key(other.name)[1] == key):
                    used.add(id(other))
                    group.append(other)
                    break
        cases.append(Case(folder, sorted(group, key=lambda s: s.role != "upper")))
    return cases


def find_cases(source, save_all_types=True):
    """Every scan file under `source`, grouped into cases. Returns (cases, left_out); left_out
    is only used when save_all_types is off."""
    cases, left_out = [], []
    for root, dirs, names in os.walk(source):
        dirs.sort(key=str.lower)
        folder = os.path.relpath(root, source)
        folder = "" if folder == "." else folder
        meshes = [n for n in names if os.path.splitext(n)[1].lower() in EXT_ORDER]
        meshes.sort(key=lambda n: (os.path.splitext(n)[0].lower(),
                                   EXT_ORDER.index(os.path.splitext(n)[1].lower()), n))
        originals = {os.path.splitext(n)[0].lower() for n in meshes}
        scans, stems, taken = [], set(), set()
        for name in meshes:
            stem, ext = os.path.splitext(name)
            path, role, out = os.path.join(root, name), core.detect_role(name), stem
            if stem.lower() in stems:            # the same name in another file type
                if not save_all_types:
                    left_out.append(Scan(path, folder, name, "", role))
                    continue
                out, k = f"{stem}_{ext[1:].lower()}", 2
                while out.lower() in originals or out.lower() in taken:
                    out, k = f"{stem}_{ext[1:].lower()}_{k}", k + 1
            stems.add(stem.lower())
            taken.add(out.lower())
            scans.append(Scan(path, folder, name, out + ".stl", role))
        cases += _pair(folder, scans)
    return cases, left_out


def describe(cases):
    """'3 pairs · 1 single jaw · 2 files without upper/lower in their names'"""
    pairs = sum(len(c.scans) == 2 for c in cases)
    singles = sum(len(c.scans) == 1 and c.scans[0].role is not None for c in cases)
    unnamed = sum(len(c.scans) == 1 and c.scans[0].role is None for c in cases)
    parts = []
    if pairs:
        parts.append(f"{pairs} pair{'s' if pairs > 1 else ''}")
    if singles:
        parts.append(f"{singles} single jaw{'s' if singles > 1 else ''}")
    if unnamed:
        parts.append(f"{unnamed} files without upper/lower in their names" if unnamed > 1
                     else "1 file without upper/lower in its name")
    return " · ".join(parts) or "no scan files"


# ---------------------------------------------------------------- one picture per case

def _face_viewer(mesh):
    """A copy turned about the vertical so the arch's open end points away (+y). Pictures only."""
    xy = mesh.vertices[:, :2] - mesh.bounds.mean(axis=0)[:2]
    filled = np.zeros(72, bool)
    filled[((np.arctan2(xy[:, 1], xy[:, 0]) + np.pi) / (2 * np.pi) * 72).astype(int) % 72] = True
    out = mesh.copy()
    if filled.all() or not filled.any():                 # no open end to go by
        return out
    best, run = (0, 0), 0
    for i in range(144):                                 # twice round, so a gap can wrap
        run = 0 if filled[i % 72] else run + 1
        best = max(best, (run, i))
    middle = (best[1] - (best[0] - 1) / 2 + 0.5) * (2 * np.pi / 72) - np.pi
    out.apply_transform(trimesh.transformations.rotation_matrix(
        np.pi / 2 - middle, [0, 0, 1], mesh.bounds.mean(axis=0)))
    return out


def render_picture(casts, path):
    """casts: list of (label, mesh) standing on their bases. Seen from above and from below."""
    import pyvista as pv
    pl = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1200, 500), border=False)
    try:
        placed, x = [], 0.0
        for label, mesh in casts:
            m = _face_viewer(mesh)
            lo, hi = m.bounds
            m.apply_translation([x - lo[0], -(lo[1] + hi[1]) / 2, -lo[2]])
            x += hi[0] - lo[0] + 6.0
            placed.append((label, pv.wrap(m)))
        names = ", ".join(label for label, _ in placed)
        for col, (title, direction, up) in enumerate((("From above", (0.0, -0.8, 1.0), (0, 0, 1)),
                                                      ("From below", (0.0, -0.35, -1.0), (0, 1, 0)))):
            pl.subplot(0, col)
            pl.set_background("#1b2130")
            for _, poly in placed:
                pl.add_mesh(poly, color="#e6d9c0", smooth_shading=True, split_sharp_edges=True)
            pl.add_text(f"{title}: {names}", font_size=10, color="white")
            pl.view_vector(direction, viewup=up)
            pl.camera.zoom(1.25)
        pl.screenshot(path)
    finally:
        pl.close()


# ---------------------------------------------------------------- building one case

def _build(job, settings, should_stop):
    """(cast, report, warnings). A cast that can't be hollowed is made solid and marked."""
    def step(fraction, message):
        if should_stop():
            raise core.Cancelled()

    wall = settings.wall if settings.hollow else 0
    holes = settings.drain_holes if settings.hollow and settings.drain else 0
    shape = (settings.base, settings.trim, settings.smooth)
    try:
        cast, report = core.make_cast(job, *shape, wall, settings.inner_smooth, progress=step,
                                      drain_holes=holes, drain_mm=settings.drain_size,
                                      drain_gap_mm=settings.drain_gap)
        return cast, report, []
    except core.Cancelled:
        raise
    except Exception as e:  # noqa: BLE001 - recorded in the table, the run goes on
        if not wall:
            raise
        cast, report = core.make_cast(job, *shape, progress=step)
        return cast, report, [f"Hollowing failed ({e}). Saved as a solid cast."]


def _save(cast, report, role, settings, path):
    """Write one STL after reading it back. Returns (the saved mesh, warnings)."""
    def place(mesh):                  # between the teeth-up frame and the bite position
        return core.flip(mesh) if role == "upper" else mesh

    if settings.print_orientation:
        out = cast.copy()
        out.apply_translation([0, 0, -out.bounds[0, 2]])
    else:
        out = place(cast)
    data = out.export(file_type="stl")
    again = trimesh.load(io.BytesIO(data), file_type="stl")
    warnings = []
    if not core._sound(core.check_cast(again)):
        warnings.append("Not watertight: check it in your slicer.")
    if report.get("hollow") and report.get("drain_requested", 0):
        wanted, cut = report["drain_requested"], report.get("drain_holes", 0)
        if cut != wanted:
            warnings.append(f"Asked for {wanted} drain holes, cut {cut}.")
        if not (report.get("drain_verified")
                and core.verify_vents(again if settings.print_orientation else place(again), report)):
            report["drain_verified"] = False
            warnings.append("Drain holes not verified as open.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)
    return out, warnings


def _run_case(case, settings, should_stop, run_dir, names, shown, picture_path, picture):
    """Build and save one case. names: per scan the file to save (relative to run_dir);
    shown: per scan the (folder, file) written in the table. Returns the table rows."""
    started = time.perf_counter()
    rows = [dict.fromkeys(COLUMNS, "") for _ in case.scans]
    for row, scan, (folder, name) in zip(rows, case.scans, shown):
        row.update(folder=folder.replace(os.sep, "/"), scan=name, jaw=scan.role or "not stated")

    def why(error, i):               # an error text must not give away a name that was hidden
        text = str(error) or type(error).__name__
        scan = case.scans[i]
        if shown[i][1] != scan.name:
            for private in (scan.path, scan.name, os.path.splitext(scan.name)[0]):
                text = text.replace(private, shown[i][1])
        return text

    def fail(i, error):
        rows[i].update(status="failed", notes=why(error, i))

    raw, roles = {}, {}
    for i, scan in enumerate(case.scans):
        role = scan.role or "lower"          # no jaw named: the shape alone decides which way up
        try:
            raw[role], roles[i] = core.load_raw(scan.path), role
        except Exception as e:  # noqa: BLE001
            fail(i, e)
    scans, frame_warning = {}, []
    if raw:
        try:
            scans = core.align(raw)
        except Exception as e:  # noqa: BLE001
            for i in roles:
                fail(i, e)
            roles = {}
    if len(scans) == 2:
        d = scans["upper"].vertices.mean(0) - scans["lower"].vertices.mean(0)
        if np.linalg.norm(d[:2]) > 15:
            frame_warning = ["The two arches don't seem to share a coordinate system, "
                             "so the bite position may be wrong."]

    casts = []
    if roles:
        with ThreadPoolExecutor(max_workers=len(roles), thread_name_prefix="batch") as pool:
            jobs = {i: pool.submit(_build, core.flip(scans[r]) if r == "upper" else scans[r].copy(),
                                   settings, should_stop) for i, r in roles.items()}
            built, cancelled = {}, False
            for i, job in jobs.items():
                try:
                    built[i] = job.result()
                except core.Cancelled:
                    cancelled = True
                except Exception as e:  # noqa: BLE001
                    fail(i, e)
        if cancelled:
            raise core.Cancelled()
        for i, (cast, report, warnings) in built.items():
            warnings = warnings + frame_warning
            try:
                out, more = _save(cast, report, roles[i], settings, os.path.join(run_dir, names[i]))
            except Exception as e:  # noqa: BLE001
                fail(i, e)
                continue
            warnings += more
            size = out.extents
            rows[i].update(
                saved_as=names[i].replace(os.sep, "/"),
                type="hollow" if report.get("hollow") else "solid",
                watertight="yes" if core._sound(report) else "no",
                width_mm=round(float(size[0]), 2), depth_mm=round(float(size[1]), 2),
                height_mm=round(float(size[2]), 2),
                volume_ml=round(float(report.get("volume", 0.0)) / 1000, 3),
                holes_asked=report.get("drain_requested", 0), holes_cut=report.get("drain_holes", 0),
                holes_verified="yes" if report.get("drain_verified") else
                               ("no" if report.get("drain_requested") else ""),
                status="warning" if warnings else "ok", notes=" ".join(warnings))
            casts.append((roles[i] if case.scans[i].role else "scan", cast))

    if casts:
        try:
            os.makedirs(os.path.dirname(picture_path), exist_ok=True)
            picture(casts, picture_path)
        except Exception as e:  # noqa: BLE001
            for row in rows:
                row["notes"] = f"{row['notes']} Picture not drawn ({why(e, 0)}).".strip()
    seconds = round(time.perf_counter() - started, 1)
    for row in rows:
        row["seconds"] = seconds
    return rows


# ---------------------------------------------------------------- the whole folder

def _new_run_dir(dest, now):
    stamp = (now or datetime.datetime.now()).strftime("run_%Y-%m-%d_%H%M")
    os.makedirs(dest, exist_ok=True)
    k = 1
    while True:
        path = os.path.join(dest, stamp if k == 1 else f"{stamp}_{k}")
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            k += 1


def check_folders(source, dest):
    if not source or not os.path.isdir(source):
        raise ValueError("Choose the folder with the scans.")
    if not dest:
        raise ValueError("Choose where to save the results.")
    src, dst = (os.path.normcase(os.path.realpath(p)) for p in (source, dest))
    if dst == src or dst.startswith(src.rstrip(os.sep) + os.sep):
        raise ValueError("Choose a save folder outside the scans folder, so results are never "
                         "read back as scans.")


def run_batch(source, dest, settings, progress=None, should_stop=lambda: False,
              picture=render_picture, now=None):
    """Cast every scan under `source` into a new run folder under `dest`.
    progress(cases done, cases, text) is called before each case and once at the end.
    should_stop() cancels; whatever was finished stays, with its lines in results.csv."""
    check_folders(source, dest)
    cases, left_out = find_cases(source, settings.save_all_types)
    if not cases:
        raise ValueError("No scan files (STL, PLY, OBJ, OFF) found in that folder.")
    result = RunResult(_new_run_dir(dest, now))
    run_dir = result.run_dir
    with open(os.path.join(run_dir, "settings.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(settings), f, indent=2)

    width = max(3, len(str(len(cases))))
    key = []                                             # hidden name -> real name, when renaming
    with open(os.path.join(run_dir, "results.csv"), "w", encoding="utf-8-sig", newline="") as table_file:
        table = csv.DictWriter(table_file, COLUMNS)
        table.writeheader()
        for n, scan in enumerate(left_out, 1):
            folder, name = scan.folder, scan.name
            if settings.rename:
                folder, name = "", f"left-out file {n}"
                key.append((name, os.path.join(scan.folder, scan.name)))
            row = dict.fromkeys(COLUMNS, "")
            row.update(folder=folder.replace(os.sep, "/"), scan=name, jaw=scan.role or "not stated",
                       status="not built",
                       notes="Same name as another file type; your choice was to build only the first.")
            table.writerow(row)
            result.not_built += 1

        done = 0
        for number, case in enumerate(cases, 1):
            if should_stop():
                result.cancelled = True
                break
            label = f"Case_{number:0{width}d}"
            if settings.rename:
                shown = [(label, f"{s.role or 'scan'}.stl") for s in case.scans]
                names = [os.path.join(label, name) for _, name in shown]
                picture_name = label + ".png"
                key += [(os.path.join(folder, name), os.path.join(s.folder, s.name))
                        for (folder, name), s in zip(shown, case.scans)]
            else:
                shown = [(s.folder, s.name) for s in case.scans]
                names = [os.path.join(s.folder, s.out) for s in case.scans]
                picture_name = os.path.join(
                    case.folder, "+".join(os.path.splitext(s.out)[0] for s in case.scans) + ".png")
            if progress:
                progress(done, len(cases), label if settings.rename else
                         os.path.join(case.folder, case.scans[0].name))
            try:
                rows = _run_case(case, settings, should_stop, run_dir, names, shown,
                                 os.path.join(run_dir, "pictures", picture_name), picture)
            except core.Cancelled:
                result.cancelled = True
                break
            table.writerows(rows)
            table_file.flush()                            # what's done is kept, whatever happens next
            done += 1
            for row in rows:
                result.failed += row["status"] == "failed"
                result.built += row["status"] in ("ok", "warning")
                result.warnings += row["status"] == "warning"
        if progress and not result.cancelled:
            progress(done, len(cases), "Finished")

    if key:
        with open(os.path.join(run_dir, "names_key.csv"), "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("saved_as", "original"))
            writer.writerows((a.replace(os.sep, "/"), b.replace(os.sep, "/")) for a, b in key)
    return result
