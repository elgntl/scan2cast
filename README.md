# Scan2Cast

A vibe-coded desktop app that turns 3D intraoral scans into printable dental casts. The steps are easy to follow and save time compared with building the base by hand.

Open the upper and/or lower arch scan, press **Generate casts** and export watertight STL files. They are ready for your slicer, with a flat base and the bite between the arches kept.

![Scan2Cast with an upper and a lower cast](docs/hero.png)
<sub>For these pictures the scan files were renamed, for example to `Smith_UpperJaw.ply` or `Case01/upperjaw.ply`.</sub>

---

## Features

- **Upper, lower or both arches.** Both arches are moved together, so their bite relationship (registration) is never lost.
- **Finds the opposing jaw for you.** Open `Smith_UpperJaw.stl` and Scan2Cast spots `Smith_LowerJaw.stl` in the same folder and offers to load it too.
- **Clean, flat base.** A smooth wall is built from the ragged scan edge down to a flat base. Teeth and gums from the scan are never changed.
- **Watertight check.** Every cast is checked after it is built:
  - ✔ means it is a closed solid, ready to print.
  - Small gaps are repaired automatically.
  - Any remaining gaps are shown as red lines, and you're warned before exporting.
- **Fast, uses your whole processor.** At start it detects how many threads your CPU has and uses all of them. Both arches are built at the same time. Two scan-sized arches (about 400,000 triangles each) take about 2 seconds on a 6-core/12-thread CPU. Pressing **Generate casts** again without changing anything is instant.
- **Progress window.** Shows the percentage and current step while the casts are built, with a Cancel button.
- **Built-in tutorial.** A guided tour explains every control the first time you open the app. Press **?** to see it again, or hover over any control for a short note.
- **Hollow casts that save resin.** Tick **Hollow cast** to get a shell with even walls (1.5–5 mm, default 2 mm), open underneath. The outside stays exactly the same. Drain holes (1–4, default 2) stop it sealing against the build plate.
- **Text on the casts.** Write a patient name, a case number or any sentence, in English or Arabic, raised or engraved. Drag it anywhere on the upper cast, the lower cast or both. It's part of the exported STL.
- **Two export orientations:** print-ready (base flat on the build plate, teeth up) or the closed-bite position.
- **Research mode.** Cast every scan in a folder with one set of settings, and get a results table and a picture of each case. See [Research mode](#research-mode-a-whole-folder).

## A quick tour

### From an open scan to a closed cast

Your scanner exports an open, ragged shell. Scan2Cast closes it with a clean wall and a flat base. The teeth and gums stay exactly as scanned, and so does the bite between the arches.

<img src="docs/before-after.png" alt="An open scan on the left, the finished closed cast on the right" width="900">

### Hollow casts that save resin

Tick **Hollow cast** and each cast becomes a shell with an even wall (2 mm by default), open underneath. Small half-circle drain holes at the two back ends let resin flow in and out while it prints. Here the lower cast is seen from below, with the upper hidden, next to the settings that appear.

<img src="docs/hollow.png" alt="A hollow lower cast seen from below, with its drain holes, next to the hollow settings" width="900">

Cut in half, the wall is easy to see:

<img src="docs/hollow-cutaway.png" alt="A hollow cast cut in half, showing the even wall" width="700">

### Text on the casts

Write a name, a case number or anything else, in English or Arabic, raised or engraved. Drag it anywhere on either cast, or place it with the buttons. The selected text has a blue frame.

<img src="docs/text.png" alt="The Text on casts panel, with raised and engraved text on the casts" width="900">

<img src="docs/text-closeups.png" alt="Close-ups of raised Arabic text and engraved English text" width="900">

### Ready for your slicer

Export gives one STL per cast, with the text merged in. These are the exported files loaded back in, each standing on its flat base.

<img src="docs/export.png" alt="The two exported casts standing on a build plate" width="800">

### A whole folder at once: Research mode

Choose a folder of scans and where to save, set the casts up once, and press **Start**. It finds the pairs, the single jaws and the files with no jaw in their name.

<img src="docs/research.png" alt="The Research mode window after a run" width="480">

Each run saves your subfolders and file names, with one line per jaw in `results.csv`. These are its main columns:

<img src="docs/research-results.png" alt="The results table of a run and the files it saved" width="800">

It also draws a picture of every case, from above and below, so you can look through a big run quickly:

<img src="docs/research-picture.png" alt="The picture of one case, both casts from above and from below" width="900">

### Built-in tutorial

A guided tour explains every control the first time you open the app. Press **?** to see it again.

<img src="docs/tutorial.png" alt="The built-in tutorial explaining the Text on casts panel" width="900">

## Install

You need **Python 3.12** (64-bit). It was tested on Windows 10 and should also work on macOS and Linux.

```powershell
git clone https://github.com/elgntl/scan2cast.git
cd scan2cast
python -m venv scan2cast_env
scan2cast_env\Scripts\activate          # macOS/Linux: source scan2cast_env/bin/activate
pip install -r requirements.txt
```

## Run

```powershell
python scan2cast.py
```

## How to use

1. **Load scans:** press **Open upper arch…** and/or **Open lower arch…**.
   - Accepted formats are STL, PLY, OBJ and OFF.
   - If the matching scan for the other jaw is in the same folder, you'll be asked whether to load it too.
   - If the upper arch isn't shown above the lower one, press **Flip up/down**.
2. **Cast settings:** adjust them if needed (see below).
3. **Generate casts:** a progress window shows how far along it is. When it finishes, the **Status** panel shows for each cast:
   - whether it is watertight
   - its volume
   - its size
4. **Text on casts** (optional): press **+ Add text** and type. See [Writing on the casts](#writing-on-the-casts).
5. **Export:** press **Export STL files…** and pick a name such as `Smith.stl`. You get `Smith_upper.stl` and `Smith_lower.stl`. Export never replaces one of the scans you opened, and asks before it replaces an older export. If you change a setting after generating, the button waits until you press **Regenerate**, so a file always matches the settings on screen.

### Settings

| Setting | What it does | Default |
|---|---|---|
| **Base thickness** | How thick the flat base is, measured below the lowest point of the scan. | 8 mm |
| **Trim height** | Cuts away scan material below this height, measured up from the lowest point. 0 means no trim. | 0 mm |
| **Base smoothing** | How smooth and rounded the outline of the base wall is, from 2 to 20 mm. It only affects the new base, never the teeth. | 4 mm |
| **Hollow cast** | On: each cast is a shell, open underneath, that prints with much less resin. Off: solid casts. | Off |
| **Wall thickness** | How thick the walls of a hollow cast are, from 1.5 to 5 mm. Thinner saves more resin. | 2 mm |
| **Max inside smoothing** | The most the inside of a hollow cast is rounded, from 0 to 6 mm, like a ball of that size rolled around inside it. The inside stops copying the teeth. Narrow parts, such as the front of the arch, automatically use a smaller ball so the hollow continues all the way round. The wall only gets thicker where it rounds, never thinner. 0 = an even wall that follows the teeth. | 3 mm |
| **Drain holes** | Small half-circle arches cut through the base wall of a hollow cast, open right down to the bottom edge, so it doesn't seal against the build plate like a suction cup. Resin drains from the very first printed layer. | On |
| **Number of holes** | 1 to 4. 2 = one at each back end of the arch; 3 and 4 add holes on the cheek side, halfway to the front. A separate part of the hollow that none of them reaches gets a hole of its own (up to 4 in all). If there is no room for the number you asked for, fewer are cut, and the status says so. | 2 |
| **Hole size** | How wide each drain hole is at the bottom, from 1.5 to 4 mm. It is a half circle, so it is half as tall. | 4 mm |
| **Min. gap between** | The smallest free space between two holes, from 2 to 25 mm, so they are never cut next to each other. | 8 mm |
| **Print orientation** | On: each cast stands on its base at height 0, ready to print. Off: both casts stay in the closed-bite position. | Off |

### Writing on the casts

| Control | What it does | Default |
|---|---|---|
| **Upper / Lower / Both** | Which cast the text goes on. With Both, each copy can still be moved or turned on its own. | |
| **Position** | Drag the text with the mouse (hold it near the left or right edge of the view and the cast turns, to reach the sides and back), press **Click on the cast to place**, or use a ready spot: Front, Back, Left or Right (the patient's). | Front |
| **Nudge** | Moves the text 0.5 mm at a time. | |
| **Rotate** | Turns the text. | 0° |
| **Raised / Engraved** | Letters stick out of the cast, or are cut into it. | Raised |
| **Size** | Height of the letters, 2 to 15 mm. | 4 mm |
| **Depth** | How far the letters stick out or cut in, 0.2 to 2 mm. | 0.6 mm |

On a hollow cast, engraving always leaves at least 1 mm of wall. Text stays on the outside of the cast: it can't go underneath, inside the hollow or into a drain hole. You're warned if a text is on the teeth or over a drain hole. Texts stay in place when you Generate again, and are removed when you open another scan.

### File names that are matched automatically

When you open one jaw, Scan2Cast looks in the same folder for a file with the same name where only the jaw word is swapped:

| Upper | Lower |
|---|---|
| `…upper…`, `…UpperJaw…` | `…lower…`, `…LowerJaw…` |
| `…maxillary…`, `…maxilla…` | `…mandibular…`, `…mandible…` |
| `…_u` | `…_l` |

The rest of the name has to match, so `Smith_upper.stl` is never paired with `Jones_lower.stl`. You're always asked before anything extra is loaded.

### Research mode (a whole folder)

Press **Research mode (whole folder)…**, choose the folder with the scans and where to save, check the settings (they start from the ones in the main window) and press **Start**.

- **Every scan file is used:** STL, PLY, OBJ and OFF, in the folder and its subfolders. An upper and a lower in the same folder with matching names are built together, so the bite is kept. Any other file is built on its own, including one whose name doesn't say upper or lower.
- **Same name in two file types** (`scan1.stl` and `scan1.ply`): save both (`scan1.stl` and `scan1_ply.stl`) or only the first (STL, then PLY, OBJ, OFF).
- **Your scans are only read.** The save folder has to be outside the scans folder.

Each run makes its own dated folder:

```
run_2026-12-22_1430/
├─ Case01/upperjaw.stl        your subfolders and file names, as .stl
├─ Case01/lowerjaw.stl
├─ Case02/scan1.stl
├─ pictures/                  one picture per case, seen from above and below
├─ results.csv                one line per jaw
└─ settings.json              the settings used
```

`results.csv` has for each jaw: status (`ok`, `warning`, `failed` or `not built`), solid or hollow, watertight, size in mm, resin volume in ml, drain holes asked, cut and verified, time and notes. Look through the pictures and every `warning` and `failed` line before using the casts: nobody watched them being made.

- A cast that can't be hollowed is saved solid and marked. A cast that isn't watertight is saved and marked. A file that can't be cast at all (broken, or already closed) is listed as `failed` with the reason.
- **Cancel** keeps the cases already finished.
- **Rename to Case_001, Case_002 …** keeps the real names out of the casts, table and pictures. `names_key.csv` says which is which, so keep it private.
- Text on casts isn't added in research mode.

### 3D view controls

| Action | Control |
|---|---|
| Rotate | Left-drag |
| Zoom | Scroll, or right-drag |
| Move | Middle-drag, or Shift + left-drag |
| See the other side (e.g. inside a hollow cast) | **Look underneath** button |

### Printing hollow casts

A hollow cast printed flat on the build plate would seal against the plate like a suction cup and trap liquid resin inside. **Drain holes** (on by default) let resin flow in and out while it prints. After printing, rinse the inside well and check the holes are clear before curing. If you'd rather add holes in your slicer, untick **Drain holes**.

## Build a standalone Windows app

To share Scan2Cast with someone who doesn't have Python installed:

```powershell
scan2cast_env\Scripts\activate
build_exe.bat
```

The app is created in `dist\Scan2Cast\Scan2Cast.exe`. Zip the whole `dist\Scan2Cast` folder to share it.

## Troubleshooting

| Problem | Fix |
|---|---|
| "No open boundary found" | The scan is already a closed solid, or it is empty. Scan2Cast needs the open scan exported by the scanner. |
| "Trim height … removes the whole scan" | The trim height is larger than the scan is tall. Lower it. |
| Cast is ✖ not watertight | Try a different **Base smoothing** or **Trim height**. The gaps are shown in red. If it persists, repair the scan in your scanner software or in Meshmixer and try again. |
| The two arches are far apart, or a warning says they don't share a coordinate system | Export both arches from the same scanner case without moving them, so they keep their bite position. |
| Upper arch is shown below the lower one | Press **Flip up/down**. |
| "Wall thickness … is too thick for this cast" | The cast is too thin to hold a hollow with that wall. Use a thinner wall or a thicker base. |

## How it works

1. **Load:** each scan is loaded, and only its largest connected piece is kept, which removes floating debris.
2. **Align:** both arches go into one shared frame found by principal-component analysis. The thinnest direction becomes the biting (Z) axis, and the upper arch is placed above the lower one. Because both arches use the same transform, the bite is kept.
3. **Build the cast:** working with the teeth facing up, the scan's open edge is found.
   - A wall is built from that edge downwards, through gradually smoothed and evenly resampled rings, to a flat, triangulated base.
   - Small holes inside the scan are filled.
4. **Hollow (optional):** the outside surface is kept as it is. The cast is filled into a fine 3D grid (cubes of about 0.25 mm). Each cube's depth below the outside is measured, and the inside surface is drawn where that depth equals the wall thickness, so the wall can't fold through itself. **Max inside smoothing** then keeps only the part of the hollow a ball of that radius can reach, which rounds off the bumps the teeth would leave. Where the hollow is too narrow for that ball, smaller balls (2.5 mm down to 0.5 mm) are tried. A newly reached area is only added if it continues down to the open bottom, like the front of an arch; dents hanging from the roof stay filled. Finally the inside surface is smoothed without shrinking it, which removes the steps of the grid. Both surfaces are cut at the base and joined by a flat ring, which leaves the cast open underneath. Points closer than 1 micron are welded, so the shell stays watertight after it is saved as STL.
5. **Drain holes (optional, hollow casts only):** the cast is sliced just above the bottom to find the hollow and the outside wall. Half-circle arches are cut straight from the hollow out through the wall, with nothing under them: first at the two back ends of the arch, then on the cheek side, each at least the minimum gap away from the others and clear of the scan. Each one is checked to run open from the hollow to the outside at four heights above the plate, and left out if it doesn't. The saved STL is read back and the holes are checked again, because added text could change them.
6. **Check:** each cast is tested for watertightness, consistent face orientation and positive volume, and repaired automatically if needed.

The geometry code is in `scan2cast_core.py`, with no GUI code. The app window is in `scan2cast.py`. Research mode is in `scan2cast_batch.py` (no GUI code) and `scan2cast_batch_ui.py` (its window).

## Development

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

The tests use synthetic arch shapes, so no patient data is needed or stored in the repository. The `.gitignore` blocks mesh files (`*.stl`, `*.ply`, `*.obj`, …) so scans can't be committed by accident.

## Dependencies

Pinned versions are in [`requirements.txt`](requirements.txt).

| Package | Used for |
|---|---|
| [numpy](https://numpy.org) | Array math |
| [scipy](https://scipy.org) | Smoothing the base outline |
| [trimesh](https://trimesh.org) | Loading, editing, checking and exporting meshes |
| [networkx](https://networkx.org) | Needed by trimesh to find scan edges and fix face orientation |
| [shapely](https://shapely.readthedocs.io) | Needed by trimesh for the trim cut; placing drain holes |
| [manifold3d](https://github.com/elalish/manifold) | Cutting drain holes (clean, watertight cuts) |
| [edt](https://github.com/seung-lab/euclidean-distance-transform-3d) | Fast 3D distance measurement for hollow casts, on all CPU threads |
| [mapbox_earcut](https://github.com/skogler/mapbox_earcut_python) | Triangulating the flat base |
| [PySide6](https://doc.qt.io/qtforpython-6/) | The app window (Qt) |
| [pyvista](https://pyvista.org), [pyvistaqt](https://qtdocs.pyvista.org), [vtk](https://vtk.org) | The 3D view |

Development only, in [`requirements-dev.txt`](requirements-dev.txt):

| Package | Used for |
|---|---|
| pytest | Running the tests |
| pyinstaller | Building the standalone Windows app |

## Disclaimer

Scan2Cast is a helper tool, not a certified medical device. Always check every cast before using it clinically.
