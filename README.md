# Scan2Cast

A desktop app that turns 3D intraoral scans into printable dental casts. The steps are easy to follow and save time compared with building the base by hand.

Open the upper and/or lower arch scan, press **Generate casts** and export watertight STL files. They are ready for your slicer, with a flat base and the bite between the arches kept.

**[⬇ Download Scan2Cast 1.7 for Windows](https://github.com/elgntl/scan2cast/releases/download/v1.7/Scan2CastV1.7.zip)** (zip, about 200 MB, no Python needed). Unzip it and run `Scan2Cast.exe`.

Free for non-commercial use. [Commercial use needs a license](#license).

![Scan2Cast with an upper and a lower cast](docs/hero.png)
<sub>For these pictures the scan files were renamed, for example to `Smith_UpperJaw.ply` or `Case01/upperjaw.ply`.</sub>

## Contents

- [What it can do](#what-it-can-do)
- [How to use](#how-to-use)
- [Hollow casts and drain holes](#hollow-casts-and-drain-holes)
- [Text on the casts](#text-on-the-casts)
- [Research mode (a whole folder)](#research-mode-a-whole-folder)
- [Troubleshooting](#troubleshooting)
- [Technical details](#technical-details)
- [Run from source and development](#run-from-source-and-development)
- [License](#license)
- [Disclaimer](#disclaimer)

## What it can do

- **Upper, lower or both arches.** Both arches are moved together, so their bite relationship (registration) is never lost.
- **Finds the opposing jaw for you.** Open `Smith_UpperJaw.stl` and Scan2Cast spots `Smith_LowerJaw.stl` in the same folder and offers to load it too ([which names match](#file-names-that-are-matched-automatically)).
- **Clean, flat base.** A smooth wall is built from the ragged scan edge down to a flat base. Teeth and gums from the scan are never changed.
- **Watertight check.** Every cast is checked after it is built:
  - ✔ means it is a closed solid, ready to print.
  - Small gaps are repaired automatically.
  - Any remaining gaps are shown as red lines, and you're warned before exporting.
- **[Hollow casts](#hollow-casts-and-drain-holes)** that save resin, with drain holes.
- **[Text on the casts](#text-on-the-casts)**, in English or Arabic, raised or engraved.
- **Two export orientations:** print-ready (base flat on the build plate, teeth up) or the closed-bite position.
- **[Research mode](#research-mode-a-whole-folder):** cast a whole folder of scans with one set of settings.
- **Fast,** and it uses your whole processor ([speed](#speed)).

## How to use

Your scanner exports an open, ragged shell. Scan2Cast closes it with a clean wall and a flat base. The teeth and gums stay exactly as scanned, and so does the bite between the arches.

<img src="docs/before-after.png" alt="An open scan on the left, the finished closed cast on the right" width="900">

### 1. Load the scans

Press **Open upper arch…** and/or **Open lower arch…**.

- Accepted formats are STL, PLY, OBJ and OFF.
- If the matching scan for the other jaw is in the same folder, you'll be asked whether to load it too.
- If the upper arch isn't shown above the lower one, press **Flip up/down**.

### 2. Set up and generate

Adjust the settings if needed, then press **Generate casts**. A progress window shows the percentage and the current step, with a Cancel button.

| Setting | What it does | Default |
|---|---|---|
| **Base thickness** | How thick the flat base is, measured below the lowest point of the scan. | 8 mm |
| **Trim height** | Cuts away scan material below this height, measured up from the lowest point. 0 means no trim. | 0 mm |
| **Base smoothing** | How smooth and rounded the outline of the base wall is, from 2 to 20 mm. It only affects the new base, never the teeth. | 4 mm |
| **Hollow cast** | Makes a shell instead of a solid cast. See [Hollow casts](#hollow-casts-and-drain-holes). | Off |

When it finishes, the **Status** panel shows for each cast:

- whether it is watertight
- whether it is solid or hollow, and how many drain holes it has
- its size
- any warnings

### 3. Add text (optional)

Press **+ Add text** and type. See [Text on the casts](#text-on-the-casts).

### 4. Export

Press **Export STL files…** and pick a name such as `Smith.stl`. You get `Smith_upper.stl` and `Smith_lower.stl`, with the text merged in.

- **Print orientation** on: each cast stands on its base at height 0, ready to print. Off (the default): both casts stay in the closed-bite position.
- Export never replaces one of the scans you opened, and asks before it replaces an older export.
- If you change a setting after generating, the button waits until you press **Regenerate**, so a file always matches the settings on screen.

These are exported files loaded back in, each standing on its flat base:

<img src="docs/export.png" alt="The two exported casts standing on a build plate" width="800">

### 3D view and help

| Action | Control |
|---|---|
| Rotate | Left-drag |
| Zoom | Scroll, or right-drag |
| Move | Middle-drag, or Shift + left-drag |
| See the other side (e.g. inside a hollow cast) | **Look underneath** button |

A guided tour explains every control the first time you open the app. Press **?** to see it again, or hover over any control for a short note.

<img src="docs/tutorial.png" alt="The built-in tutorial explaining the Text on casts panel" width="900">

## Hollow casts and drain holes

Tick **Hollow cast** and each cast becomes a shell with even walls, open underneath, that prints with much less resin. The outside stays exactly the same. Small half-circle drain holes at the two back ends let resin flow in and out while it prints.

Here the lower cast is seen from below, with the upper hidden, next to the settings that appear:

<img src="docs/hollow.png" alt="A hollow lower cast seen from below, with its drain holes, next to the hollow settings" width="900">

Cut in half, the wall is easy to see:

<img src="docs/hollow-cutaway.png" alt="A hollow cast cut in half, showing the even wall" width="700">

### Hollow settings

| Setting | What it does | Default |
|---|---|---|
| **Wall thickness** | How thick the walls are, from 1.5 to 5 mm. Thinner saves more resin. | 2 mm |
| **Max inside smoothing** | How much the inside is rounded, from 0 to 6 mm. | 3 mm |
| **Drain holes** | Cuts holes so the cast doesn't seal against the build plate. | On |
| **Number of holes** | 1 to 4. | 2 |
| **Hole size** | How wide each hole is at the bottom, from 1.5 to 4 mm. | 4 mm |
| **Min. gap between** | The smallest free space between two holes, from 2 to 25 mm, so they are never cut next to each other. | 8 mm |

**Max inside smoothing** works like a ball of that size rolled around inside the cast:

- The inside stops copying the teeth.
- Narrow parts, such as the front of the arch, automatically use a smaller ball, so the hollow continues all the way round.
- The wall only gets thicker where it rounds, never thinner.
- 0 gives an even wall that follows the teeth.

**Drain holes** are small half-circle arches cut through the base wall, open right down to the bottom edge. Resin drains from the very first printed layer.

- A hole is a half circle, so it is half as tall as it is wide.
- 2 holes: one at each back end of the arch. 3 and 4 add holes on the cheek side, halfway to the front.
- A separate part of the hollow that none of them reaches gets a hole of its own (up to 4 in all).
- If there is no room for the number you asked for, fewer are cut, and the status says so.

### Printing hollow casts

A hollow cast printed flat on the build plate would seal against the plate like a suction cup and trap liquid resin inside. **Drain holes** let resin flow in and out while it prints. After printing, rinse the inside well and check the holes are clear before curing. If you'd rather add holes in your slicer, untick **Drain holes**.

## Text on the casts

Write a patient name, a case number or any sentence, in English or Arabic, raised or engraved. Put it on the upper cast, the lower cast or both. It's part of the exported STL. The selected text has a blue frame.

<img src="docs/text.png" alt="The Text on casts panel, with raised and engraved text on the casts" width="900">

<img src="docs/text-closeups.png" alt="Close-ups of raised Arabic text and engraved English text" width="900">

| Control | What it does | Default |
|---|---|---|
| **Upper / Lower / Both** | Which cast the text goes on. With Both, each copy can still be moved or turned on its own. | |
| **Position** | Drag the text with the mouse, press **Click on the cast to place**, or use a ready spot: Front, Back, Left or Right (the patient's). | Front |
| **Nudge** | Moves the text 0.5 mm at a time. | |
| **Rotate** | Turns the text. | 0° |
| **Raised / Engraved** | Letters stick out of the cast, or are cut into it. | Raised |
| **Size** | Height of the letters, 2 to 15 mm. | 4 mm |
| **Depth** | How far the letters stick out or cut in, 0.2 to 2 mm. | 0.6 mm |

Good to know:

- While dragging, hold the text near the left or right edge of the view and the cast turns, to reach the sides and back.
- On a hollow cast, engraving always leaves at least 1 mm of wall.
- Text stays on the outside of the cast: it can't go underneath, inside the hollow or into a drain hole.
- You're warned if a text is on the teeth or over a drain hole.
- Texts stay in place when you Generate again, and are removed when you open another scan.

## Research mode (a whole folder)

Research mode casts every scan in a folder with one set of settings, and gives you a results table and a picture of each case.

Press **Research mode (whole folder)…**, choose the folder with the scans and where to save, check the settings (they start from the ones in the main window) and press **Start**.

<img src="docs/research.png" alt="The Research mode window after a run" width="480">

### Which files are used

- **Every scan file:** STL, PLY, OBJ and OFF, in the folder and its subfolders.
- An upper and a lower in the same folder with matching names are built together, so the bite is kept.
- Any other file is built on its own, including one whose name doesn't say upper or lower.
- **Same name in two file types** (`scan1.stl` and `scan1.ply`): you choose to save both (`scan1.stl` and `scan1_ply.stl`) or only the first (STL, then PLY, OBJ, OFF).
- **Your scans are only read.** The save folder has to be outside the scans folder.

### What you get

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

`results.csv` has for each jaw: status (`ok`, `warning`, `failed` or `not built`), solid or hollow, watertight, size in mm, drain holes asked, cut and verified, time and notes. These are its main columns:

<img src="docs/research-results.png" alt="The results table of a run and the files it saved" width="800">

The picture of each case lets you look through a big run quickly:

<img src="docs/research-picture.png" alt="The picture of one case, both casts from above and from below" width="900">

### Before using the casts

Look through the pictures and every `warning` and `failed` line: nobody watched the casts being made.

- A cast that can't be hollowed is saved solid and marked.
- A cast that isn't watertight is saved and marked.
- A file that can't be cast at all (broken, or already closed) is listed as `failed` with the reason.

### Other options

- **Cancel** keeps the cases already finished.
- **Rename to Case_001, Case_002 …** keeps the real names out of the casts, table and pictures. `names_key.csv` says which is which, so keep it private.
- Text on casts isn't added in research mode.

## Troubleshooting

| Problem | Fix |
|---|---|
| "No open boundary found" | The scan is already a closed solid, or it is empty. Scan2Cast needs the open scan exported by the scanner. |
| "Trim height … removes the whole scan" | The trim height is larger than the scan is tall. Lower it. |
| Cast is ✖ not watertight | Try a different **Base smoothing** or **Trim height**. The gaps are shown in red. If it persists, repair the scan in your scanner software or in Meshmixer and try again. |
| The two arches are far apart, or a warning says they don't share a coordinate system | Export both arches from the same scanner case without moving them, so they keep their bite position. |
| Upper arch is shown below the lower one | Press **Flip up/down**. |
| "Wall thickness … is too thick for this cast" | The cast is too thin to hold a hollow with that wall. Use a thinner wall or a thicker base. |

## Technical details

### How it works

**1. Load.** Each scan is loaded, and only its largest connected piece is kept, which removes floating debris.

**2. Align.** Both arches go into one shared frame found by principal-component analysis. The thinnest direction becomes the biting (Z) axis, and the upper arch is placed above the lower one. Because both arches use the same transform, the bite is kept.

**3. Build the cast.** Working with the teeth facing up:

- The scan's open edge is found.
- A wall is built from that edge downwards, through gradually smoothed and evenly resampled rings, to a flat, triangulated base.
- Small holes inside the scan are filled.

**4. Hollow (optional).** The outside surface is kept as it is.

- The cast is filled into a fine 3D grid (cubes of about 0.25 mm).
- Each cube's depth below the outside is measured, and the inside surface is drawn where that depth equals the wall thickness, so the wall can't fold through itself.
- **Max inside smoothing** then keeps only the part of the hollow a ball of that radius can reach, which rounds off the bumps the teeth would leave.
- Where the hollow is too narrow for that ball, smaller balls (2.5 mm down to 0.5 mm) are tried. A newly reached area is only added if it continues down to the open bottom, like the front of an arch; dents hanging from the roof stay filled.
- The inside surface is smoothed without shrinking it, which removes the steps of the grid.
- Both surfaces are cut at the base and joined by a flat ring, which leaves the cast open underneath.
- Points closer than 1 micron are welded, so the shell stays watertight after it is saved as STL.

**5. Drain holes (optional, hollow casts only).**

- The cast is sliced just above the bottom to find the hollow and the outside wall.
- Half-circle arches are cut straight from the hollow out through the wall, with nothing under them: first at the two back ends of the arch, then on the cheek side, each at least the minimum gap away from the others and clear of the scan.
- Each one is checked to run open from the hollow to the outside at four heights above the plate, and left out if it doesn't.
- The saved STL is read back and the holes are checked again, because added text could change them.

**6. Check.** Each cast is tested for watertightness, consistent face orientation and positive volume, and repaired automatically if needed.

### File names that are matched automatically

When you open one jaw, Scan2Cast looks in the same folder for a file with the same name where only the jaw word is swapped:

| Upper | Lower |
|---|---|
| `…upper…`, `…UpperJaw…` | `…lower…`, `…LowerJaw…` |
| `…maxillary…`, `…maxilla…` | `…mandibular…`, `…mandible…` |
| `…_u` | `…_l` |

The rest of the name has to match, so `Smith_upper.stl` is never paired with `Jones_lower.stl`. You're always asked before anything extra is loaded.

### Speed

- At start Scan2Cast detects how many threads your CPU has and uses all of them.
- Both arches are built at the same time.
- Two scan-sized arches (about 400,000 triangles each) take about 2 seconds on a 6-core/12-thread CPU.
- Pressing **Generate casts** again without changing anything is instant.

### Code layout

| File | What is in it |
|---|---|
| `scan2cast_core.py` | The geometry, with no GUI code |
| `scan2cast.py` | The app window |
| `scan2cast_batch.py` | Research mode, with no GUI code |
| `scan2cast_batch_ui.py` | The Research mode window |

### Dependencies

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

## Run from source and development

### Install and run

You need **Python 3.12** (64-bit). It was tested on Windows 10 and should also work on macOS and Linux.

```powershell
git clone https://github.com/elgntl/scan2cast.git
cd scan2cast
python -m venv scan2cast_env
scan2cast_env\Scripts\activate          # macOS/Linux: source scan2cast_env/bin/activate
pip install -r requirements.txt
python scan2cast.py
```

### Build the Windows app yourself

```powershell
scan2cast_env\Scripts\activate
build_exe.bat
```

The app is created in `dist\Scan2Cast\Scan2Cast.exe`. Zip the whole `dist\Scan2Cast` folder to share it.

### Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

The tests use synthetic arch shapes, so no patient data is needed or stored in the repository. The `.gitignore` blocks mesh files (`*.stl`, `*.ply`, `*.obj`, …) so scans can't be committed by accident.

## License

Scan2Cast is **free for non-commercial use** under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). That covers personal study and hobby use, and use by universities, schools, public research, charities, public health organizations and government bodies.

**Commercial use needs a commercial license**, for example in a company, a private clinic or a dental lab, or in a product or service you sell. To get one, contact me on LinkedIn: [linkedin.com/in/elgntl](https://www.linkedin.com/in/elgntl/).

The license covers Scan2Cast itself. The [libraries it uses](#dependencies) keep their own licenses.

## Disclaimer

Scan2Cast is a helper tool, not a certified medical device. Always check every cast before using it clinically.
