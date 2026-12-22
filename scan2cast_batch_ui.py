"""The Research mode window: pick a folder of scans, one set of settings, and run them all."""
from PySide6 import QtCore, QtGui, QtWidgets

import scan2cast_batch as batch
import scan2cast_core as core


class BatchWorker(QtCore.QObject):
    progress = QtCore.Signal(int, int, str)
    draw = QtCore.Signal(object, str, object)      # casts, path, where to put an error
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, source, dest, settings):
        super().__init__()
        self.args, self.stop_asked = (source, dest, settings), False

    @QtCore.Slot()
    def run(self):
        try:
            result = batch.run_batch(*self.args, progress=self.progress.emit,
                                     should_stop=lambda: self.stop_asked, picture=self.picture)
        except Exception as e:  # noqa: BLE001 - shown to the user
            self.failed.emit(str(e) or type(e).__name__)
        else:
            self.done.emit(result)

    def picture(self, casts, path):
        """Pictures are drawn by the window's own thread (the 3D library needs that)."""
        said = {}
        self.draw.emit(casts, path, said)          # waits until it is drawn
        if "error" in said:
            raise said["error"]


class ResearchDialog(QtWidgets.QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Research mode")
        self.setMinimumWidth(560)
        self.running = False
        self.result = None
        self._thread = self._worker = None
        self._close_after = False
        lay = QtWidgets.QVBoxLayout(self)
        lay.setSpacing(10)
        intro = QtWidgets.QLabel("Make casts from every scan in a folder with the same settings. "
                                 "Your scans are only read, never changed.", wordWrap=True,
                                 objectName="hint")
        lay.addWidget(intro)

        folders = QtWidgets.QFormLayout()
        self.source = QtWidgets.QLineEdit()
        self.source.setPlaceholderText("Folder with the scans (subfolders are included)")
        self.source.editingFinished.connect(self.refresh_found)
        self.dest = QtWidgets.QLineEdit()
        self.dest.setPlaceholderText("Where to save: each run gets its own dated folder")
        self.b_source = QtWidgets.QPushButton("Browse…")
        self.b_dest = QtWidgets.QPushButton("Browse…")
        self.b_source.clicked.connect(lambda: self._browse(self.source))
        self.b_dest.clicked.connect(lambda: self._browse(self.dest))
        for label, edit, button in (("Scans folder", self.source, self.b_source),
                                    ("Save to", self.dest, self.b_dest)):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(button)
            folders.addRow(label, row)
        lay.addLayout(folders)
        self.found = QtWidgets.QLabel("", wordWrap=True)
        lay.addWidget(self.found)

        # the settings, starting from what the main window has
        self.options = QtWidgets.QWidget()
        opt = QtWidgets.QVBoxLayout(self.options)
        opt.setContentsMargins(0, 0, 0, 0)
        form = QtWidgets.QFormLayout()
        self.base = window._spin(1, 50, window.base.value(), window.base.toolTip())
        self.trim = window._spin(0, 100, window.trim.value(), window.trim.toolTip())
        self.smooth = window._spin(2, 20, window.smooth.value(), window.smooth.toolTip())
        form.addRow("Base thickness", self.base)
        form.addRow("Trim height", self.trim)
        form.addRow("Base smoothing", self.smooth)
        opt.addLayout(form)
        self.hollow = QtWidgets.QCheckBox("Hollow cast (saves resin)")
        self.hollow.setChecked(window.hollow_cb.isChecked())
        opt.addWidget(self.hollow)
        self.hollow_box = QtWidgets.QWidget()
        inside = QtWidgets.QFormLayout(self.hollow_box)
        inside.setContentsMargins(0, 0, 0, 0)
        self.wall = window._spin(1.5, 5, window.wall.value(), window.wall.toolTip())
        self.inner_smooth = window._spin(0, 6, window.inner_smooth.value(), window.inner_smooth.toolTip())
        self.drain = QtWidgets.QCheckBox("Drain holes")
        self.drain.setChecked(window.drain_cb.isChecked())
        self.drain_count = QtWidgets.QSpinBox()
        self.drain_count.setRange(1, core.DRAIN_MAX)
        self.drain_count.setValue(window.drain_count.value())
        self.drain_size = window._spin(1.5, 4, window.drain_size.value(), window.drain_size.toolTip())
        self.drain_gap = window._spin(2, 25, window.drain_gap.value(), window.drain_gap.toolTip())
        inside.addRow("Wall thickness", self.wall)
        inside.addRow("Max inside smoothing", self.inner_smooth)
        inside.addRow(self.drain)
        inside.addRow("Number of holes", self.drain_count)
        inside.addRow("Hole size", self.drain_size)
        inside.addRow("Min. gap between", self.drain_gap)
        opt.addWidget(self.hollow_box)
        self.hollow_box.setVisible(self.hollow.isChecked())
        self.hollow.toggled.connect(self.hollow_box.setVisible)
        self.drain.toggled.connect(self._drain_toggled)
        self._drain_toggled(self.drain.isChecked())

        self.print_cb = QtWidgets.QCheckBox("Print orientation (base flat, teeth up)")
        self.print_cb.setChecked(True)
        self.print_cb.setToolTip("Off: casts are saved in the closed-bite position.")
        opt.addWidget(self.print_cb)
        opt.addWidget(QtWidgets.QLabel("Same name in two file types (scan1.stl and scan1.ply):"))
        self.save_all = QtWidgets.QRadioButton("Save both (scan1.stl and scan1_ply.stl)")
        self.only_first = QtWidgets.QRadioButton("Only the first (STL, then PLY, OBJ, OFF)")
        self.save_all.setChecked(True)
        types = QtWidgets.QButtonGroup(self)
        types.addButton(self.save_all)
        types.addButton(self.only_first)
        self.only_first.toggled.connect(self.refresh_found)
        opt.addWidget(self.save_all)
        opt.addWidget(self.only_first)
        self.rename = QtWidgets.QCheckBox("Rename to Case_001, Case_002 … (hides the real names)")
        self.rename.setToolTip("The casts, table and pictures carry only the new names. names_key.csv\n"
                               "says which is which: keep it private.")
        opt.addWidget(self.rename)
        lay.addWidget(self.options)

        self.bar = QtWidgets.QProgressBar()
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.summary = QtWidgets.QLabel("", wordWrap=True)
        self.summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay.addWidget(self.summary)

        buttons = QtWidgets.QHBoxLayout()
        self.b_open = QtWidgets.QPushButton("Open results folder")
        self.b_open.setEnabled(False)
        self.b_open.clicked.connect(self._open_results)
        self.b_start = QtWidgets.QPushButton("Start", objectName="primary")
        self.b_start.clicked.connect(self.start)
        self.b_cancel = QtWidgets.QPushButton("Cancel")
        self.b_cancel.setEnabled(False)
        self.b_cancel.clicked.connect(self.cancel)
        self.b_close = QtWidgets.QPushButton("Close")
        self.b_close.clicked.connect(self.close)
        buttons.addWidget(self.b_open)
        buttons.addStretch(1)
        for b in (self.b_start, self.b_cancel, self.b_close):
            b.setAutoDefault(False)          # Enter in a folder box must not start a run
            buttons.addWidget(b)
        for b in (self.b_source, self.b_dest, self.b_open):
            b.setAutoDefault(False)
        lay.addLayout(buttons)

    # ---- choices
    def _drain_toggled(self, on):
        for w in (self.drain_count, self.drain_size, self.drain_gap):
            w.setEnabled(on)

    def _browse(self, edit):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose a folder", edit.text())
        if folder:
            edit.setText(folder)
            self.refresh_found()

    def set_source(self, folder):
        self.source.setText(folder)
        self.refresh_found()

    def refresh_found(self, *_):
        folder = self.source.text().strip()
        if not folder or not QtCore.QDir(folder).exists():
            self.found.setText("")
            return
        cases, left_out = batch.find_cases(folder, self.save_all.isChecked())
        extra = f" · {len(left_out)} left out by your choice" if left_out else ""
        self.found.setText(f"Found: {batch.describe(cases)}{extra}")

    def settings(self):
        return batch.Settings(
            base=self.base.value(), trim=self.trim.value(), smooth=self.smooth.value(),
            hollow=self.hollow.isChecked(), wall=self.wall.value(),
            inner_smooth=self.inner_smooth.value(), drain=self.drain.isChecked(),
            drain_holes=self.drain_count.value(), drain_size=self.drain_size.value(),
            drain_gap=self.drain_gap.value(), print_orientation=self.print_cb.isChecked(),
            save_all_types=self.save_all.isChecked(), rename=self.rename.isChecked())

    # ---- running
    def start(self):
        if self.running:
            return
        source, dest = self.source.text().strip(), self.dest.text().strip()
        try:
            batch.check_folders(source, dest)
            if not batch.find_cases(source)[0]:
                raise ValueError("No scan files (STL, PLY, OBJ, OFF) found in that folder.")
        except (ValueError, OSError) as e:
            QtWidgets.QMessageBox.critical(self, "Research mode", str(e))
            return
        self.result = None
        self._set_running(True)
        self.summary.setText("Starting…")
        self.bar.setRange(0, 0)
        self._thread = QtCore.QThread(self)
        self._worker = BatchWorker(source, dest, self.settings())
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.draw.connect(self._draw, QtCore.Qt.BlockingQueuedConnection)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        for signal in (self._worker.done, self._worker.failed):
            signal.connect(self._thread.quit)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()

    def _set_running(self, on):
        self.running = on
        self.options.setEnabled(not on)
        for w in (self.source, self.dest, self.b_source, self.b_dest, self.b_start):
            w.setEnabled(not on)
        self.b_cancel.setEnabled(on)
        self.bar.setVisible(on)
        if on:
            self.b_open.setEnabled(False)

    def cancel(self):
        if self._worker is not None:
            self._worker.stop_asked = True
            self.summary.setText("Stopping after the current step…")
            self.b_cancel.setEnabled(False)

    @QtCore.Slot(object, str, object)
    def _draw(self, casts, path, said):
        try:
            batch.render_picture(casts, path)
        except Exception as e:  # noqa: BLE001 - noted in the results table
            said["error"] = e

    @QtCore.Slot(int, int, str)
    def _on_progress(self, done, total, name):
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.bar.setFormat(f"{done} / {total}")
        if not self._worker.stop_asked:
            self.summary.setText(f"Working on {name}…" if done < total else "Finishing…")

    @QtCore.Slot(object)
    def _on_done(self, result):
        self.result = result
        parts = [f"{result.built} cast{'s' if result.built != 1 else ''} saved"]
        if result.warnings:
            parts.append(f"{result.warnings} need a look (see results.csv)")
        if result.failed:
            parts.append(f"{result.failed} failed (see results.csv)")
        if result.not_built:
            parts.append(f"{result.not_built} not built by your choice")
        head = "Cancelled. What was finished is kept" if result.cancelled else "Finished"
        self.summary.setText(f"{head}: {' · '.join(parts)}.\n{result.run_dir}")
        self.b_open.setEnabled(True)

    @QtCore.Slot(str)
    def _on_failed(self, message):
        self.summary.setText("The run stopped.")
        QtWidgets.QMessageBox.critical(self, "Research mode", message)

    @QtCore.Slot()
    def _on_finished(self):
        self._thread.deleteLater()
        self._thread = self._worker = None
        self._set_running(False)
        if self._close_after:
            self._close_after = False
            self.close()

    def _open_results(self):
        if self.result is not None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.result.run_dir))

    # ---- closing
    def reject(self):                       # the window's X, Esc and Close all come here
        if self.running:
            self._close_after = True
            self.cancel()
            return
        super().reject()

    def stop_and_wait(self):
        """Cancel a run and wait for it, keeping the window's own events going."""
        self.cancel()
        while self.running:
            QtWidgets.QApplication.processEvents()
