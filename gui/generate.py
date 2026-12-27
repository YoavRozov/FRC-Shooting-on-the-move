"""Choose ranges, see the cost, and generate a dataset."""
import json
import shutil
import sys
import time
from pathlib import Path

from PySide6.QtCore import QProcess, QTimer, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar,
    QPushButton, QVBoxLayout, QWidget)

from frc_shot_sim.simulate import estimate, partial_path
from frc_shot_sim.sweep import Axis, Physics, Sweep

DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / 'frc_shots_custom.h5'
AXES = (  # field, label, unit, lowest, highest
    ('exit_velocity', 'Exit speed', ' m/s', 0.1, 40),
    ('hood_angle', 'Hood angle', '°', 0, 90),
    ('turret_angle', 'Turret angle', '°', -180, 180),
    ('distance', 'Distance to hoop', ' m', 0, 20),
    ('robot_velocity', 'Robot speed', ' m/s', 0, 10),
    ('robot_heading', 'Robot direction', '°', -180, 180),
)
QUICK = {'exit_velocity': Axis(6, 15, 0.3), 'hood_angle': Axis(40, 80, 4), 'turret_angle': Axis(-80, 80, 4),
         'distance': Axis(1, 7, 0.5), 'robot_velocity': Axis(0, 4, 1), 'robot_heading': Axis(-180, 150, 30)}


def format_time(seconds):
    if seconds < 60:
        return f'{max(1, round(seconds))} s'
    if seconds < 3600:
        return f'{seconds / 60:.0f} min'
    return f'{seconds / 3600:.1f} hours'


def format_size(size):
    return f'{size / 1e9:.1f} GB' if size >= 1e9 else f'{size / 1e6:.0f} MB'


class GenerateTab(QWidget):
    generated = Signal(str)

    def __init__(self):
        super().__init__()
        self.process = None
        self.cancelled = False
        self.guess = None
        self.axis_boxes = {}
        ranges = QGroupBox('Ranges to simulate')
        grid = QGridLayout(ranges)
        for column, title in enumerate(('', 'From', 'To', 'Step', 'Values')):
            grid.addWidget(QLabel(title), 0, column)
        for row, (name, label, unit, low, high) in enumerate(AXES, 1):
            grid.addWidget(QLabel(label), row, 0)
            boxes = [self._box(low, high, unit), self._box(low, high, unit), self._box(0.01, high - low, unit)]
            for column, (box, part) in enumerate(zip(boxes, ('from', 'to', 'step')), 1):
                box.setAccessibleName(f'{label} {part}')
                grid.addWidget(box, row, column)
            count = QLabel()
            grid.addWidget(count, row, 4)
            self.axis_boxes[name] = (*boxes, count)
        full, quick = QPushButton('Full sweep'), QPushButton('Quick test')
        full.clicked.connect(lambda: self.set_sweep(Sweep()))
        quick.clicked.connect(lambda: self.set_sweep(Sweep(**QUICK)))
        presets = QHBoxLayout()
        presets.addWidget(QLabel('Presets:'))
        presets.addWidget(full)
        presets.addWidget(quick)
        presets.addStretch()
        grid.addLayout(presets, len(AXES) + 1, 0, 1, 5)

        physics = QGroupBox('Physics')
        physics_row = QHBoxLayout(physics)
        self.drag, self.magnus = self._box(0, 2, ''), self._box(0, 2, '')
        for label, box in (('Drag coefficient', self.drag), ('Magnus coefficient', self.magnus)):
            box.setAccessibleName(label)
            physics_row.addWidget(QLabel(label))
            physics_row.addWidget(box)
        physics_row.addStretch()

        output = QGroupBox('Save as')
        output_row = QHBoxLayout(output)
        self.output = QLineEdit(str(DEFAULT_OUTPUT))
        self.output.setAccessibleName('Output file')
        browse = QPushButton('Browse…')
        browse.clicked.connect(self._browse)
        output_row.addWidget(self.output)
        output_row.addWidget(browse)

        self.estimate_label = QLabel()
        self.estimate_label.setWordWrap(True)
        self.estimate_label.setStyleSheet('font-size: 15px')
        self.start_button, self.cancel_button = QPushButton('Generate'), QPushButton('Cancel')
        self.start_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.cancel_button)
        buttons.addStretch()
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.inputs = (ranges, physics, output)

        column = QWidget()
        column.setMaximumWidth(860)
        layout = QVBoxLayout(column)
        for widget in (ranges, physics, output, self.estimate_label):
            layout.addWidget(widget)
        layout.addLayout(buttons)
        layout.addWidget(self.bar)
        layout.addWidget(self.status)
        layout.addStretch()
        outer = QHBoxLayout(self)
        outer.addWidget(column)
        outer.addStretch()

        self.timer = QTimer(self, singleShot=True, interval=300)
        self.timer.timeout.connect(self.update_estimate)
        self.set_sweep(Sweep(**QUICK))

    def _box(self, low, high, unit):
        box = QDoubleSpinBox()
        box.setDecimals(2)
        box.setRange(low, high)
        box.setSuffix(unit)
        box.valueChanged.connect(self._changed)
        return box

    def _browse(self):
        path, _ = QFileDialog.getSaveFileName(
            self, 'Save dataset as', self.output.text(), 'Shot datasets (*.h5)',
            options=QFileDialog.Option.DontConfirmOverwrite)  # start() asks
        if path:
            self.output.setText(path)

    def set_sweep(self, sweep):
        for name, (start, stop, step, _) in self.axis_boxes.items():
            axis = getattr(sweep, name)
            for box, value in ((start, axis.start), (stop, axis.stop), (step, axis.step)):
                box.setValue(value)
        self.drag.setValue(sweep.physics.drag)
        self.magnus.setValue(sweep.physics.magnus)

    def sweep(self):
        """The chosen sweep. Raises ValueError if a range is backwards."""
        axes = {}
        for (name, label, *_), (start, stop, step, _) in zip(AXES, self.axis_boxes.values()):
            if stop.value() < start.value():
                raise ValueError(f'{label}: "To" is below "From".')
            axes[name] = Axis(start.value(), stop.value(), step.value())
        return Sweep(**axes, physics=Physics(drag=self.drag.value(), magnus=self.magnus.value()))

    def _changed(self):
        if not hasattr(self, 'timer'):
            return
        self.guess = None
        self.start_button.setEnabled(False)
        for start, stop, step, count in self.axis_boxes.values():
            backwards = stop.value() < start.value()
            count.setText('–' if backwards else str(len(Axis(start.value(), stop.value(), step.value()))))
        self.timer.start()

    def update_estimate(self):
        if self.process or not self.isVisible():
            return
        try:
            self.guess = estimate(self.sweep())
        except ValueError as error:
            self.estimate_label.setText(str(error))
            return
        guess = self.guess
        self.estimate_label.setText(
            f'<b>{guess.shots:,}</b> shots → about <b>{guess.scoring_shots:,}</b> that score, '
            f'<b>{format_time(guess.seconds)}</b> and <b>{format_size(guess.bytes)}</b>')
        self.start_button.setEnabled(True)

    def showEvent(self, event):
        super().showEvent(event)
        if self.guess is None:
            self.timer.start()

    def start(self):
        sweep = self.sweep()
        output = Path(self.output.text().strip())
        if not self.output.text().strip() or not output.is_absolute() or not output.parent.is_dir():
            QMessageBox.warning(self, 'Save as', 'Choose a file in a folder that exists.')
            return
        if output.is_dir():
            QMessageBox.warning(self, 'Save as', 'That is a folder. Add a file name.')
            return
        if self.guess and self.guess.bytes * 1.2 > shutil.disk_usage(output.parent).free:
            QMessageBox.warning(self, 'Not enough space',
                                f'This needs about {format_size(self.guess.bytes)}, more than is free on that drive.')
            return
        if output.exists() and QMessageBox.question(
                self, 'Replace dataset?', f'{output.name} already exists. Replace it when the new one is ready?'
        ) != QMessageBox.StandardButton.Yes:
            return
        self.total, self.target, self.cancelled = sweep.total_shots, output, False
        self.found = self.error = None
        self.started = time.monotonic()
        self.buffer = b''
        self.process = QProcess(self)
        self.process.setStandardErrorFile(QProcess.nullDevice())
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        self._set_running(True)
        self.status.setText('Starting…')
        self.process.start(sys.executable, [str(Path(__file__).with_name('worker.py')), sweep.to_json(), str(output)])

    def _set_running(self, running):
        for widget in self.inputs:
            widget.setEnabled(not running)
        self.start_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.bar.setValue(0)

    def _read(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        *lines, self.buffer = self.buffer.split(b'\n')
        for line in lines:
            if not line.startswith(b'{'):
                continue  # Warp's own startup messages
            message = json.loads(line)
            if 'done' in message:
                fraction = message['done'] / self.total
                elapsed = time.monotonic() - self.started
                self.bar.setValue(round(fraction * 1000))
                left = ('scoring and saving…' if fraction == 1
                        else f'about {format_time(elapsed / fraction - elapsed)} left')
                self.status.setText(f"{message['hits']:,} scoring shots so far, {left}")
            self.found = message.get('finished', self.found)
            self.error = message.get('error', self.error)

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.error = 'Could not start the simulation process.'
            self._finished()

    def _finished(self, *_):
        if self.process is None:
            return
        self._read()
        self.process.deleteLater()
        self.process = None
        self._set_running(False)
        if self.found is None:
            Path(partial_path(self.target)).unlink(missing_ok=True)
            self.status.setText('Cancelled. Nothing was saved.' if self.cancelled
                                else f"Generation failed: {self.error or 'the simulation stopped unexpectedly.'}")
        elif self.found == 0:
            self.bar.setValue(1000)
            self.status.setText(f'Done, but no shots score in these ranges. Saved to {self.target}')
        else:
            self.bar.setValue(1000)
            self.status.setText(f'Done: {self.found:,} scoring shots in '
                                f'{format_time(time.monotonic() - self.started)}. Saved to {self.target}')
            self.generated.emit(str(self.target))

    def cancel(self):
        if self.process:
            self.cancelled = True
            self.process.closeWriteChannel()  # worker.py exits when this closes

    def stop_and_wait(self):
        """For closing the app: stop, and clean up the unfinished file."""
        if self.process:
            process = self.process
            self.cancel()
            process.waitForFinished(5000)
