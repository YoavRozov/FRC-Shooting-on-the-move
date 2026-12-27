"""How forgiving is the best shot from every distance, at every robot speed?"""
import time

import numpy as np
import pyqtgraph as pg
import warp as wp
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea, QVBoxLayout,
    QWidget)

from frc_shot_sim.live import MARGIN_ERRORS, MAX_MARGIN, allowed_error, forgiving_shot, simulate_path
from frc_shot_sim.sweep import Axis, Physics
from generate import format_time
from playground import describe_shot
from widgets import SettingsMap, SliderRow

DISTANCES = Axis(1.0, 7.0, 0.5)
SPEEDS = Axis(0.0, 4.5, 0.5)
# Left and right are mirror images, so one side is enough
DIRECTIONS = (
    ('Worst of 5 directions (quick)', (0, 45, 90, 135, 180)),
    ('All angles, −180° to 180° (worst)', tuple(range(0, 181, 5))), ('Toward the hoop (0°)', (0,)), ('Toward, diagonal (45°)', (45,)),
    ('Sideways (90°)', (90,)), ('Away, diagonal (135°)', (135,)), ('Away from the hoop (180°)', (180,)),
    ('Manual', None))
TOP_OF_SCALE = 3.0


class FeasibilityTab(QWidget):
    open_in_playground = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.results = {}  # (distance, speed, heading, physics, errors) -> ForgivingShot or None
        self.queue = []
        self.selected = None
        self.direction = QComboBox()
        for label, headings in DIRECTIONS:
            self.direction.addItem(label, headings)
        self.direction.setAccessibleName('Driving direction')
        self.heading = SliderRow('Direction (0° = toward the hoop, 90° = sideways)', -180, 180, 5, 90, '°', 0)
        self.heading.hide()
        self.errors = (SliderRow('Exit speed off by up to', 0.05, 1, 0.05, MARGIN_ERRORS[0], ' m/s', 2),
                       SliderRow('Hood angle off by up to', 0.1, 5, 0.1, MARGIN_ERRORS[1], '°'),
                       SliderRow('Turret angle off by up to', 0.1, 10, 0.1, MARGIN_ERRORS[2], '°'))
        self.drag = SliderRow('Drag coefficient', 0, 1, 0.01, Physics().drag, '', 2)
        self.magnus = SliderRow('Magnus (backspin) coefficient', 0, 1, 0.01, Physics().magnus, '', 2)
        self.button = QPushButton('Calculate')
        self.button.clicked.connect(self._toggle)
        self.bar = QProgressBar()
        self.status = QLabel()
        self.status.setWordWrap(True)
        driving = QGroupBox('Robot')
        form = QFormLayout(driving)
        form.addRow('Driving', self.direction)
        form.addRow(self.heading)
        accuracy = QGroupBox('Shooter accuracy')
        accuracy_box = QVBoxLayout(accuracy)
        for row in self.errors:
            accuracy_box.addWidget(row)
        air = QGroupBox('Physics')
        air_box = QVBoxLayout(air)
        air_box.addWidget(self.drag)
        air_box.addWidget(self.magnus)

        meaning = QGroupBox('What the numbers mean')
        text = QLabel('<b>1.0 or more</b>: the best shot scores even with all three errors above at once.<br>'
                      '<b>2.0</b>: it allows twice those errors.<br>'
                      '<b>Below 1.0</b>: it can miss; the shooter must be more accurate.<br>'
                      '<b>✕</b>: nothing scores.')
        text.setWordWrap(True)
        QVBoxLayout(meaning).addWidget(text)

        details = QGroupBox('Selected situation')
        self.details = QLabel('Click a square in the map.')
        self.details.setTextFormat(Qt.TextFormat.RichText)
        self.details.setWordWrap(True)
        self.details.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.play_button = QPushButton('Open this shot in the Playground')
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(lambda: self.open_in_playground.emit(self.selected.shot, self.physics()))
        box = QVBoxLayout(details)
        box.addWidget(self.details)
        box.addWidget(self.play_button)

        controls = QWidget()
        column = QVBoxLayout(controls)
        for widget in (driving, accuracy, meaning, details, air):
            column.addWidget(widget)
        column.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side = QWidget()
        side.setFixedWidth(340)
        side_box = QVBoxLayout(side)
        side_box.setContentsMargins(0, 0, 0, 0)
        side_box.addWidget(scroll, 1)
        for widget in (self.button, self.bar, self.status):
            side_box.addWidget(widget)
        self.map = SettingsMap('How forgiving the best shot is', 'Robot speed (m/s)', 'Distance to hoop (m)')
        self.map.marker.setSymbol('s')
        self.map.marker.setSize(34)
        self.map.picked.connect(self._picked)
        self.labels = {}
        for x in range(len(SPEEDS)):
            for y in range(len(DISTANCES)):
                label = pg.TextItem(anchor=(0.5, 0.5))
                label.setPos(SPEEDS.start + x * SPEEDS.step, DISTANCES.start + y * DISTANCES.step)
                self.map.plot.addItem(label)
                self.labels[x, y] = label
        layout = QHBoxLayout(self)
        layout.addWidget(side)
        layout.addWidget(self.map, 1)

        # One situation per tick, so the window keeps responding
        self.timer = QTimer(self, interval=0)
        self.timer.timeout.connect(self._step)
        self.direction.currentIndexChanged.connect(self._setup_changed)
        for row in (self.heading, *self.errors, self.drag, self.magnus):
            row.changed.connect(self._setup_changed)
        self._setup_changed()

    def physics(self):
        return Physics(drag=self.drag.value(), magnus=self.magnus.value())

    def _keys(self, x, y):
        """The situations behind one square."""
        speed = SPEEDS.start + x * SPEEDS.step
        headings = self.direction.currentData() or (self.heading.value(),)
        if not speed:
            headings = (0,)  # no direction when standing still
        errors = tuple(row.value() for row in self.errors)
        return [(DISTANCES.start + y * DISTANCES.step, speed, float(h), self.physics(), errors) for h in headings]

    def _setup_changed(self):
        self._stop()
        self.heading.setVisible(self.direction.currentData() is None)
        self.selected = None
        self.play_button.setEnabled(False)
        self.map.marker.clear()
        self.details.setText('Click a square in the map.')
        self.status.clear()
        self._draw()

    def _toggle(self):
        if self.queue:
            self._stop()
            self.status.setText('Stopped. Calculate continues from here.')
            self._draw()
            return
        if not wp.get_device().is_cuda:
            self.status.setText('This needs an NVIDIA GPU. Without one it would take hours.')
            return
        self.queue = [key for x, y in self.labels for key in self._keys(x, y) if key not in self.results]
        if not self.queue:
            self.status.setText('Already calculated.')
            return
        self.total = len(self.queue)
        self.started = self.drawn = time.monotonic()
        self.bar.setRange(0, self.total)
        self.button.setText('Stop')
        self.timer.start()

    def _stop(self):
        self.timer.stop()
        self.queue = []
        self.button.setText('Calculate')
        self.bar.setRange(0, 1)
        self.bar.setValue(0)

    def _step(self):
        key = self.queue.pop(0)
        *situation, errors = key
        self.results[key] = forgiving_shot(*situation, errors=errors)
        done = self.total - len(self.queue)
        self.bar.setValue(done)
        left = (time.monotonic() - self.started) / done * len(self.queue)
        self.status.setText(f'About {format_time(left)} left')
        if not self.queue:
            self._stop()
            self.bar.setValue(1)
            self.status.setText(f'Done in {format_time(time.monotonic() - self.started)}.')
        if not self.queue or time.monotonic() - self.drawn > 0.5:
            self.drawn = time.monotonic()
            self._draw()

    def _worst(self, x, y):
        """(known, least forgiving result) for one square. A result of None means nothing scores."""
        keys = self._keys(x, y)
        if any(key not in self.results for key in keys):
            return False, None
        found = [self.results[key] for key in keys]
        return True, None if None in found else min(found, key=lambda result: result.margin)

    def _draw(self):
        values = np.full((len(SPEEDS), len(DISTANCES)), np.nan)
        for (x, y), label in self.labels.items():
            known, result = self._worst(x, y)
            if result:
                values[x, y] = result.margin
                at_limit = result.margin > MAX_MARGIN - 0.05
                label.setText(f'{MAX_MARGIN:.0f}+' if at_limit else f'{result.margin:.1f}',
                              color='#14181f' if result.margin > 0.55 * TOP_OF_SCALE else '#ffffff')
            else:
                label.setText('✕' if known else '', color='#9aa4b2')
        any_known = any(self._worst(x, y)[0] for x, y in self.labels)
        self.map.show_values(SPEEDS, DISTANCES, values, (0, TOP_OF_SCALE), '' if any_known else
                             'Press Calculate to see how forgiving shooting on the move is')

    def _picked(self, speed, distance):
        x, y = int(SPEEDS.index_of(speed)), int(DISTANCES.index_of(distance))
        if (x, y) not in self.labels:
            return
        known, result = self._worst(x, y)
        speed, distance = SPEEDS.start + x * SPEEDS.step, DISTANCES.start + y * DISTANCES.step
        self.map.set_marker(speed, distance)
        self.selected = result
        self.play_button.setEnabled(result is not None)
        title = f'<b>{distance:g} m away, driving {speed:g} m/s</b><br>'
        if result is None:
            self.details.setText(title + ('Nothing scores in the worst direction.' + self._by_angle(x, y) if known
                                          else 'Not calculated yet.'))
            return
        shot, physics = result.shot, self.physics()
        several = len(self.direction.currentData() or ()) > 1
        direction = f"{'Worst direction' if several else 'Direction'}: {shot.robot_heading:.0f}°<br>" if speed else ''
        self.details.setText(
            f'{title}{direction}Exit speed {shot.exit_velocity:.1f} m/s, hood {shot.hood_angle:.0f}°, '
            f'turret {shot.turret_angle:.0f}°<br><br>'
            + describe_shot(simulate_path(shot, physics), allowed_error(shot, physics), physics)
            + self._by_angle(x, y))

    def _by_angle(self, x, y):
        """Which driving directions are good enough, when many were calculated."""
        keys = self._keys(x, y)
        if len(keys) <= 5:
            return ''
        good = [k[2] for k in keys if self.results[k] and self.results[k].margin >= 1]
        # 0 and 180 have no mirror image; every other angle counts for left and right
        share = sum(1 if angle in (0, 180) else 2 for angle in good) / (2 * len(keys) - 2)
        text = f'<br><br><b>{share:.0%} of directions</b> reach 1.0'
        if 0 < share < 1:
            runs, step = [], keys[1][2] - keys[0][2]
            for angle in good:
                if runs and angle - runs[-1][1] == step:
                    runs[-1][1] = angle
                else:
                    runs.append([angle, angle])
            text += ': ' + ', '.join(f'{a:.0f}°' if a == b else f'{a:.0f}° to {b:.0f}°' for a, b in runs) + ', left or right'
        return text + '.'
