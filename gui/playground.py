"""Live view of one shot: move a slider and see what changes."""
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)

from frc_shot_sim.live import Shot, allowed_error, best_shot, shot_map, simulate_path, without_air
from frc_shot_sim.sweep import Physics
from view3d import View3D
from widgets import SettingsMap, SliderRow

GOOD, BAD = '#5fd38d', '#ff8a80'


def describe_shot(path, errors, physics):
    if path.scored:
        text = (f'<b style="color:{GOOD}">✓ Scores</b>, {path.center_distance * 100:.0f} cm from the center<br>'
                f'Flight {path.time_of_flight:.2f} s, entry angle {path.entry_angle:.0f}°')
        if errors:
            parts = [f'{label} −{errors[key][0]:.{digits}f} / +{errors[key][1]:.{digits}f}{unit}'
                     for label, key, digits, unit in (('Exit speed', 'exit_velocity', 2, ' m/s'),
                                                      ('Hood', 'hood_angle', 1, '°'), ('Turret', 'turret_angle', 1, '°'))]
            text += '<br><br><b>Still scores if one setting is off by</b><br>' + '<br>'.join(parts)
        return text
    if path.hit_rim:
        reason = 'it hits the rim on the way in'
    elif path.center_distance is None:
        reason = ('it never rises to the hoop' if path.points[:, 2].max() < physics.hoop_height
                  else 'it is still in the air after 3 s')
    else:
        outside = path.center_distance - physics.effective_radius
        reason = f"it passes {f'{outside:.1f} m' if outside >= 1 else f'{outside * 100:.0f} cm'} outside the scoring area"
    return f'<b style="color:{BAD}">✗ Misses</b>: {reason}'


class Playground(QWidget):
    def __init__(self):
        super().__init__()
        physics = Physics()
        self.distance = SliderRow('Distance to hoop', 1, 7, 0.05, 3, ' m', 2)
        self.robot_velocity = SliderRow('Robot speed', 0, 4.5, 0.1, 1.5, ' m/s')
        self.heading = SliderRow('Robot direction (0° = toward the hoop)', -180, 180, 5, 90, '°', 0)
        self.exit_velocity = SliderRow('Exit speed', 6, 20, 0.1, 7.4, ' m/s', 2)
        self.hood = SliderRow('Hood angle (90° = straight up)', 20, 80, 0.5, 62, '°')
        self.turret = SliderRow('Turret angle (0° = at the hoop)', -152, 152, 0.5, -26, '°')
        self.drag = SliderRow('Drag coefficient', 0, 1, 0.01, physics.drag, '', 2)
        self.magnus = SliderRow('Magnus (backspin) coefficient', 0, 1, 0.01, physics.magnus, '', 2)

        self.find_button = QPushButton('Find the most forgiving shot')
        self.follow = QCheckBox('Keep finding it as I move the robot')
        self.compare = QCheckBox('Compare with no air (gray path)')
        reset = QPushButton('Reset physics')
        self.result = QLabel()
        self.result.setTextFormat(Qt.TextFormat.RichText)
        self.result.setWordWrap(True)
        self.result.setMinimumHeight(135)
        self.result.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet(f'color: {BAD}')

        controls = QWidget()
        column = QVBoxLayout(controls)
        for title, items in (
            ('Robot', (self.distance, self.robot_velocity, self.heading)),
            ('Shooter', (self.exit_velocity, self.hood, self.turret, self.find_button, self.follow, self.notice)),
            ('Result', (self.result,)),
            ('Physics', (self.drag, self.magnus, self.compare, reset)),
        ):
            group = QGroupBox(title)
            box = QVBoxLayout(group)
            for item in items:
                box.addWidget(item)
            column.addWidget(group)
        column.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(340)

        self.view = View3D()
        self.map = SettingsMap('Allowed error (steps)')
        map_panel = QWidget()
        map_box = QVBoxLayout(map_panel)
        map_box.setContentsMargins(0, 0, 0, 0)
        hint = QLabel('Shooter settings that score from here. Brighter = more forgiving: each step allows ±0.1 m/s '
                      'and ±0.5° hood error together. Click to try a setting.')
        hint.setWordWrap(True)
        map_box.addWidget(hint)
        map_box.addWidget(self.map)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.view)
        right.addWidget(map_panel)
        right.setSizes([460, 340])
        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addWidget(right, 1)

        for row in (self.distance, self.robot_velocity, self.heading, self.drag, self.magnus):
            row.changed.connect(self._situation_changed)
        for row in (self.exit_velocity, self.hood, self.turret):
            row.changed.connect(self._shooter_changed)
        self.compare.toggled.connect(self.refresh)
        self.find_button.clicked.connect(self.find_best)
        self.follow.toggled.connect(lambda on: on and self.find_best())
        self.map.picked.connect(self._picked)
        reset.clicked.connect(self._reset_physics)
        self._map_key = None

    def shot(self):
        return Shot(self.exit_velocity.value(), self.hood.value(), self.turret.value(),
                    self.distance.value(), self.robot_velocity.value(), self.heading.value())

    def physics(self):
        return Physics(drag=self.drag.value(), magnus=self.magnus.value())

    def show_shot(self, shot, physics):
        """Load a shot from somewhere else, such as a dataset."""
        self.follow.setChecked(False)
        self.notice.clear()
        for row, value in ((self.exit_velocity, shot.exit_velocity), (self.hood, shot.hood_angle),
                           (self.turret, shot.turret_angle), (self.distance, shot.distance),
                           (self.robot_velocity, shot.robot_velocity), (self.heading, shot.robot_heading),
                           (self.drag, physics.drag), (self.magnus, physics.magnus)):
            row.set_value(value)
        self.refresh()

    def _situation_changed(self):
        if self.follow.isChecked():
            self.find_best()
        else:
            self.notice.clear()
            self.refresh()

    def _shooter_changed(self):
        self.follow.setChecked(False)
        self.notice.clear()
        self.refresh()

    def _picked(self, exit_velocity, hood_angle):
        self.exit_velocity.set_value(round(exit_velocity, 1))
        self.hood.set_value(round(hood_angle * 2) / 2)
        self._shooter_changed()

    def _reset_physics(self):
        self.drag.set_value(Physics().drag)
        self.magnus.set_value(Physics().magnus)
        self._situation_changed()

    def find_best(self):
        shot = best_shot(self.distance.value(), self.robot_velocity.value(), self.heading.value(), self.physics())
        if shot is None:
            self.notice.setText('No shot scores from here.')
        else:
            self.notice.clear()
            self.exit_velocity.set_value(shot.exit_velocity)
            self.hood.set_value(shot.hood_angle)
            self.turret.set_value(shot.turret_angle)
        self.refresh()

    def refresh(self):
        shot, physics = self.shot(), self.physics()
        path = simulate_path(shot, physics)
        ghost = simulate_path(shot, without_air(physics)) if self.compare.isChecked() else None
        self.view.show_shot(shot, path, physics, ghost)
        self.result.setText(describe_shot(path, allowed_error(shot, physics) if path.scored else None, physics))
        self.map.set_marker(shot.exit_velocity, shot.hood_angle)
        key = (shot.turret_angle, shot.distance, shot.robot_velocity, shot.robot_heading, physics)
        if key != self._map_key:
            self._map_key = key
            result = shot_map(shot, physics)
            values = np.where(result.tolerance >= 0, result.tolerance, np.nan)
            self.map.show_values(result.exit_velocity, result.hood_angle, values, (0, 5),
                                 'Nothing scores at this turret angle')
