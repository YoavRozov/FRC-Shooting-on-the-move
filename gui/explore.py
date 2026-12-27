"""Look up shots in a generated dataset."""
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from frc_shot_sim.dataset import SETTINGS, SITUATION, ShotTable
from frc_shot_sim.live import Shot, simulate_path
from frc_shot_sim.sweep import Axis
from view3d import View3D
from widgets import SettingsMap

SHOWN_ROWS = 200
TABLE_COLUMNS = (
    ('composite_score', 'Score', '{:.1f}'), ('exit_velocity', 'Exit speed (m/s)', '{:.2f}'),
    ('hood_angle', 'Hood (°)', '{:.1f}'), ('turret_angle', 'Turret (°)', '{:.1f}'),
    ('entry_angle', 'Entry angle (°)', '{:.0f}'), ('distance_from_center', 'Off center (m)', '{:.2f}'),
    ('time_of_flight', 'Flight (s)', '{:.2f}'))


class Loader(QThread):
    progress = Signal(float)
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, path, parent):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            table = ShotTable.load(self.path, self.progress.emit)
            table.map_axes = tuple(axis_from_choices(table.columns[n]) for n in ('exit_velocity', 'hood_angle'))
            self.loaded.emit(table)
        except Exception as error:
            self.failed.emit(str(error))


def axis_from_choices(values):
    """An evenly spaced axis through the values that appear in the data."""
    unique = np.unique(np.round(values.astype(float), 3))
    if len(unique) == 0:
        return Axis(0.0, 0.0, 1.0)
    if len(unique) == 1:
        return Axis(unique[0], unique[0], 1.0)
    step = round(float(np.diff(unique).min()), 3)
    return Axis(unique[0], unique[-1], step)


class ExploreTab(QWidget):
    open_in_playground = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.table_data = self.loader = self.rows = None
        self.open_button = QPushButton('Open dataset…')
        self.open_button.clicked.connect(self._browse)
        self.file_label = QLabel('No dataset open. Open one here, or make one in the Generate tab.')
        self.file_label.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(self.open_button)
        top.addWidget(self.file_label, 1)

        form = QFormLayout()
        self.pickers = {}
        for name, label in zip(SITUATION, ('Distance to hoop (m)', 'Robot speed (m/s)', 'Robot direction (°)')):
            picker = QComboBox()
            picker.setEnabled(False)
            picker.setAccessibleName(label)
            picker.currentIndexChanged.connect(self._lookup)
            form.addRow(label, picker)
            self.pickers[name] = picker
        self.count_label = QLabel()
        self.count_label.setWordWrap(True)
        self.table = QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels([label for _, label, _ in TABLE_COLUMNS])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.resizeColumnsToContents()
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.currentCellChanged.connect(lambda row, *_: self._show_row(row))
        self.play_button = QPushButton('Open this shot in the Playground')
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self._send_to_playground)
        left = QWidget()
        left_box = QVBoxLayout(left)
        left_box.setContentsMargins(0, 0, 0, 0)
        left_box.addLayout(form)
        left_box.addWidget(self.count_label)
        left_box.addWidget(self.table, 1)
        left_box.addWidget(self.play_button)

        self.view = View3D()
        self.map = SettingsMap('Best score')
        self.map.picked.connect(self._picked)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.view)
        right.addWidget(self.map)
        right.setSizes([460, 340])
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([600, 680])
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(split, 1)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open dataset', '', 'Shot datasets (*.h5)')
        if path:
            self.load(path)

    def load(self, path):
        if self.loader:
            return
        self.path = path
        self.open_button.setEnabled(False)
        self.loader = Loader(path, self)
        self.loader.progress.connect(lambda f: self.file_label.setText(f'Loading {path}… {f:.0%}'))
        self.loader.loaded.connect(self._loaded)
        self.loader.failed.connect(lambda error: self.file_label.setText(f'Could not open {path}: {error}'))
        self.loader.finished.connect(self._load_ended)
        self.loader.start()

    def _load_ended(self):
        self.loader.deleteLater()
        self.loader = None
        self.open_button.setEnabled(True)

    def _loaded(self, table):
        self.table_data = table
        self.file_label.setText(f'{self.path}: {len(table):,} scoring shots, drag {table.physics.drag:g}, '
                                f'Magnus {table.physics.magnus:g}')
        wanted = {'distance_to_target': 3.0, 'robot_velocity': 1.5, 'robot_heading_angle': 90.0}
        for name, picker in self.pickers.items():
            picker.blockSignals(True)
            picker.clear()
            for value in table.choices[name]:
                picker.addItem(f'{value:g}' if name != 'robot_heading_angle' else f'{value:.0f}', float(value))
            if picker.count():
                picker.setCurrentIndex(int(np.abs(table.choices[name] - wanted[name]).argmin()))
            picker.setEnabled(picker.count() > 0)
            picker.blockSignals(False)
        self._lookup()

    def _lookup(self):
        if not self.table_data or not len(self.table_data):
            self.rows = None
            self.table.setRowCount(0)
            self.play_button.setEnabled(False)
            self.count_label.setText('This dataset has no scoring shots.' if self.table_data else '')
            return
        self.rows = self.table_data.find(*(picker.currentData() for picker in self.pickers.values()))
        count = len(self.rows['exit_velocity'])
        shown = min(count, SHOWN_ROWS)
        self.count_label.setText(f'{count:,} shots score from here' + (f'. Showing the best {shown}.' if shown < count else '.'))
        self.table.blockSignals(True)
        self.table.setRowCount(shown)
        for column, (name, _, pattern) in enumerate(TABLE_COLUMNS):
            for row, value in enumerate(self.rows[name][:shown]):
                item = QTableWidgetItem(pattern.format(value + 0.0))
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self._draw_map(count)
        self.play_button.setEnabled(count > 0)
        if count:
            self.table.selectRow(0)
            self._show_row(0)

    def _draw_map(self, count):
        x, y = self.table_data.map_axes
        values = np.full((len(x), len(y)), np.nan)
        if count:
            # Rows are best first, so write them in reverse to leave the best score in each cell
            values[x.index_of(self.rows['exit_velocity'][::-1]), y.index_of(self.rows['hood_angle'][::-1])] = (
                self.rows['composite_score'][::-1])
        self.map.show_values(x, y, values, (0, 100), 'No shots score from here')

    def _picked(self, exit_velocity, hood_angle):
        if self.rows is None or not len(self.rows['exit_velocity']):
            return
        x, y = self.table_data.map_axes
        same = ((x.index_of(self.rows['exit_velocity']) == x.index_of(exit_velocity))
                & (y.index_of(self.rows['hood_angle']) == y.index_of(hood_angle)))
        if same.any():
            row = int(np.argmax(same))
            if row < self.table.rowCount():
                self.table.selectRow(row)
            else:
                self.table.clearSelection()
            self._show_row(row)

    def _show_row(self, row):
        if self.rows is None or not 0 <= row < len(self.rows['exit_velocity']):
            return
        self.shot = Shot(*(round(float(self.rows[name][row]), 3) for name in SETTINGS))
        physics = self.table_data.physics
        self.view.show_shot(self.shot, simulate_path(self.shot, physics), physics)
        self.map.set_marker(self.shot.exit_velocity, self.shot.hood_angle)

    def _send_to_playground(self):
        self.open_in_playground.emit(self.shot, self.table_data.physics)
