"""Small widgets shared by the tabs."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget


class SliderRow(QWidget):
    """A labelled slider and number box that stay in step."""
    changed = Signal()

    def __init__(self, label, low, high, step, value, unit='', decimals=1):
        super().__init__()
        self.step = step
        self.low = low
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, round((high - low) / step))
        self.box = QDoubleSpinBox()
        self.box.setDecimals(decimals)
        self.box.setRange(low, high)
        self.box.setSingleStep(step)
        self.box.setSuffix(unit)
        self.box.setFixedWidth(100)
        self.box.setAccessibleName(label)
        self.slider.setAccessibleName(label)
        row = QHBoxLayout()
        row.addWidget(self.slider)
        row.addWidget(self.box)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 4)
        layout.setSpacing(2)
        layout.addWidget(QLabel(label))
        layout.addLayout(row)
        self.set_value(value)
        self.slider.valueChanged.connect(lambda i: self.box.setValue(self.low + i * self.step))
        self.box.valueChanged.connect(self._box_changed)

    def _move_slider(self):
        self.slider.blockSignals(True)
        self.slider.setValue(round((self.box.value() - self.low) / self.step))
        self.slider.blockSignals(False)

    def _box_changed(self):
        self._move_slider()
        self.changed.emit()

    def value(self):
        return self.box.value()

    def set_value(self, value):
        """Set without emitting changed."""
        self.box.blockSignals(True)
        self.box.setValue(value)
        self.box.blockSignals(False)
        self._move_slider()


class SettingsMap(QWidget):
    """Heat map, by default over exit speed and hood angle. Cells without a value stay empty."""
    picked = Signal(float, float)

    def __init__(self, value_label, x_label='Exit speed (m/s)', y_label='Hood angle (°)'):
        super().__init__()
        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', x_label)
        self.plot.setLabel('left', y_label)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        self.marker = pg.ScatterPlotItem(size=15, symbol='o', brush=None, pen=pg.mkPen('w', width=2.5))
        self.plot.addItem(self.marker)
        self.bar = pg.ColorBarItem(values=(0, 1), colorMap=pg.colormap.get('viridis'), label=value_label,
                                   interactive=False)
        self.bar.setImageItem(self.image, insert_in=self.plot.getPlotItem())
        self.message = pg.TextItem(color='#e6e9ef', anchor=(0.5, 0.5))
        self.plot.addItem(self.message)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot)

    def show_values(self, x_axis, y_axis, values, levels, empty_text):
        """values[x, y], with NaN for a miss."""
        self.image.setImage(values.astype(np.float32), autoLevels=False)
        self.image.setRect(QRectF(x_axis.start - x_axis.step / 2, y_axis.start - y_axis.step / 2,
                                  len(x_axis) * x_axis.step, len(y_axis) * y_axis.step))
        self.bar.setLevels(levels)
        self.plot.setLimits(xMin=x_axis.start - 1, xMax=x_axis.stop + 1,
                            yMin=y_axis.start - 2 * y_axis.step, yMax=y_axis.stop + 2 * y_axis.step)
        self.plot.setRange(xRange=(x_axis.start - x_axis.step / 2, x_axis.stop + x_axis.step / 2),
                           yRange=(y_axis.start - y_axis.step / 2, y_axis.stop + y_axis.step / 2), padding=0.02)
        self.message.setText('' if np.isfinite(values).any() else empty_text)
        self.message.setPos((x_axis.start + x_axis.stop) / 2, (y_axis.start + y_axis.stop) / 2)

    def set_marker(self, exit_velocity, hood_angle):
        self.marker.setData([exit_velocity], [hood_angle])

    def _clicked(self, event):
        box = self.plot.getPlotItem().vb
        if event.button() == Qt.MouseButton.LeftButton and box.sceneBoundingRect().contains(event.scenePos()):
            point = box.mapSceneToView(event.scenePos())
            self.picked.emit(point.x(), point.y())
