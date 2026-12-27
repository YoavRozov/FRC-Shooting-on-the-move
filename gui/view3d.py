"""3D view of the hoop, the robot's motion and one or more flight paths."""
import math

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QVector3D

BACKGROUND = '#14181f'
PATH_COLOR = '#4aa8ff'
GHOST_COLOR = '#9aa4b2'
HOOP_COLOR = '#ff6b5e'
ROBOT_COLOR = '#ffc145'
TEXT_COLOR = '#e6e9ef'


def rgba(color):
    return QColor(color).getRgbF()


class View3D(gl.GLViewWidget):
    """The hoop is above the origin and the robot sits on the +x axis, at launch height.

    Zooms to fit the path until the user zooms or pans. Double-click to go back to that.
    """

    def __init__(self):
        super().__init__()
        self.setBackgroundColor(BACKGROUND)
        grid = gl.GLGridItem()
        grid.setSize(18, 18)
        grid.setSpacing(1, 1)
        grid.setColor((255, 255, 255, 45))
        self.addItem(grid)
        self.hoop = self._line(HOOP_COLOR, 4)
        self.pole = self._line(HOOP_COLOR, 1)
        self.path = self._line(PATH_COLOR, 4)
        self.ghost = self._line(GHOST_COLOR, 2)
        self.motion = self._line(ROBOT_COLOR, 4, mode='lines')
        self.robot = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), color=rgba(ROBOT_COLOR), size=14)
        self.robot.setGLOptions('translucent')
        self.addItem(self.robot)
        self.hoop_label = self._text('Hoop')
        self.robot_label = self._text('Robot')
        self.reset_camera()

    def reset_camera(self):
        self.auto_fit = True
        self.setCameraPosition(elevation=18, azimuth=65)
        self._fit()

    def _fit(self):
        points = np.vstack([self.path.pos, self.motion.pos, [[0, 0, 0], [0, 0, 1.6]]])
        low, high = points.min(axis=0), points.max(axis=0)
        self.setCameraPosition(pos=QVector3D(*((low + high) / 2).tolist()),
                               distance=max(6.0, 1.7 * float(np.linalg.norm(high - low))))

    def wheelEvent(self, event):
        self.auto_fit = False
        super().wheelEvent(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.MiddleButton:
            self.auto_fit = False
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.reset_camera()

    def _line(self, color, width, mode='line_strip'):
        item = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=rgba(color), width=width, antialias=True, mode=mode)
        self.addItem(item)
        return item

    def _text(self, text):
        item = gl.GLTextItem(text=text, color=QColor(TEXT_COLOR), font=QFont('Segoe UI', 10))
        self.addItem(item)
        return item

    def show_shot(self, shot, path, physics, ghost=None):
        angle = np.linspace(0, 2 * np.pi, 73)
        radius, top = physics.effective_radius, physics.hoop_height
        self.hoop.setData(pos=np.column_stack([radius * np.cos(angle), radius * np.sin(angle), np.full(73, top)]))
        self.pole.setData(pos=np.array([[0, 0, 0], [0, 0, top]]))
        self.hoop_label.setData(pos=np.array([0, 0, top + 0.15]))
        self.path.setData(pos=path.points)
        self.ghost.setVisible(ghost is not None)
        if ghost is not None:
            self.ghost.setData(pos=ghost.points)

        robot = np.array([shot.distance, 0.0, 0.0])
        self.robot.setData(pos=robot[None])
        self.robot_label.setData(pos=robot + [0.15, 0, 0.12])
        moving = shot.robot_velocity > 0
        self.motion.setVisible(moving)
        if not moving:
            self.motion.setData(pos=np.array([robot, robot]))
        else:
            heading = math.radians(shot.robot_heading)
            forward = np.array([-math.cos(heading), math.sin(heading), 0.0])
            side = np.array([-forward[1], forward[0], 0.0])
            tip = robot + forward * shot.robot_velocity * 0.5
            self.motion.setData(pos=np.array([
                robot, tip, tip, tip - 0.2 * forward + 0.1 * side, tip, tip - 0.2 * forward - 0.1 * side]))
        if self.auto_fit:
            self._fit()
