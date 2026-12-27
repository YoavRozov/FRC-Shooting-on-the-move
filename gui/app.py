"""FRC Shot Lab: explore shooting on the move. Run with: python gui/app.py"""
import sys

import pyqtgraph as pg
import warp as wp
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QTabWidget

from explore import ExploreTab
from feasibility import FeasibilityTab
from generate import GenerateTab
from playground import Playground


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('FRC Shot Lab')
        self.resize(1320, 900)
        self.playground, self.generate, self.explore = Playground(), GenerateTab(), ExploreTab()
        self.feasibility = FeasibilityTab()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.playground, 'Playground')
        self.tabs.addTab(self.feasibility, 'Feasibility map')
        self.tabs.addTab(self.generate, 'Generate dataset')
        self.tabs.addTab(self.explore, 'Explore dataset')
        self.setCentralWidget(self.tabs)
        self.generate.generated.connect(self._offer_to_open)
        self.explore.open_in_playground.connect(self._to_playground)
        self.feasibility.open_in_playground.connect(self._to_playground)
        self.statusBar().showMessage('Preparing the simulator. The first start can take a minute…')
        QTimer.singleShot(50, self._prepare)

    def _prepare(self):
        self.playground.refresh()  # compiles the simulation the first time
        device = wp.get_device()
        self.statusBar().showMessage(
            f'Simulating on {device.name}' if device.is_cuda else
            'No NVIDIA GPU found, so simulating on the CPU. Large datasets will be very slow.')

    def _offer_to_open(self, path):
        if QMessageBox.question(self, 'Dataset ready', 'Open the new dataset now?') == QMessageBox.StandardButton.Yes:
            self.tabs.setCurrentWidget(self.explore)
            self.explore.load(path)

    def _to_playground(self, shot, physics):
        self.playground.show_shot(shot, physics)
        self.tabs.setCurrentWidget(self.playground)

    def closeEvent(self, event):
        if self.generate.process and QMessageBox.question(
                self, 'Stop generating?', 'A dataset is still being generated. Stop it and close?'
        ) != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self.generate.stop_and_wait()
        if self.explore.loader:
            self.explore.loader.wait()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    app.styleHints().setColorScheme(app.styleHints().colorScheme().Dark)
    # Fusion's dark theme can draw unticked boxes in the accent color, which looks like "on"
    app.setStyleSheet('''
        QCheckBox::indicator { width: 13px; height: 13px; border: 1px solid #9aa4b2; border-radius: 3px; }
        QCheckBox::indicator:unchecked { background: #14181f; }
        QCheckBox::indicator:checked { background: #4aa8ff; border-color: #e6e9ef; }
        QCheckBox::indicator:focus { border-color: #ffffff; }
    ''')
    pg.setConfigOptions(background='#14181f', foreground='#c8ced8', antialias=True)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
