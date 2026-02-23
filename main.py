import sys
import os

os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["DISPLAY"] = os.environ.get("DISPLAY", ":0")

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont
from src.main_window import MainWindow


def main():
    app = QApplication(sys.argv)

    app.setApplicationName("OME-Zarr AI Processor")
    app.setOrganizationName("Euro-BioImaging")

    font = QFont("Sans Serif", 10)
    app.setFont(font)

    app.setStyleSheet("""
        QMainWindow {
            background-color: #f5f5f5;
        }
        QGroupBox {
            font-weight: bold;
            border: 1px solid #cccccc;
            border-radius: 4px;
            margin-top: 8px;
            padding-top: 16px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
        }
        QPushButton {
            padding: 6px 12px;
            border: 1px solid #999999;
            border-radius: 3px;
            background-color: #e0e0e0;
        }
        QPushButton:hover {
            background-color: #d0d0d0;
        }
        QPushButton:pressed {
            background-color: #c0c0c0;
        }
        QPushButton:disabled {
            background-color: #f0f0f0;
            color: #999999;
        }
        QProgressBar {
            border: 1px solid #cccccc;
            border-radius: 3px;
            text-align: center;
        }
        QProgressBar::chunk {
            background-color: #4CAF50;
        }
        QTabWidget::pane {
            border: 1px solid #cccccc;
        }
        QStatusBar {
            background-color: #e8e8e8;
        }
    """)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
