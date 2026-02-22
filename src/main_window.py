import os
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QFileDialog, QMessageBox, QStatusBar, QProgressBar, QAction,
    QSplitter, QLabel, QGroupBox, QPushButton, QToolBar,
    QCheckBox, QDoubleSpinBox
)
from PyQt5.QtCore import Qt, QThreadPool
from PyQt5.QtGui import QIcon, QFont

from src.zarr_viewer import LazyImageViewer
from src.metadata_panel import MetadataPanel
from src.model_browser import ModelBrowser
from src.inference_pipeline import InferencePipeline, BUILTIN_MODELS
from src.workers import Worker
from ome_zarr_pyramid.core.pyramid import Pyramid


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OME-Zarr AI Processor")
        self.setMinimumSize(1200, 800)
        self.threadpool = QThreadPool()
        self.input_pyramid = None
        self.output_pyramid = None
        self.input_path = ""
        self.pipeline = InferencePipeline()
        self._setup_ui()
        self._setup_menubar()
        self._setup_toolbar()
        self._setup_statusbar()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)

        main_splitter = QSplitter(Qt.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        io_group = QGroupBox("Input / Output")
        io_layout = QVBoxLayout(io_group)

        input_row = QHBoxLayout()
        self.input_label = QLabel("No input loaded")
        self.input_label.setWordWrap(True)
        input_row.addWidget(self.input_label, 1)
        self.open_btn = QPushButton("Open OME-Zarr")
        self.open_btn.clicked.connect(self.open_dataset)
        input_row.addWidget(self.open_btn)
        io_layout.addLayout(input_row)

        self.metadata_panel = MetadataPanel()
        io_layout.addWidget(self.metadata_panel)
        left_layout.addWidget(io_group)

        process_group = QGroupBox("Processing")
        process_layout = QVBoxLayout(process_group)

        from PyQt5.QtWidgets import QComboBox
        builtin_label = QLabel("Built-in Model:")
        process_layout.addWidget(builtin_label)
        self.builtin_model_combo = QComboBox()
        self.builtin_model_combo.addItem("(Use Model Browser selection)", None)
        for model_id, info in InferencePipeline.get_builtin_models().items():
            self.builtin_model_combo.addItem(info["name"], model_id)
        process_layout.addWidget(self.builtin_model_combo)

        threshold_row = QHBoxLayout()
        self.threshold_checkbox = QCheckBox("Binary output (threshold):")
        self.threshold_checkbox.setChecked(False)
        self.threshold_checkbox.toggled.connect(self._on_threshold_toggled)
        threshold_row.addWidget(self.threshold_checkbox)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setValue(0.5)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setEnabled(False)
        threshold_row.addWidget(self.threshold_spin)
        process_layout.addLayout(threshold_row)

        self.run_btn = QPushButton("Run Processing")
        self.run_btn.setEnabled(False)
        self.run_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; padding: 8px; }")
        self.run_btn.clicked.connect(self.run_processing)
        process_layout.addWidget(self.run_btn)

        self.processing_progress = QProgressBar()
        self.processing_progress.setVisible(False)
        process_layout.addWidget(self.processing_progress)

        self.processing_status = QLabel("Ready")
        process_layout.addWidget(self.processing_status)
        left_layout.addWidget(process_group)

        main_splitter.addWidget(left_panel)

        right_panel = QTabWidget()

        viewer_tab = QWidget()
        viewer_layout = QVBoxLayout(viewer_tab)
        viewer_layout.setContentsMargins(0, 0, 0, 0)

        self.viewer_splitter = QSplitter(Qt.Horizontal)

        input_viewer_container = QWidget()
        iv_layout = QVBoxLayout(input_viewer_container)
        iv_layout.setContentsMargins(0, 0, 0, 0)
        iv_label = QLabel("Input")
        iv_label.setAlignment(Qt.AlignCenter)
        iv_label.setStyleSheet("font-weight: bold; font-size: 13px; padding: 4px;")
        iv_layout.addWidget(iv_label)
        self.input_viewer = LazyImageViewer()
        iv_layout.addWidget(self.input_viewer)
        self.viewer_splitter.addWidget(input_viewer_container)

        output_viewer_container = QWidget()
        ov_layout = QVBoxLayout(output_viewer_container)
        ov_layout.setContentsMargins(0, 0, 0, 0)
        ov_label = QLabel("Output")
        ov_label.setAlignment(Qt.AlignCenter)
        ov_label.setStyleSheet("font-weight: bold; font-size: 13px; padding: 4px;")
        ov_layout.addWidget(ov_label)
        self.output_viewer = LazyImageViewer()
        ov_layout.addWidget(self.output_viewer)
        self.viewer_splitter.addWidget(output_viewer_container)

        viewer_layout.addWidget(self.viewer_splitter)
        right_panel.addTab(viewer_tab, "Image Viewer")

        self.model_browser = ModelBrowser()
        right_panel.addTab(self.model_browser, "Model Browser")

        main_splitter.addWidget(right_panel)
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 3)

        main_layout.addWidget(main_splitter)

    def _setup_menubar(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")

        open_action = QAction("Open OME-Zarr Dataset", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_dataset)
        file_menu.addAction(open_action)

        create_sample_action = QAction("Create Sample Dataset", self)
        create_sample_action.triggered.connect(self.create_sample_dataset)
        file_menu.addAction(create_sample_action)

        file_menu.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        process_menu = menubar.addMenu("Processing")

        run_action = QAction("Run Processing", self)
        run_action.setShortcut("Ctrl+R")
        run_action.triggered.connect(self.run_processing)
        process_menu.addAction(run_action)

        help_menu = menubar.addMenu("Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _setup_toolbar(self):
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        open_action = QAction("Open", self)
        open_action.triggered.connect(self.open_dataset)
        toolbar.addAction(open_action)

        sample_action = QAction("Sample Data", self)
        sample_action.triggered.connect(self.create_sample_dataset)
        toolbar.addAction(sample_action)

        toolbar.addSeparator()

        run_action = QAction("Run", self)
        run_action.triggered.connect(self.run_processing)
        toolbar.addAction(run_action)

    def _setup_statusbar(self):
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("Ready. Open an OME-Zarr dataset to begin.")

    def open_dataset(self):
        path = QFileDialog.getExistingDirectory(
            self, "Select OME-Zarr Dataset Directory",
            os.path.expanduser("~"),
            QFileDialog.ShowDirsOnly
        )
        if not path:
            return
        self._load_dataset(path)

    def _load_dataset(self, path):
        self.statusbar.showMessage(f"Loading dataset from {path}...")
        try:
            pyr = Pyramid()
            pyr.from_zarr(path)
            self.input_pyramid = pyr
            self.input_path = path
            self.pipeline.set_input(pyr)

            self.input_label.setText(f"Input: {os.path.basename(path)}")
            self.metadata_panel.set_pyramid(pyr, path)
            self.input_viewer.set_pyramid(pyr)
            self.run_btn.setEnabled(True)
            self.statusbar.showMessage(f"Dataset loaded: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load dataset:\n{str(e)}")
            self.statusbar.showMessage("Failed to load dataset.")

    def create_sample_dataset(self):
        import numpy as np
        import dask.array as da

        sample_dir = os.path.join(os.getcwd(), "sample_data.zarr")
        if os.path.exists(sample_dir):
            reply = QMessageBox.question(
                self, "Sample Data Exists",
                "Sample dataset already exists. Reload it?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self._load_dataset(sample_dir)
            return

        self.statusbar.showMessage("Creating sample OME-Zarr dataset...")

        try:
            np.random.seed(42)
            z_size, y_size, x_size = 10, 256, 256
            c_size = 2

            data = np.zeros((c_size, z_size, y_size, x_size), dtype=np.uint16)
            yy, xx = np.meshgrid(np.arange(y_size), np.arange(x_size), indexing='ij')
            for ci in range(c_size):
                for zi in range(z_size):
                    cx, cy = 128 + ci * 30, 128 + zi * 5
                    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                    data[ci, zi] = (np.exp(-r ** 2 / (2 * 40 ** 2)) * 10000).astype(np.uint16)
                    n_spots = 20 + ci * 10
                    for _ in range(n_spots):
                        sx, sy = np.random.randint(20, x_size - 20), np.random.randint(20, y_size - 20)
                        sr = np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2)
                        data[ci, zi] += (np.exp(-sr ** 2 / (2 * 5 ** 2)) * 5000).astype(np.uint16)
            data += np.random.poisson(100, data.shape).astype(np.uint16)

            pyr = Pyramid()
            pyr.parse_axes('czyx', unit_list=['Channel', 'Slice', 'Pixel', 'Pixel'])

            dask_data = da.from_array(data, chunks=(1, 1, 256, 256))
            pyr.add_layer(dask_data, '0', [1.0, 1.0, 0.5, 0.5])

            data_ds = data[:, :, ::2, ::2]
            dask_ds = da.from_array(data_ds, chunks=(1, 1, 128, 128))
            pyr.add_layer(dask_ds, '1', [1.0, 1.0, 1.0, 1.0])

            pyr.retag("sample_fluorescence")
            pyr.to_zarr(sample_dir, overwrite=True)

            self._load_dataset(sample_dir)
            self.statusbar.showMessage(f"Sample dataset created and loaded: {sample_dir}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to create sample dataset:\n{str(e)}")
            self.statusbar.showMessage("Failed to create sample dataset.")

    def _on_threshold_toggled(self, checked):
        self.threshold_spin.setEnabled(checked)

    def run_processing(self):
        if self.input_pyramid is None:
            QMessageBox.warning(self, "No Input", "Please load an OME-Zarr dataset first.")
            return

        builtin_id = self.builtin_model_combo.currentData()
        if builtin_id is not None:
            model = BUILTIN_MODELS[builtin_id]
        else:
            model = self.model_browser.get_selected_model()
            if model is None:
                reply = QMessageBox.question(
                    self, "No Model Selected",
                    "No model is selected.\n\n"
                    "Would you like to run a demo Gaussian filter processing instead?",
                    QMessageBox.Yes | QMessageBox.No
                )
                if reply != QMessageBox.Yes:
                    return
                model = BUILTIN_MODELS["demo_gaussian"]

        self.pipeline.set_model(model)

        if self.threshold_checkbox.isChecked():
            self.pipeline.postprocess_threshold = self.threshold_spin.value()
        else:
            self.pipeline.postprocess_threshold = None

        output_path = QFileDialog.getExistingDirectory(
            self, "Select Output Directory",
            os.path.dirname(self.input_path),
            QFileDialog.ShowDirsOnly
        )
        if not output_path:
            base = os.path.dirname(self.input_path) if self.input_path else os.getcwd()
            output_path = os.path.join(base, "output.zarr")
        else:
            output_path = os.path.join(output_path, "output.zarr")

        self.run_btn.setEnabled(False)
        self.processing_progress.setVisible(True)
        self.processing_progress.setValue(0)
        self.processing_status.setText("Processing...")

        worker = Worker(self.pipeline.run_inference, output_path)
        worker.signals.result.connect(self._on_processing_complete)
        worker.signals.error.connect(self._on_processing_error)
        worker.signals.progress.connect(self.processing_progress.setValue)
        worker.signals.status.connect(self._on_processing_status)
        worker.signals.finished.connect(lambda: self.run_btn.setEnabled(True))
        self.threadpool.start(worker)

    def _on_processing_status(self, msg):
        self.processing_status.setText(msg)
        self.statusbar.showMessage(msg)

    def _on_processing_complete(self, output_pyramid):
        self.processing_progress.setVisible(False)
        self.processing_status.setText("Processing complete!")
        self.output_pyramid = output_pyramid
        if output_pyramid is not None:
            self.output_viewer.set_pyramid(output_pyramid)
        self.statusbar.showMessage("Processing complete. Output displayed.")
        QMessageBox.information(self, "Done", "Processing completed successfully!\nThe output is shown in the Output panel.")

    def _on_processing_error(self, error_msg):
        self.processing_progress.setVisible(False)
        self.processing_status.setText("Processing failed!")
        self.run_btn.setEnabled(True)
        QMessageBox.critical(self, "Processing Error", f"An error occurred:\n{error_msg}")
        self.statusbar.showMessage("Processing failed.")

    def _show_about(self):
        QMessageBox.about(
            self, "About OME-Zarr AI Processor",
            "<h2>OME-Zarr AI Processor</h2>"
            "<p>AI-powered n-dimensional image processing for OME-Zarr datasets.</p>"
            "<p><b>Features:</b></p>"
            "<ul>"
            "<li>Load and visualize OME-Zarr pyramidal datasets</li>"
            "<li>Chunk-based lazy loading for large datasets</li>"
            "<li>Browse pretrained models from BioImage Model Zoo</li>"
            "<li>Run model inference on n-dimensional image data</li>"
            "<li>Output results as OME-Zarr with preserved metadata</li>"
            "</ul>"
            "<p>Powered by ome_zarr_pyramid, PyQt5, and pyqtgraph.</p>"
        )
