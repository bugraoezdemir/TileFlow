import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QComboBox,
    QSpinBox, QGroupBox, QFormLayout, QSplitter
)
from PyQt5.QtCore import Qt
import dask.array as da
import zarr


class LazyImageViewer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.pyramid = None
        self.current_layer = None
        self.current_slice_indices = {}
        self.axis_order = ""
        self.sliders = {}
        self.slider_labels = {}
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Vertical)

        viewer_widget = QWidget()
        viewer_layout = QVBoxLayout(viewer_widget)
        viewer_layout.setContentsMargins(0, 0, 0, 0)

        self.graphics_layout = pg.GraphicsLayoutWidget()
        self.plot = self.graphics_layout.addPlot()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.image_item = pg.ImageItem()
        self.plot.addItem(self.image_item)

        self.histogram = pg.HistogramLUTItem()
        self.histogram.setImageItem(self.image_item)
        self.graphics_layout.addItem(self.histogram)

        viewer_layout.addWidget(self.graphics_layout)

        resolution_layout = QHBoxLayout()
        resolution_layout.addWidget(QLabel("Resolution Level:"))
        self.resolution_combo = QComboBox()
        self.resolution_combo.currentTextChanged.connect(self._on_resolution_changed)
        resolution_layout.addWidget(self.resolution_combo)
        resolution_layout.addStretch()
        viewer_layout.addLayout(resolution_layout)

        splitter.addWidget(viewer_widget)

        self.slider_container = QWidget()
        self.slider_layout = QVBoxLayout(self.slider_container)
        self.slider_layout.setContentsMargins(4, 4, 4, 4)
        splitter.addWidget(self.slider_container)

        layout.addWidget(splitter)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)

    def set_pyramid(self, pyramid):
        self.pyramid = pyramid
        self.axis_order = pyramid.axis_order
        self.resolution_combo.blockSignals(True)
        self.resolution_combo.clear()
        for pth in pyramid.resolution_paths:
            shape = pyramid.array_meta[pth]['shape']
            self.resolution_combo.addItem(f"Level {pth} ({shape})", pth)
        self.resolution_combo.blockSignals(False)

        self._clear_sliders()
        self._build_sliders(pyramid.refpath)
        self._load_and_display()

    def _clear_sliders(self):
        for key in list(self.sliders.keys()):
            self.sliders[key].deleteLater()
            self.slider_labels[key].deleteLater()
        self.sliders.clear()
        self.slider_labels.clear()
        self.current_slice_indices.clear()
        while self.slider_layout.count():
            item = self.slider_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    def _build_sliders(self, pth):
        if self.pyramid is None:
            return
        shape = self.pyramid.array_meta[pth]['shape']
        spatial_axes = 'yx'
        for i, ax in enumerate(self.axis_order):
            if ax in spatial_axes:
                self.current_slice_indices[ax] = slice(None)
                continue
            dim_size = shape[i]
            if dim_size <= 1:
                self.current_slice_indices[ax] = 0
                continue

            row = QHBoxLayout()
            label = QLabel(f"{ax.upper()} = 0")
            slider = QSlider(Qt.Horizontal)
            slider.setMinimum(0)
            slider.setMaximum(dim_size - 1)
            slider.setValue(0)
            slider.setTickPosition(QSlider.TicksBelow)

            slider.valueChanged.connect(lambda val, a=ax, lbl=label: self._on_slider_changed(a, val, lbl))
            row.addWidget(label)
            row.addWidget(slider)
            self.slider_layout.addLayout(row)

            self.sliders[ax] = slider
            self.slider_labels[ax] = label
            self.current_slice_indices[ax] = 0

    def _on_slider_changed(self, axis, value, label):
        label.setText(f"{axis.upper()} = {value}")
        self.current_slice_indices[axis] = value
        self._load_and_display()

    def _on_resolution_changed(self, text):
        if not text or self.pyramid is None:
            return
        idx = self.resolution_combo.currentIndex()
        pth = self.resolution_combo.itemData(idx)
        self._clear_sliders()
        self._build_sliders(pth)
        self._load_and_display()

    def _get_current_path(self):
        idx = self.resolution_combo.currentIndex()
        if idx < 0:
            return self.pyramid.refpath if self.pyramid else '0'
        return self.resolution_combo.itemData(idx)

    def _load_and_display(self):
        if self.pyramid is None:
            return

        pth = self._get_current_path()
        layer = self.pyramid.layers[pth]

        slicing = []
        for ax in self.axis_order:
            idx = self.current_slice_indices.get(ax, 0)
            if isinstance(idx, slice):
                slicing.append(idx)
            else:
                slicing.append(idx)
        slicing = tuple(slicing)

        if isinstance(layer, da.Array):
            slice_2d = layer[slicing].compute()
        elif isinstance(layer, zarr.Array):
            slice_2d = np.array(layer[slicing])
        elif isinstance(layer, np.ndarray):
            slice_2d = layer[slicing]
        else:
            slice_2d = np.array(layer[slicing])

        if slice_2d.ndim > 2:
            while slice_2d.ndim > 2:
                slice_2d = slice_2d[0]

        self.image_item.setImage(slice_2d.T, autoLevels=True)
        self.plot.autoRange()

    def clear(self):
        self.pyramid = None
        self.image_item.clear()
        self._clear_sliders()
        self.resolution_combo.clear()
