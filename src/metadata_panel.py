from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QTreeWidget, QTreeWidgetItem, QLabel,
    QGroupBox, QHeaderView
)
from PyQt5.QtCore import Qt


class MetadataPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.title_label = QLabel("No dataset loaded")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(self.title_label)

        group = QGroupBox("Dataset Properties")
        group_layout = QVBoxLayout(group)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Property", "Value"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tree.header().setSectionResizeMode(1, QHeaderView.Stretch)
        group_layout.addWidget(self.tree)

        layout.addWidget(group)

    def set_pyramid(self, pyramid, filepath=""):
        self.tree.clear()

        if filepath:
            self.title_label.setText(f"Dataset: {filepath.split('/')[-1]}")
        else:
            self.title_label.setText("Dataset Loaded")

        general = QTreeWidgetItem(["General"])
        general.setExpanded(True)
        self.tree.addTopLevelItem(general)
        QTreeWidgetItem(general, ["Axis Order", pyramid.axis_order])
        QTreeWidgetItem(general, ["Dimensions", str(pyramid.ndim)])
        QTreeWidgetItem(general, ["Resolution Levels", str(pyramid.nlayers)])
        QTreeWidgetItem(general, ["Data Type", str(pyramid.dtype)])
        QTreeWidgetItem(general, ["Tag/Name", str(pyramid.tag)])

        shape_item = QTreeWidgetItem(["Shape (Full Resolution)"])
        shape_item.setExpanded(True)
        self.tree.addTopLevelItem(shape_item)
        shape = pyramid.shape
        for i, ax in enumerate(pyramid.axis_order):
            QTreeWidgetItem(shape_item, [f"{ax.upper()}", str(shape[i])])

        chunks_item = QTreeWidgetItem(["Chunks (Full Resolution)"])
        chunks_item.setExpanded(True)
        self.tree.addTopLevelItem(chunks_item)
        chunks = pyramid.chunks
        for i, ax in enumerate(pyramid.axis_order):
            QTreeWidgetItem(chunks_item, [f"{ax.upper()}", str(chunks[i])])

        scales_item = QTreeWidgetItem(["Scales"])
        scales_item.setExpanded(True)
        self.tree.addTopLevelItem(scales_item)
        for pth, scale in pyramid.scales.items():
            pth_item = QTreeWidgetItem(scales_item, [f"Level {pth}", ""])
            for i, ax in enumerate(pyramid.axis_order):
                QTreeWidgetItem(pth_item, [f"{ax.upper()}", str(scale[i])])

        units_item = QTreeWidgetItem(["Units"])
        units_item.setExpanded(True)
        self.tree.addTopLevelItem(units_item)
        units = pyramid.unit_list
        if isinstance(units, list):
            for i, ax in enumerate(pyramid.axis_order):
                QTreeWidgetItem(units_item, [f"{ax.upper()}", str(units[i])])

        layers_item = QTreeWidgetItem(["Resolution Layers"])
        layers_item.setExpanded(True)
        self.tree.addTopLevelItem(layers_item)
        for pth in pyramid.resolution_paths:
            meta = pyramid.array_meta[pth]
            layer_item = QTreeWidgetItem(layers_item, [f"Level {pth}", ""])
            QTreeWidgetItem(layer_item, ["Shape", str(meta.get('shape', 'N/A'))])
            QTreeWidgetItem(layer_item, ["Chunks", str(meta.get('chunks', 'N/A'))])
            QTreeWidgetItem(layer_item, ["Compressor", str(meta.get('compressor', 'N/A'))])

        self.tree.expandAll()

    def clear(self):
        self.tree.clear()
        self.title_label.setText("No dataset loaded")
