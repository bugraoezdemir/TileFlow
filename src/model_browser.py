import json
import os
import requests
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QTreeWidget, QTreeWidgetItem, QTextEdit, QGroupBox, QProgressBar,
    QMessageBox, QComboBox, QSplitter, QHeaderView
)
from PyQt5.QtCore import Qt, QThreadPool
from src.workers import Worker


BIOIMAGE_IO_COLLECTION_URL = "https://raw.githubusercontent.com/bioimage-io/collection-bioimage-io/gh-pages/collection.json"
BIOIMAGE_IO_RDF_BASE = "https://raw.githubusercontent.com/bioimage-io/collection-bioimage-io/gh-pages/rdfs"

MODEL_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".bioimageio_cache")


class ModelBrowser(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.models = []
        self.selected_model = None
        self.threadpool = QThreadPool()
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        search_group = QGroupBox("Search BioImage Model Zoo")
        search_layout = QHBoxLayout(search_group)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search models by name, task, or tag...")
        self.search_input.returnPressed.connect(self._filter_models)
        search_layout.addWidget(self.search_input)

        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["All", "Segmentation", "Denoising", "Classification", "Restoration", "Detection"])
        self.filter_combo.currentTextChanged.connect(self._filter_models)
        search_layout.addWidget(self.filter_combo)

        self.refresh_btn = QPushButton("Refresh Models")
        self.refresh_btn.clicked.connect(self.fetch_models)
        search_layout.addWidget(self.refresh_btn)
        layout.addWidget(search_group)

        splitter = QSplitter(Qt.Vertical)

        self.model_tree = QTreeWidget()
        self.model_tree.setHeaderLabels(["Name", "Tags", "Framework"])
        self.model_tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.model_tree.itemClicked.connect(self._on_model_selected)
        splitter.addWidget(self.model_tree)

        detail_widget = QWidget()
        detail_layout = QVBoxLayout(detail_widget)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setMaximumHeight(200)
        detail_layout.addWidget(self.detail_text)

        btn_layout = QHBoxLayout()
        self.download_btn = QPushButton("Download Selected Model")
        self.download_btn.setEnabled(False)
        self.download_btn.clicked.connect(self._download_model)
        btn_layout.addWidget(self.download_btn)
        detail_layout.addLayout(btn_layout)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        detail_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Ready. Click 'Refresh Models' to browse the BioImage Model Zoo.")
        detail_layout.addWidget(self.status_label)

        splitter.addWidget(detail_widget)
        layout.addWidget(splitter)

    def fetch_models(self):
        self.refresh_btn.setEnabled(False)
        self.status_label.setText("Fetching models from BioImage Model Zoo...")
        worker = Worker(self._fetch_models_fn)
        worker.signals.result.connect(self._on_models_fetched)
        worker.signals.error.connect(self._on_fetch_error)
        worker.signals.finished.connect(lambda: self.refresh_btn.setEnabled(True))
        self.threadpool.start(worker)

    def _fetch_models_fn(self, progress_callback=None, status_callback=None):
        try:
            response = requests.get(BIOIMAGE_IO_COLLECTION_URL, timeout=30)
            response.raise_for_status()
            collection = response.json()
        except Exception:
            collection = self._fetch_fallback_models()

        models = []
        items = collection.get("collection", collection.get("resources", []))
        for item in items:
            if item.get("type") == "model":
                model_info = {
                    "id": item.get("id", "unknown"),
                    "name": item.get("name", item.get("id", "Unknown Model")),
                    "description": item.get("description", "No description available"),
                    "tags": item.get("tags", []),
                    "authors": item.get("authors", []),
                    "license": item.get("license", "Unknown"),
                    "source": item.get("source", item.get("rdf_source", "")),
                    "links": item.get("links", []),
                    "covers": item.get("covers", []),
                    "download_url": item.get("download_url", ""),
                    "nickname": item.get("nickname", item.get("id", "")),
                    "rdf_source": item.get("rdf_source", ""),
                    "versions": item.get("versions", []),
                }
                models.append(model_info)
        return models

    def _fetch_fallback_models(self):
        fallback = {"collection": [
            {"type": "model", "id": "affable-shark", "name": "Affable Shark - Nucleus Segmentation",
             "description": "U-Net model for nucleus segmentation in fluorescence microscopy",
             "tags": ["segmentation", "nuclei", "fluorescence", "2d", "unet"],
             "source": "https://bioimage.io/#/?id=affable-shark"},
            {"type": "model", "id": "chatty-frog", "name": "Chatty Frog - Cell Segmentation",
             "description": "Cell segmentation model for brightfield microscopy",
             "tags": ["segmentation", "cells", "brightfield", "2d"],
             "source": "https://bioimage.io/#/?id=chatty-frog"},
            {"type": "model", "id": "noisy-hero", "name": "Noisy Hero - Image Denoising",
             "description": "CARE model for image denoising in fluorescence microscopy",
             "tags": ["denoising", "fluorescence", "3d", "care"],
             "source": "https://bioimage.io/#/?id=noisy-hero"},
            {"type": "model", "id": "hiding-tiger", "name": "Hiding Tiger - Segmentation",
             "description": "StarDist model for object detection and segmentation",
             "tags": ["segmentation", "detection", "stardist", "2d"],
             "source": "https://bioimage.io/#/?id=hiding-tiger"},
        ]}
        return fallback

    def _on_models_fetched(self, models):
        self.models = models
        self._populate_tree(models)
        self.status_label.setText(f"Loaded {len(models)} models from BioImage Model Zoo.")

    def _on_fetch_error(self, error_msg):
        self.status_label.setText(f"Error fetching models. Using fallback list.")
        models = self._fetch_fallback_models()["collection"]
        parsed = []
        for item in models:
            if item.get("type") == "model":
                parsed.append({
                    "id": item.get("id", "unknown"),
                    "name": item.get("name", "Unknown"),
                    "description": item.get("description", ""),
                    "tags": item.get("tags", []),
                    "authors": [],
                    "license": "Unknown",
                    "source": item.get("source", ""),
                    "links": [],
                    "covers": [],
                    "download_url": "",
                    "nickname": item.get("id", ""),
                    "rdf_source": "",
                    "versions": [],
                })
        self.models = parsed
        self._populate_tree(parsed)

    def _populate_tree(self, models):
        self.model_tree.clear()
        for model in models:
            tags_str = ", ".join(model.get("tags", [])[:5])
            framework = self._detect_framework(model)
            item = QTreeWidgetItem([model["name"], tags_str, framework])
            item.setData(0, Qt.UserRole, model)
            self.model_tree.addTopLevelItem(item)

    def _detect_framework(self, model):
        tags = [t.lower() for t in model.get("tags", [])]
        if any("pytorch" in t or "torch" in t for t in tags):
            return "PyTorch"
        if any("tensorflow" in t or "tf" in t or "keras" in t for t in tags):
            return "TensorFlow"
        if any("onnx" in t for t in tags):
            return "ONNX"
        return "Unknown"

    def _filter_models(self):
        search_text = self.search_input.text().lower()
        category = self.filter_combo.currentText().lower()

        filtered = []
        for model in self.models:
            name_match = search_text in model["name"].lower() or search_text in model.get("description", "").lower()
            tag_match = any(search_text in t.lower() for t in model.get("tags", []))
            text_match = not search_text or name_match or tag_match

            if category == "all":
                cat_match = True
            else:
                cat_match = any(category in t.lower() for t in model.get("tags", []))
                if not cat_match:
                    cat_match = category in model.get("description", "").lower()

            if text_match and cat_match:
                filtered.append(model)

        self._populate_tree(filtered)
        self.status_label.setText(f"Showing {len(filtered)} of {len(self.models)} models.")

    def _on_model_selected(self, item, column):
        model = item.data(0, Qt.UserRole)
        if model is None:
            return
        self.selected_model = model
        self.download_btn.setEnabled(True)

        detail_lines = [
            f"<h3>{model['name']}</h3>",
            f"<p><b>ID:</b> {model['id']}</p>",
            f"<p><b>Description:</b> {model.get('description', 'N/A')}</p>",
            f"<p><b>Tags:</b> {', '.join(model.get('tags', []))}</p>",
            f"<p><b>License:</b> {model.get('license', 'Unknown')}</p>",
        ]
        if model.get('authors'):
            authors = model['authors']
            if isinstance(authors, list):
                if isinstance(authors[0], dict):
                    author_names = [a.get('name', str(a)) for a in authors]
                else:
                    author_names = [str(a) for a in authors]
                detail_lines.append(f"<p><b>Authors:</b> {', '.join(author_names)}</p>")
        if model.get('source'):
            detail_lines.append(f"<p><b>Source:</b> {model['source']}</p>")
        self.detail_text.setHtml("".join(detail_lines))

    def _download_model(self):
        if self.selected_model is None:
            return

        model_id = self.selected_model.get("id", "unknown")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.download_btn.setEnabled(False)
        self.status_label.setText(f"Downloading model spec for '{model_id}'...")

        worker = Worker(self._download_model_fn, model_id)
        worker.signals.result.connect(self._on_download_complete)
        worker.signals.error.connect(self._on_download_error)
        worker.signals.progress.connect(self.progress_bar.setValue)
        worker.signals.finished.connect(lambda: self.download_btn.setEnabled(True))
        self.threadpool.start(worker)

    def _download_model_fn(self, model_id, progress_callback=None, status_callback=None):
        os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
        model_dir = os.path.join(MODEL_CACHE_DIR, model_id)
        os.makedirs(model_dir, exist_ok=True)

        if progress_callback:
            progress_callback.emit(10)

        rdf_urls = [
            f"{BIOIMAGE_IO_RDF_BASE}/{model_id}/rdf.yaml",
            f"https://bioimage.io/api/v1/models/{model_id}/rdf.yaml",
        ]

        rdf_content = None
        for url in rdf_urls:
            try:
                resp = requests.get(url, timeout=15)
                if resp.status_code == 200:
                    rdf_content = resp.text
                    break
            except Exception:
                continue

        if progress_callback:
            progress_callback.emit(50)

        rdf_path = os.path.join(model_dir, "rdf.yaml")
        if rdf_content:
            with open(rdf_path, 'w') as f:
                f.write(rdf_content)
        else:
            info = {"id": model_id, "status": "spec_not_available",
                    "note": "Model spec could not be downloaded. You can use the model ID directly with bioimageio.core."}
            with open(os.path.join(model_dir, "info.json"), 'w') as f:
                json.dump(info, f, indent=2)

        if progress_callback:
            progress_callback.emit(100)

        return {"model_id": model_id, "model_dir": model_dir, "rdf_path": rdf_path if rdf_content else None}

    def _on_download_complete(self, result):
        self.progress_bar.setVisible(False)
        model_id = result["model_id"]
        if result.get("rdf_path"):
            self.status_label.setText(f"Model spec for '{model_id}' saved to {result['model_dir']}")
        else:
            self.status_label.setText(f"Model '{model_id}' info saved. Use bioimageio.core to download weights.")

    def _on_download_error(self, error_msg):
        self.progress_bar.setVisible(False)
        self.status_label.setText("Error downloading model.")
        QMessageBox.warning(self, "Download Error", f"Failed to download model:\n{error_msg}")

    def get_selected_model(self):
        return self.selected_model
