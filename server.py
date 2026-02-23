import os
import json
import base64
import io
import traceback
import threading
import uuid

import numpy as np
import dask.array as da
import zarr
import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from ome_zarr_pyramid.core.pyramid import Pyramid
from src.inference_pipeline import InferencePipeline, BUILTIN_MODELS

app = Flask(__name__, static_folder="client/dist", static_url_path="")
CORS(app)

state = {
    "input_pyramid": None,
    "output_pyramid": None,
    "input_path": "",
    "pipeline": InferencePipeline(),
    "processing": False,
    "progress": 0,
    "status_message": "Ready",
    "models": [],
    "selected_model": None,
}

BIOIMAGE_IO_COLLECTION_URL = "https://raw.githubusercontent.com/bioimage-io/collection-bioimage-io/gh-pages/collection.json"
BIOIMAGE_IO_RDF_BASE = "https://raw.githubusercontent.com/bioimage-io/collection-bioimage-io/gh-pages/rdfs"
MODEL_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".bioimageio_cache")


@app.route("/")
def serve_frontend():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/status")
def get_status():
    has_input = state["input_pyramid"] is not None
    has_output = state["output_pyramid"] is not None
    return jsonify({
        "has_input": has_input,
        "has_output": has_output,
        "input_path": state["input_path"],
        "processing": state["processing"],
        "progress": state["progress"],
        "status_message": state["status_message"],
    })


@app.route("/api/builtin-models")
def get_builtin_models():
    models = []
    for model_id, info in BUILTIN_MODELS.items():
        models.append({
            "id": model_id,
            "name": info["name"],
            "description": info["description"],
            "type": info.get("type", ""),
        })
    return jsonify(models)


@app.route("/api/create-sample", methods=["POST"])
def create_sample_dataset():
    sample_dir = os.path.join(os.getcwd(), "sample_data.zarr")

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

        return _load_dataset_internal(sample_dir)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/load-dataset", methods=["POST"])
def load_dataset():
    data = request.json
    path = data.get("path", "")
    if not path:
        return jsonify({"error": "No path provided"}), 400
    return _load_dataset_internal(path)


def _load_dataset_internal(path):
    try:
        pyr = Pyramid()
        pyr.from_zarr(path)
        state["input_pyramid"] = pyr
        state["input_path"] = path
        state["pipeline"].set_input(pyr)
        state["status_message"] = f"Dataset loaded: {path}"

        metadata = _extract_metadata(pyr, path)
        return jsonify({
            "success": True,
            "path": path,
            "metadata": metadata,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _extract_metadata(pyramid, filepath=""):
    meta = {
        "name": filepath.split("/")[-1] if filepath else "Dataset",
        "axis_order": pyramid.axis_order,
        "ndim": pyramid.ndim,
        "nlayers": pyramid.nlayers,
        "dtype": str(pyramid.dtype),
        "tag": str(pyramid.tag),
        "shape": list(pyramid.shape),
        "chunks": list(pyramid.chunks),
        "resolution_paths": list(pyramid.resolution_paths),
        "layers": [],
    }

    for pth in pyramid.resolution_paths:
        arr_meta = pyramid.array_meta[pth]
        scale = list(pyramid.get_scale(pth))
        layer_info = {
            "path": pth,
            "shape": list(arr_meta.get("shape", [])),
            "chunks": list(arr_meta.get("chunks", [])),
            "compressor": str(arr_meta.get("compressor", "N/A")),
            "scale": scale,
        }
        meta["layers"].append(layer_info)

    units = pyramid.unit_list
    if isinstance(units, list):
        meta["units"] = [str(u) for u in units]

    scales = {}
    for pth, scale in pyramid.scales.items():
        scales[pth] = [float(s) for s in scale]
    meta["scales"] = scales

    return meta


@app.route("/api/slice-image")
def get_slice_image():
    source = request.args.get("source", "input")
    pyr = state["input_pyramid"] if source == "input" else state["output_pyramid"]

    if pyr is None:
        return jsonify({"error": f"No {source} dataset loaded"}), 400

    resolution = request.args.get("resolution", pyr.refpath)
    slice_params = request.args.get("slices", "{}")
    try:
        slice_dict = json.loads(slice_params)
    except json.JSONDecodeError:
        slice_dict = {}

    try:
        layer = pyr.layers[resolution]
        axis_order = pyr.axis_order
        shape = pyr.array_meta[resolution]["shape"]

        slicing = []
        for i, ax in enumerate(axis_order):
            if ax in ("y", "x"):
                slicing.append(slice(None))
            elif ax in slice_dict:
                val = int(slice_dict[ax])
                val = max(0, min(val, shape[i] - 1))
                slicing.append(val)
            else:
                slicing.append(0)

        slicing = tuple(slicing)

        if isinstance(layer, da.Array):
            slice_2d = layer[slicing].compute()
        elif isinstance(layer, zarr.Array):
            slice_2d = np.array(layer[slicing])
        elif isinstance(layer, np.ndarray):
            slice_2d = layer[slicing]
        else:
            slice_2d = np.array(layer[slicing])

        while slice_2d.ndim > 2:
            slice_2d = slice_2d[0]

        if slice_2d.dtype != np.float64:
            slice_2d = slice_2d.astype(np.float64)

        vmin = float(slice_2d.min())
        vmax = float(slice_2d.max())
        if vmax > vmin:
            normalized = ((slice_2d - vmin) / (vmax - vmin) * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(slice_2d, dtype=np.uint8)

        from PIL import Image
        img = Image.fromarray(normalized, mode="L")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.read()).decode("utf-8")

        return jsonify({
            "image": img_base64,
            "shape": list(slice_2d.shape),
            "vmin": vmin,
            "vmax": vmax,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/dataset-info")
def get_dataset_info():
    source = request.args.get("source", "input")
    pyr = state["input_pyramid"] if source == "input" else state["output_pyramid"]

    if pyr is None:
        return jsonify({"error": f"No {source} dataset loaded"}), 400

    axis_order = pyr.axis_order
    resolution_levels = []
    for pth in pyr.resolution_paths:
        shape = pyr.array_meta[pth]["shape"]
        sliders = []
        for i, ax in enumerate(axis_order):
            if ax not in ("y", "x"):
                sliders.append({
                    "axis": ax,
                    "max": shape[i] - 1,
                    "label": ax.upper(),
                })
        resolution_levels.append({
            "path": pth,
            "shape": list(shape),
            "sliders": sliders,
        })

    return jsonify({
        "axis_order": axis_order,
        "resolution_levels": resolution_levels,
    })


@app.route("/api/fetch-models", methods=["POST"])
def fetch_models():
    try:
        response = requests.get(BIOIMAGE_IO_COLLECTION_URL, timeout=30)
        response.raise_for_status()
        collection = response.json()
    except Exception:
        collection = _fallback_models()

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
                "nickname": item.get("nickname", item.get("id", "")),
            }
            models.append(model_info)

    state["models"] = models
    return jsonify({"models": models, "count": len(models)})


def _fallback_models():
    return {"collection": [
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


@app.route("/api/download-model", methods=["POST"])
def download_model():
    data = request.json
    model_id = data.get("model_id", "")
    if not model_id:
        return jsonify({"error": "No model_id provided"}), 400

    try:
        os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
        model_dir = os.path.join(MODEL_CACHE_DIR, model_id)
        os.makedirs(model_dir, exist_ok=True)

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

        rdf_path = os.path.join(model_dir, "rdf.yaml")
        if rdf_content:
            with open(rdf_path, 'w') as f:
                f.write(rdf_content)
            return jsonify({"model_id": model_id, "model_dir": model_dir, "rdf_path": rdf_path})
        else:
            return jsonify({"model_id": model_id, "model_dir": model_dir, "rdf_path": None,
                          "note": "Model spec could not be downloaded."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/run-processing", methods=["POST"])
def run_processing():
    if state["input_pyramid"] is None:
        return jsonify({"error": "No input dataset loaded"}), 400
    if state["processing"]:
        return jsonify({"error": "Processing already in progress"}), 400

    data = request.json or {}
    model_id = data.get("model_id")
    threshold = data.get("threshold")
    use_threshold = data.get("use_threshold", False)

    if model_id and model_id in BUILTIN_MODELS:
        model = BUILTIN_MODELS[model_id]
    elif model_id:
        model = {"id": model_id, "name": model_id, "nickname": model_id}
    else:
        model = BUILTIN_MODELS["demo_gaussian"]

    state["pipeline"].set_model(model)

    if use_threshold and threshold is not None:
        state["pipeline"].postprocess_threshold = float(threshold)
    else:
        state["pipeline"].postprocess_threshold = None

    output_path = os.path.join(os.getcwd(), "output.zarr")

    state["processing"] = True
    state["progress"] = 0
    state["status_message"] = "Processing..."

    def run_in_thread():
        try:
            class ProgressEmitter:
                def emit(self, val):
                    state["progress"] = val

            class StatusEmitter:
                def emit(self, msg):
                    state["status_message"] = msg

            result = state["pipeline"].run_inference(
                output_path,
                progress_callback=ProgressEmitter(),
                status_callback=StatusEmitter(),
            )
            state["output_pyramid"] = result
            state["status_message"] = "Processing complete!"
            state["progress"] = 100
        except Exception as e:
            state["status_message"] = f"Error: {str(e)}"
            state["progress"] = 0
        finally:
            state["processing"] = False

    thread = threading.Thread(target=run_in_thread, daemon=True)
    thread.start()

    return jsonify({"success": True, "message": "Processing started"})


@app.route("/api/list-zarr-dirs")
def list_zarr_dirs():
    base_dir = request.args.get("path", os.getcwd())
    try:
        entries = []
        for name in sorted(os.listdir(base_dir)):
            full = os.path.join(base_dir, name)
            if os.path.isdir(full):
                is_zarr = name.endswith(".zarr")
                entries.append({"name": name, "path": full, "is_zarr": is_zarr, "is_dir": True})
        return jsonify({"entries": entries, "current": base_dir})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
