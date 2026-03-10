import os
import re
import json
import base64
import io
import traceback
import threading
import logging
import sys
import sysconfig
from pathlib import Path
from typing import Any, cast

import numpy as np
import dask.array as da
import zarr
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from ome_zarr_pyramid.core.pyramid import Pyramid
from src.bioimageio_runner import (
    BioimageioJobConfig,
    BioimageioJobResult,
    cache_bioimageio_model,
    list_bioimageio_models,
    run_bioimageio_job,
)
from src.cellpose_runner import CELLPOSE_MODEL_PRESETS, CellposeJobConfig, run_cellpose_job

# Setup logging to stdout
logging.basicConfig(stream=sys.stdout, level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _resolve_static_folder() -> str:
    module_root = Path(__file__).resolve().parent
    data_root = Path(sysconfig.get_path("data"))
    candidates = [
        module_root / "client" / "dist",
        data_root / "share" / "tileflow" / "client" / "dist",
        Path(sys.prefix) / "share" / "tileflow" / "client" / "dist",
    ]
    for candidate in candidates:
        if (candidate / "index.html").exists():
            return str(candidate)
    return str(candidates[0])


app = Flask(__name__, static_folder=_resolve_static_folder(), static_url_path="")
CORS(app)

state = {
    "input_pyramid": None,
    "output_pyramid": None,
    "output_variant_pyramids": {},
    "input_path": "",
    "output_path": os.path.join(os.getcwd(), "output.zarr"),
    "output_variants": [],
    "output_default_variant": "",
    "processing": False,
    "stop_requested": False,
    "progress": 0,
    "status_message": "Ready",
}


def _selected_output_variant(variant: str = "") -> str:
    requested = str(variant or "").strip()
    if requested and requested in state["output_variant_pyramids"]:
        return requested
    default_variant = str(state.get("output_default_variant") or "").strip()
    if default_variant and default_variant in state["output_variant_pyramids"]:
        return default_variant
    if state["output_variant_pyramids"]:
        return next(iter(state["output_variant_pyramids"]))
    return ""


def _get_pyramid_for_source(source: str, variant: str = ""):
    if source == "input":
        return state["input_pyramid"]
    selected_variant = _selected_output_variant(variant)
    if selected_variant:
        return state["output_variant_pyramids"].get(selected_variant)
    return state["output_pyramid"]


@app.route("/")
def serve_frontend():
    static_folder = app.static_folder or "client/dist"
    return send_from_directory(static_folder, "index.html")


@app.route("/api/status")
def get_status():
    has_input = state["input_pyramid"] is not None
    has_output = state["output_pyramid"] is not None
    return jsonify({
        "has_input": has_input,
        "has_output": has_output,
        "input_path": state["input_path"],
        "output_path": state["output_path"],
        "output_variants": state["output_variants"],
        "output_default_variant": state["output_default_variant"],
        "processing": state["processing"],
        "progress": state["progress"],
        "status_message": state["status_message"],
    })


@app.route("/api/available-devices")
def get_available_devices():
    devices = ["cpu"]
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                devices.append(f"cuda:{i}" if torch.cuda.device_count() > 1 else "cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            devices.append("mps")
    except ImportError:
        pass
    return jsonify({"devices": devices})


@app.route("/api/cellpose-models")
def get_cellpose_models():
    return jsonify({"models": CELLPOSE_MODEL_PRESETS})


@app.route("/api/bioimage-models")
def get_bioimage_models():
    return jsonify({"models": list_bioimageio_models()})


@app.route("/api/cache-bioimage-model", methods=["POST"])
def cache_bioimage_model_endpoint():
    data = request.json or {}
    model_id = str(data.get("model_id") or "").strip()
    rdf_source = str(data.get("rdf_source") or "").strip()
    if not model_id or not rdf_source:
        return jsonify({"error": "model_id and rdf_source are required"}), 400

    try:
        model_info = cache_bioimageio_model(model_id, rdf_source)
        return jsonify({"success": True, "model": model_info})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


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

        dask_data = da.from_array(data, chunks=cast(Any, (1, 1, 256, 256)))
        pyr.add_layer(dask_data, '0', [1.0, 1.0, 0.5, 0.5])

        data_ds = data[:, :, ::2, ::2]
        dask_ds = da.from_array(data_ds, chunks=cast(Any, (1, 1, 128, 128)))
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
        state["output_pyramid"] = None
        state["output_variant_pyramids"] = {}
        state["output_variants"] = []
        state["output_default_variant"] = ""
        state["progress"] = 0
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
    variant = request.args.get("variant", "")
    pyr = _get_pyramid_for_source(source, variant)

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

        slice_2d_array = np.asarray(slice_2d, dtype=np.float64)

        vmin = float(slice_2d_array.min())
        vmax = float(slice_2d_array.max())
        if vmax > vmin:
            normalized = ((slice_2d_array - vmin) / (vmax - vmin) * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(slice_2d_array, dtype=np.uint8)

        from PIL import Image
        img = Image.fromarray(normalized, mode="L")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.read()).decode("utf-8")

        return jsonify({
            "image": img_base64,
            "shape": list(slice_2d_array.shape),
            "vmin": vmin,
            "vmax": vmax,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/dataset-info")
def get_dataset_info():
    source = request.args.get("source", "input")
    variant = request.args.get("variant", "")
    pyr = _get_pyramid_for_source(source, variant)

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


@app.route("/api/axis-info", methods=["GET"])
def axis_info():
    """
    Return the non-spatial axes (t, c, z) and their sizes from the loaded input pyramid.
    Used by the frontend to build dynamic axis selection controls.
    """
    pyr = state["input_pyramid"]
    if pyr is None:
        return jsonify({"axes": []})

    axis_order = pyr.axis_order
    root_path = pyr.resolution_paths[0]
    shape = pyr.layers[root_path].shape

    axes = []
    for i, ax in enumerate(axis_order):
        if ax in ('t', 'c', 'z') and i < len(shape):
            axes.append({"axis": ax, "size": int(shape[i])})

    return jsonify({"axes": axes, "axis_order": axis_order})


@app.route("/api/run-processing", methods=["POST"])
def run_processing():
    if state["input_pyramid"] is None:
        return jsonify({"error": "No input dataset loaded"}), 400
    if state["processing"]:
        return jsonify({"error": "Processing already in progress"}), 400

    data = request.json or {}
    model_family = str(data.get("model_family") or "cellpose").strip().lower()
    model_name = str(data.get("model_name") or data.get("model_id") or "cpsam").strip()
    resolution_level = str(data.get("resolution_level") or state["input_pyramid"].refpath)
    device = str(data.get("device") or "cpu")
    output_path = str(data.get("output_path") or state["output_path"]).strip()
    if not output_path:
        return jsonify({"error": "No output path provided"}), 400

    output_path = os.path.expanduser(output_path)
    state["output_path"] = output_path

    def parse_optional_float(name):
        value = data.get(name)
        if value in (None, ""):
            return None
        return float(value)

    def parse_optional_int(name):
        value = data.get(name)
        if value in (None, ""):
            return None
        return int(value)

    def parse_optional_bool(name):
        value = data.get(name)
        if value in (None, ""):
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
        return bool(value)

    if model_family == "bioimageio":
        config = BioimageioJobConfig(
            model_id=str(data.get("model_id") or model_name),
            rdf_source=str(data.get("rdf_source") or "").strip(),
            resolution_level=resolution_level,
            output_path=output_path,
            device=device,
            time_index=int(data.get("time_index") or 0),
            channel_index=int(data.get("channel_index") or 0),
            region_memory_mb=int(data.get("region_memory_mb") or 512),
            tile_core_size=parse_optional_int("tile_core_size"),
            tile_halo_size=parse_optional_int("tile_halo_size"),
            halo_safety_margin=parse_optional_int("halo_safety_margin"),
            threshold=parse_optional_float("threshold"),
            invert_output=bool(parse_optional_bool("invert_output")),
            mask_output_path=str(data.get("mask_output_path") or "").strip(),
        )
    else:
        config = CellposeJobConfig(
            model_name=model_name,
            resolution_level=resolution_level,
            output_path=output_path,
            device=device,
            volume_mode=str(data.get("volume_mode") or "3d"),
            time_index=int(data.get("time_index") or 0),
            channel_index=int(data.get("channel_index") or 0),
            n_workers=int(data.get("n_workers") or 1),
            ncpus=int(data.get("ncpus") or 4),
            threads_per_worker=int(data.get("threads_per_worker") or 1),
            memory_limit=str(data.get("memory_limit") or "16GB"),
            use_processes=parse_optional_bool("use_processes"),
            diameter=float(data.get("diameter") or 30),
            flow_threshold=parse_optional_float("flow_threshold"),
            cellprob_threshold=parse_optional_float("cellprob_threshold"),
            blocksize_z=int(data.get("blocksize_z") or 64),
            blocksize_y=int(data.get("blocksize_y") or 256),
            blocksize_x=int(data.get("blocksize_x") or 256),
        )

    state["processing"] = True
    state["stop_requested"] = False
    state["progress"] = 0
    state["status_message"] = f"{model_family} will save output to: {output_path}"

    def run_in_thread():
        try:
            if model_family == "bioimageio":
                logger.info(
                    "BioImage.IO: model=%s device=%s level=%s region_memory_mb=%s",
                    config.model_id,
                    config.device,
                    config.resolution_level,
                    config.region_memory_mb,
                )
            else:
                logger.info(
                    "Cellpose distributed: model=%s device=%s mode=%s level=%s workers=%s ncpus=%s memory=%s",
                    config.model_name,
                    config.device,
                    config.volume_mode,
                    config.resolution_level,
                    config.n_workers,
                    config.ncpus,
                    config.memory_limit,
                )

            def progress_fn(pct: int) -> None:
                state["progress"] = pct
                if state["stop_requested"] and pct < 25:
                    raise InterruptedError("Processing stopped by user")

            def status_fn(msg: str) -> None:
                state["status_message"] = msg
                logger.info("Status: %s", msg)

            if model_family == "bioimageio":
                result = run_bioimageio_job(
                    state["input_path"],
                    config,
                    status_callback=status_fn,
                    progress_callback=progress_fn,
                )
            else:
                result = run_cellpose_job(
                    state["input_path"],
                    config,
                    status_callback=status_fn,
                    progress_callback=progress_fn,
                )

            if isinstance(result, BioimageioJobResult):
                output_variants = [
                    {
                        "id": "probability",
                        "label": "Probability map",
                        "path": result.probability_path,
                    }
                ]
                output_variant_pyramids = {}
                probability_pyramid = Pyramid()
                probability_pyramid.from_zarr(result.probability_path)
                output_variant_pyramids["probability"] = probability_pyramid
                default_variant = "probability"

                if result.mask_path:
                    mask_pyramid = Pyramid()
                    mask_pyramid.from_zarr(result.mask_path)
                    output_variant_pyramids["mask"] = mask_pyramid
                    output_variants.append(
                        {
                            "id": "mask",
                            "label": "Thresholded mask",
                            "path": result.mask_path,
                        }
                    )
                    default_variant = "mask"

                state["output_variant_pyramids"] = output_variant_pyramids
                state["output_variants"] = output_variants
                state["output_default_variant"] = default_variant
                state["output_pyramid"] = output_variant_pyramids[default_variant]
                if result.mask_path:
                    state["status_message"] = (
                        f"{model_family} complete! Probability: {result.probability_path} | "
                        f"Mask: {result.mask_path}"
                    )
                else:
                    state["status_message"] = f"{model_family} complete! Output saved to: {result.probability_path}"
            else:
                out_pyr = Pyramid()
                out_pyr.from_zarr(str(result))
                state["output_variant_pyramids"] = {"labels": out_pyr}
                state["output_variants"] = [{"id": "labels", "label": "Labels", "path": str(result)}]
                state["output_default_variant"] = "labels"
                state["output_pyramid"] = out_pyr
                state["status_message"] = f"{model_family} complete! Output saved to: {result}"
            state["progress"] = 100
            logger.info("%s inference completed successfully", model_family)

        except InterruptedError:
            logger.info("Processing cancelled by user")
            state["status_message"] = "Cancelled."
            state["progress"] = 0
        except Exception as e:
            logger.error(f"Processing error: {str(e)}")
            logger.error(traceback.format_exc())
            state["status_message"] = f"Error: {str(e)}"
            state["progress"] = 0
        finally:
            state["processing"] = False
            logger.info("Processing thread finished")

    threading.Thread(target=run_in_thread, daemon=True).start()
    return jsonify({"success": True, "message": "Processing started"})


@app.route("/api/stop-processing", methods=["POST"])
def stop_processing():
    if not state["processing"]:
        return jsonify({"message": "Not processing"}), 200
    state["stop_requested"] = True
    state["status_message"] = "Stop requested — cancelling after current tile..."
    return jsonify({"success": True})


@app.route("/api/output-path", methods=["GET", "POST"])
def output_path_endpoint():
    if request.method == "POST":
        data = request.json or {}
        new_path = data.get("output_path", "").strip()
        if new_path:
            expanded_path = os.path.expanduser(new_path)
            try:
                parent_dir = os.path.dirname(expanded_path) or os.getcwd()
                os.makedirs(parent_dir, exist_ok=True)
                state["output_path"] = expanded_path
                return jsonify({"success": True, "output_path": expanded_path})
            except Exception as e:
                return jsonify({"error": str(e)}), 400
        else:
            return jsonify({"error": "Path cannot be empty"}), 400
    else:
        # GET request
        return jsonify({"output_path": state["output_path"]})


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


def main() -> None:
    app.run(host="0.0.0.0", port=8000, debug=False)


if __name__ == "__main__":
    main()
