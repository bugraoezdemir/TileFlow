import os
import numpy as np
import dask.array as da
import zarr
from ome_zarr_pyramid.core.pyramid import Pyramid


BUILTIN_MODELS = {
    "demo_gaussian": {
        "id": "demo_gaussian",
        "name": "Demo Gaussian Filter",
        "description": "Simple Gaussian smoothing",
        "type": "filter",
    },
    "cell_segmentation": {
        "id": "cell_segmentation",
        "name": "Cell Segmentation (Otsu + Watershed)",
        "description": "Segments cells using adaptive thresholding and watershed algorithm",
        "type": "segmentation",
    },
    "edge_detection": {
        "id": "edge_detection",
        "name": "Edge Detection (Sobel)",
        "description": "Detects edges using Sobel gradient filter",
        "type": "filter",
    },
}


class InferencePipeline:
    def __init__(self):
        self.input_pyramid = None
        self.output_pyramid = None
        self.model_info = None
        self._model_loaded = False

    def set_input(self, pyramid):
        self.input_pyramid = pyramid

    def set_model(self, model_info):
        self.model_info = model_info

    @staticmethod
    def get_builtin_models():
        return BUILTIN_MODELS

    def run_inference(self, output_path, progress_callback=None, status_callback=None):
        if self.input_pyramid is None:
            raise ValueError("No input dataset loaded.")
        if self.model_info is None:
            raise ValueError("No model selected.")

        if status_callback:
            status_callback.emit("Preparing inference pipeline...")

        model_id = self.model_info.get("id", "")

        if model_id == "cell_segmentation":
            return self._run_chunk_processing(
                output_path, self._cell_segmentation,
                progress_callback, status_callback,
                output_dtype=np.uint16
            )
        elif model_id == "edge_detection":
            return self._run_chunk_processing(
                output_path, self._edge_detection,
                progress_callback, status_callback
            )
        elif model_id == "demo_gaussian":
            return self._run_chunk_processing(
                output_path, self._demo_filter,
                progress_callback, status_callback
            )
        else:
            try:
                result = self._run_with_bioimageio(output_path, progress_callback, status_callback)
                return result
            except ImportError:
                if status_callback:
                    status_callback.emit("bioimageio.core not available. Running demo processing...")
                return self._run_chunk_processing(
                    output_path, self._demo_filter,
                    progress_callback, status_callback
                )
            except Exception as e:
                if status_callback:
                    status_callback.emit(f"Model inference failed: {str(e)}. Falling back to demo.")
                return self._run_chunk_processing(
                    output_path, self._demo_filter,
                    progress_callback, status_callback
                )

    def _run_with_bioimageio(self, output_path, progress_callback=None, status_callback=None):
        import bioimageio.core
        from bioimageio.core import load_resource_description

        model_id = self.model_info.get("id", self.model_info.get("nickname", ""))
        if status_callback:
            status_callback.emit(f"Loading model '{model_id}' via bioimageio.core...")

        model = load_resource_description(model_id)

        if progress_callback:
            progress_callback.emit(10)

        if status_callback:
            status_callback.emit("Creating prediction pipeline...")

        prediction_pipeline = bioimageio.core.create_prediction_pipeline(bioimageio_model=model)

        def model_predict(block):
            try:
                result = bioimageio.core.prediction.predict(prediction_pipeline, block)
                if isinstance(result, (list, tuple)):
                    result = result[0]
                if isinstance(result, np.ndarray):
                    return result.astype(block.dtype)
                return np.array(result).astype(block.dtype)
            except Exception:
                return block

        if status_callback:
            status_callback.emit("Running chunk-based model inference on all resolution levels...")

        result = self._run_chunk_processing(output_path, model_predict, progress_callback, status_callback)

        try:
            prediction_pipeline.close()
        except Exception:
            pass

        return result

    def _run_chunk_processing(self, output_path, process_fn, progress_callback=None,
                              status_callback=None, output_dtype=None):
        pyr = self.input_pyramid
        total_paths = len(pyr.resolution_paths)

        output_pyr = Pyramid()
        if not output_pyr.has_axes:
            output_pyr.parse_axes(pyr.axis_order, unit_list=pyr.unit_list)

        for i, pth in enumerate(pyr.resolution_paths):
            if status_callback:
                status_callback.emit(f"Processing resolution level {pth} ({i+1}/{total_paths})...")

            layer = pyr.layers[pth]
            chunks = pyr.array_meta[pth].get('chunks', None)

            if isinstance(layer, zarr.Array):
                dask_layer = da.from_zarr(layer, chunks=chunks)
            elif isinstance(layer, np.ndarray):
                dask_layer = da.from_array(layer, chunks=chunks if chunks else 'auto')
            elif isinstance(layer, da.Array):
                dask_layer = layer
            else:
                dask_layer = da.from_array(np.array(layer), chunks=chunks if chunks else 'auto')

            dtype = output_dtype if output_dtype else dask_layer.dtype
            processed = dask_layer.map_blocks(
                process_fn,
                dtype=dtype,
                meta=np.array([], dtype=dtype)
            )

            scale = pyr.get_scale(pth)
            translation = pyr.get_translation(pth)
            zarr_meta = pyr.array_meta[pth].copy()
            if output_dtype:
                zarr_meta['dtype'] = output_dtype
            output_pyr.add_layer(processed, pth, scale, translation, zarr_meta=zarr_meta)

            if progress_callback:
                progress = int(10 + (70 * (i + 1) / total_paths))
                progress_callback.emit(progress)

        if status_callback:
            status_callback.emit("Saving output OME-Zarr with all resolution levels...")

        if progress_callback:
            progress_callback.emit(85)

        try:
            output_pyr.retag(pyr.tag)
        except Exception:
            pass
        output_pyr.to_zarr(output_path, overwrite=True)

        if progress_callback:
            progress_callback.emit(95)

        if status_callback:
            status_callback.emit(f"Output saved to {output_path}")

        self.output_pyramid = Pyramid()
        self.output_pyramid.from_zarr(output_path)

        if progress_callback:
            progress_callback.emit(100)

        if status_callback:
            status_callback.emit("Processing complete!")

        return self.output_pyramid

    def _demo_filter(self, block):
        from scipy.ndimage import gaussian_filter
        if block.size == 0:
            return block
        if block.ndim >= 2:
            filtered = gaussian_filter(block.astype(np.float64), sigma=1.0)
            return filtered.astype(block.dtype)
        return block

    def _cell_segmentation(self, block):
        from skimage.filters import threshold_otsu
        from skimage.morphology import remove_small_objects, binary_opening, disk
        from skimage.measure import label
        from skimage.segmentation import watershed
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        from skimage.feature import peak_local_max

        if block.size == 0:
            return block.astype(np.uint16)

        if block.ndim < 2:
            return block.astype(np.uint16)

        original_shape = block.shape
        if block.ndim > 2:
            spatial_shape = block.shape[-2:]
            block_flat = block.reshape(-1, *spatial_shape)
        else:
            block_flat = block[np.newaxis, ...]

        results = []
        for slice_2d in block_flat:
            smoothed = gaussian_filter(slice_2d.astype(np.float64), sigma=2.0)

            if smoothed.max() == smoothed.min():
                results.append(np.zeros(spatial_shape if block.ndim > 2 else block.shape[-2:], dtype=np.uint16))
                continue

            try:
                thresh = threshold_otsu(smoothed)
            except ValueError:
                results.append(np.zeros(slice_2d.shape, dtype=np.uint16))
                continue

            binary = smoothed > thresh
            binary = binary_opening(binary, disk(2))
            binary = remove_small_objects(binary, min_size=50)

            distance = distance_transform_edt(binary)

            coords = peak_local_max(distance, min_distance=10, labels=binary)
            if len(coords) == 0:
                labels = label(binary).astype(np.uint16)
            else:
                markers = np.zeros(distance.shape, dtype=np.int32)
                for idx, (r, c) in enumerate(coords, start=1):
                    markers[r, c] = idx
                labels = watershed(-distance, markers, mask=binary).astype(np.uint16)

            results.append(labels)

        result = np.stack(results, axis=0)
        result = result.reshape(original_shape)
        return result.astype(np.uint16)

    def _edge_detection(self, block):
        from skimage.filters import sobel
        from scipy.ndimage import gaussian_filter

        if block.size == 0:
            return block

        if block.ndim < 2:
            return block

        original_shape = block.shape
        if block.ndim > 2:
            spatial_shape = block.shape[-2:]
            block_flat = block.reshape(-1, *spatial_shape)
        else:
            block_flat = block[np.newaxis, ...]

        results = []
        for slice_2d in block_flat:
            smoothed = gaussian_filter(slice_2d.astype(np.float64), sigma=1.0)
            edges = sobel(smoothed)
            if edges.max() > 0:
                edges = (edges / edges.max() * np.iinfo(block.dtype).max).astype(block.dtype)
            else:
                edges = edges.astype(block.dtype)
            results.append(edges)

        result = np.stack(results, axis=0)
        result = result.reshape(original_shape)
        return result
