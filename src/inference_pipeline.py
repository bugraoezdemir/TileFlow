import os
import numpy as np
import dask.array as da
import zarr
from ome_zarr_pyramid.core.pyramid import Pyramid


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

    def run_inference(self, output_path, progress_callback=None, status_callback=None):
        if self.input_pyramid is None:
            raise ValueError("No input dataset loaded.")
        if self.model_info is None:
            raise ValueError("No model selected.")

        if status_callback:
            status_callback.emit("Preparing inference pipeline...")

        try:
            result = self._run_with_bioimageio(output_path, progress_callback, status_callback)
            return result
        except ImportError:
            if status_callback:
                status_callback.emit("bioimageio.core not available. Running demo processing...")
            return self._run_chunk_processing(output_path, self._demo_filter, progress_callback, status_callback)
        except Exception as e:
            if status_callback:
                status_callback.emit(f"Model inference failed: {str(e)}. Running demo processing...")
            return self._run_chunk_processing(output_path, self._demo_filter, progress_callback, status_callback)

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

    def _run_chunk_processing(self, output_path, process_fn, progress_callback=None, status_callback=None):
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

            processed = dask_layer.map_blocks(
                process_fn,
                dtype=dask_layer.dtype,
                meta=np.array([], dtype=dask_layer.dtype)
            )

            scale = pyr.get_scale(pth)
            translation = pyr.get_translation(pth)
            zarr_meta = pyr.array_meta[pth].copy()
            output_pyr.add_layer(processed, pth, scale, translation, zarr_meta=zarr_meta)

            if progress_callback:
                progress = int(10 + (70 * (i + 1) / total_paths))
                progress_callback.emit(progress)

        if status_callback:
            status_callback.emit("Saving output OME-Zarr with all resolution levels...")

        if progress_callback:
            progress_callback.emit(85)

        output_pyr.retag(pyr.tag)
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
