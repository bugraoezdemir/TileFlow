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
        from bioimageio.core import load_description, predict

        model_id = self.model_info.get("id", self.model_info.get("nickname", ""))
        if status_callback:
            status_callback.emit(f"Loading model '{model_id}' from BioImage Model Zoo...")

        model = load_description(model_id)

        if progress_callback:
            progress_callback.emit(10)

        model_name = getattr(model, 'name', model_id)
        if status_callback:
            status_callback.emit(f"Model loaded: {model_name}")

        input_axes = []
        output_axes = []
        if hasattr(model, 'inputs') and model.inputs:
            for ax in model.inputs[0].axes:
                input_axes.append((str(ax.id), str(ax.type)))
        if hasattr(model, 'outputs') and model.outputs:
            for ax in model.outputs[0].axes:
                output_axes.append((str(ax.id), str(ax.type)))

        if status_callback:
            status_callback.emit(f"Model axes - input: {[a[0] for a in input_axes]}, output: {[a[0] for a in output_axes]}")

        out_channel_count = None
        for ax_id, ax_type in output_axes:
            if ax_type == 'channel':
                for oax in model.outputs[0].axes:
                    if str(oax.id) == ax_id and hasattr(oax, 'size') and isinstance(oax.size, int):
                        out_channel_count = oax.size

        pyr = self.input_pyramid
        total_paths = len(pyr.resolution_paths)
        axis_order = pyr.axis_order

        output_pyr = Pyramid()

        for i, pth in enumerate(pyr.resolution_paths):
            if status_callback:
                status_callback.emit(f"Running ML inference on resolution level {pth} ({i+1}/{total_paths})...")

            layer = pyr.layers[pth]
            chunks = pyr.array_meta[pth].get('chunks', None)

            if isinstance(layer, zarr.Array):
                input_data = np.array(layer)
            elif isinstance(layer, da.Array):
                input_data = layer.compute()
            else:
                input_data = np.array(layer)

            spatial_h, spatial_w = input_data.shape[-2], input_data.shape[-1]

            c_idx = axis_order.find('c') if 'c' in axis_order else -1
            has_channel_in_input = c_idx >= 0

            leading_shape = input_data.shape[:-2]
            if has_channel_in_input:
                rel_c_idx = c_idx
                iter_axes = list(range(len(leading_shape)))
                if rel_c_idx < len(leading_shape):
                    iter_axes.remove(rel_c_idx)
                    n_channels_in = leading_shape[rel_c_idx]
                else:
                    n_channels_in = 1
                    iter_axes = list(range(len(leading_shape)))
            else:
                n_channels_in = 1
                iter_axes = list(range(len(leading_shape)))

            non_c_shape = tuple(leading_shape[j] for j in iter_axes)
            n_iter = int(np.prod(non_c_shape)) if non_c_shape else 1

            flat_data = input_data.reshape(-1, spatial_h, spatial_w)
            steps = n_channels_in
            n_groups = flat_data.shape[0] // steps

            all_outputs = []
            for gi in range(n_groups):
                channel_slices = flat_data[gi * steps:(gi + 1) * steps]

                if channel_slices.shape[0] == 1:
                    model_input = channel_slices[np.newaxis, :, :, :]
                else:
                    model_input = channel_slices[np.newaxis, :, :, :]
                model_input = model_input.astype(np.float32)

                result = predict(model=model, inputs=model_input)
                output_key = list(result.members.keys())[0]
                output_tensor = result.members[output_key]
                output_arr = output_tensor.data.data
                if hasattr(output_arr, 'numpy'):
                    output_arr = output_arr.numpy()
                output_arr = np.array(output_arr, dtype=np.float32)

                while output_arr.ndim > 3 and output_arr.shape[0] == 1:
                    output_arr = output_arr[0]

                all_outputs.append(output_arr)

                if progress_callback and n_groups > 1:
                    slice_progress = int(10 + (70 * (i + gi / n_groups) / total_paths))
                    progress_callback.emit(slice_progress)

            stacked = np.concatenate(all_outputs, axis=0)

            if has_channel_in_input and out_channel_count and out_channel_count != n_channels_in:
                new_leading = list(non_c_shape)
                new_leading.insert(rel_c_idx, out_channel_count)
                output_data = stacked.reshape(*new_leading, spatial_h, spatial_w)
            else:
                output_data = stacked.reshape(*leading_shape, spatial_h, spatial_w)

            out_axis_order = axis_order
            out_unit_list = pyr.unit_list

            if not output_pyr.has_axes:
                output_pyr.parse_axes(out_axis_order, unit_list=out_unit_list)

            scale = pyr.get_scale(pth)
            translation = pyr.get_translation(pth)
            zarr_meta = pyr.array_meta[pth].copy()
            zarr_meta['dtype'] = output_data.dtype
            out_chunks = list(chunks) if chunks else list(output_data.shape)
            while len(out_chunks) < output_data.ndim:
                out_chunks.insert(0, 1)
            out_chunks = tuple(min(c, s) for c, s in zip(out_chunks, output_data.shape))
            zarr_meta['chunks'] = out_chunks

            dask_output = da.from_array(output_data, chunks=out_chunks)
            output_pyr.add_layer(dask_output, pth, scale, translation, zarr_meta=zarr_meta)

            if progress_callback:
                progress = int(10 + (70 * (i + 1) / total_paths))
                progress_callback.emit(progress)

        if status_callback:
            status_callback.emit("Saving ML inference output as OME-Zarr...")

        if progress_callback:
            progress_callback.emit(85)

        try:
            output_pyr.retag(pyr.tag)
        except Exception:
            pass
        output_pyr.to_zarr(output_path, overwrite=True)

        if progress_callback:
            progress_callback.emit(95)

        self.output_pyramid = Pyramid()
        self.output_pyramid.from_zarr(output_path)

        if progress_callback:
            progress_callback.emit(100)

        if status_callback:
            status_callback.emit("ML inference complete!")

        return self.output_pyramid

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
