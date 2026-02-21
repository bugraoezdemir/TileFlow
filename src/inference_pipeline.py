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

    @staticmethod
    def _parse_model_metadata(model):
        input_spec = model.inputs[0]
        output_spec = model.outputs[0]

        model_spatial_ids = set()
        for ax in input_spec.axes:
            if str(ax.type) == 'space':
                model_spatial_ids.add(str(ax.id))
        is_3d = 'z' in model_spatial_ids

        halo_map = {}
        for ax in output_spec.axes:
            if str(ax.type) == 'space' and hasattr(ax, 'halo') and ax.halo:
                halo_map[str(ax.id)] = int(ax.halo)

        c_in = 1
        c_out = 1
        for ax in input_spec.axes:
            if str(ax.type) == 'channel':
                if hasattr(ax, 'size') and isinstance(ax.size, int):
                    c_in = ax.size
        for ax in output_spec.axes:
            if str(ax.type) == 'channel':
                if hasattr(ax, 'size') and isinstance(ax.size, int):
                    c_out = ax.size

        min_tile = 64
        tile_step = 16
        for ax in input_spec.axes:
            if str(ax.type) == 'space':
                sz = ax.size
                if hasattr(sz, 'min'):
                    min_tile = max(min_tile, sz.min)
                if hasattr(sz, 'step') and sz.step:
                    tile_step = max(tile_step, sz.step)

        target_tile = 256
        if target_tile < min_tile:
            target_tile = min_tile
        n_steps = max(0, (target_tile - min_tile) // tile_step)
        tile_size = min_tile + n_steps * tile_step

        return {
            'is_3d': is_3d,
            'halo_map': halo_map,
            'c_in': c_in,
            'c_out': c_out,
            'tile_size': tile_size,
            'model_spatial_ids': model_spatial_ids,
        }

    def _run_with_bioimageio(self, output_path, progress_callback=None, status_callback=None):
        from bioimageio.core import load_description, predict as bio_predict
        import itertools

        model_id = self.model_info.get("id", self.model_info.get("nickname", ""))
        if status_callback:
            status_callback.emit(f"Loading model '{model_id}' from BioImage Model Zoo...")

        model = load_description(model_id)

        if progress_callback:
            progress_callback.emit(5)

        model_name = getattr(model, 'name', model_id)
        if status_callback:
            status_callback.emit(f"Model loaded: {model_name}")

        meta = self._parse_model_metadata(model)
        is_3d = meta['is_3d']
        halo_map = meta['halo_map']
        c_in = meta['c_in']
        c_out = meta['c_out']
        tile_size = meta['tile_size']

        if status_callback:
            status_callback.emit(
                f"Inference config: {'3D' if is_3d else '2D'} model, "
                f"tile={tile_size}, halo={halo_map}, channels {c_in}->{c_out}"
            )

        if progress_callback:
            progress_callback.emit(10)

        pyr = self.input_pyramid
        total_paths = len(pyr.resolution_paths)
        axis_order = pyr.axis_order

        output_pyr = Pyramid()

        for level_idx, pth in enumerate(pyr.resolution_paths):
            if status_callback:
                status_callback.emit(
                    f"Lazy chunked inference on level {pth} "
                    f"({level_idx+1}/{total_paths})..."
                )

            layer = pyr.layers[pth]

            if isinstance(layer, zarr.Array):
                dask_arr = da.from_zarr(layer)
            elif isinstance(layer, da.Array):
                dask_arr = layer
            elif isinstance(layer, np.ndarray):
                dask_arr = da.from_array(layer)
            else:
                dask_arr = da.from_array(np.array(layer))

            ndim = dask_arr.ndim

            dim_to_ax = {}
            for di in range(ndim):
                dim_to_ax[di] = axis_order[di] if di < len(axis_order) else '?'

            c_ax_idx = None
            spatial_dim_indices = []
            non_spatial_non_c_dims = []

            for di in range(ndim):
                ax = dim_to_ax[di]
                if ax == 'c':
                    c_ax_idx = di
                elif ax in ('y', 'x') or (ax == 'z' and is_3d):
                    spatial_dim_indices.append(di)
                else:
                    non_spatial_non_c_dims.append(di)

            rechunk_spec = {}
            overlap_depth = {}
            overlap_boundary = {}

            for di in range(ndim):
                ax = dim_to_ax[di]
                if di in spatial_dim_indices:
                    dim_size = dask_arr.shape[di]
                    cs = min(tile_size, dim_size)
                    rechunk_spec[di] = cs
                    h = min(halo_map.get(ax, 0), dim_size // 2)
                    overlap_depth[di] = h
                    overlap_boundary[di] = 'reflect'
                else:
                    rechunk_spec[di] = -1
                    overlap_depth[di] = 0
                    overlap_boundary[di] = 'none'

            dask_rechunked = dask_arr.rechunk(rechunk_spec).astype(np.float32)

            if c_ax_idx is not None and c_out > c_in:
                pad_width = [(0, 0)] * ndim
                pad_width[c_ax_idx] = (0, c_out - c_in)
                dask_rechunked = da.pad(
                    dask_rechunked, pad_width, mode='constant', constant_values=0
                )
                dask_rechunked = dask_rechunked.rechunk({c_ax_idx: c_out})

            added_c_dim = False
            if c_ax_idx is None:
                insert_pos = 0
                for di in range(ndim):
                    if dim_to_ax[di] not in ('y', 'x', 'z'):
                        insert_pos = di + 1
                dask_rechunked = da.expand_dims(dask_rechunked, axis=insert_pos)
                c_ax_idx = insert_pos
                added_c_dim = True
                ndim += 1
                new_dim_to_ax = {}
                for di in range(ndim):
                    if di < insert_pos:
                        new_dim_to_ax[di] = dim_to_ax.get(di, '?')
                    elif di == insert_pos:
                        new_dim_to_ax[di] = 'c'
                    else:
                        new_dim_to_ax[di] = dim_to_ax.get(di - 1, '?')
                dim_to_ax = new_dim_to_ax
                spatial_dim_indices = [d + 1 if d >= insert_pos else d for d in spatial_dim_indices]
                non_spatial_non_c_dims = [d + 1 if d >= insert_pos else d for d in non_spatial_non_c_dims]
                overlap_depth = {
                    (k + 1 if k >= insert_pos else k): v for k, v in overlap_depth.items()
                }
                overlap_depth[insert_pos] = 0
                overlap_boundary = {
                    (k + 1 if k >= insert_pos else k): v for k, v in overlap_boundary.items()
                }
                overlap_boundary[insert_pos] = 'none'

                if c_out > 1:
                    pad_width = [(0, 0)] * ndim
                    pad_width[c_ax_idx] = (0, c_out - 1)
                    dask_rechunked = da.pad(
                        dask_rechunked, pad_width, mode='constant', constant_values=0
                    )
                    dask_rechunked = dask_rechunked.rechunk({c_ax_idx: c_out})

            _model = model
            _bio_predict = bio_predict
            _c_in = c_in
            _c_out = c_out
            _c_ax_idx = c_ax_idx
            _spatial_dims = set(spatial_dim_indices)
            _non_sc_dims = non_spatial_non_c_dims

            def predict_tile(block,
                             _model=_model,
                             _bio_predict=_bio_predict,
                             _c_in=_c_in,
                             _c_out=_c_out,
                             _c_ax_idx=_c_ax_idx,
                             _non_sc_dims=_non_sc_dims):
                bshape = block.shape
                bndim = len(bshape)
                result = np.empty(bshape, dtype=np.float32)

                if _non_sc_dims:
                    iter_ranges = [range(bshape[d]) for d in _non_sc_dims]
                    index_combos = list(itertools.product(*iter_ranges))
                else:
                    index_combos = [()]

                for idx_tuple in index_combos:
                    slc = [slice(None)] * bndim
                    for d, val in zip(_non_sc_dims, idx_tuple):
                        slc[d] = val

                    sub = block[tuple(slc)]

                    c_pos = _c_ax_idx - sum(1 for d in _non_sc_dims if d < _c_ax_idx)

                    input_slc = [slice(None)] * sub.ndim
                    input_slc[c_pos] = slice(0, _c_in)
                    model_input = sub[tuple(input_slc)]

                    model_input = model_input[np.newaxis, ...].astype(np.float32)

                    pred = _bio_predict(model=_model, inputs=model_input)
                    out_key = list(pred.members.keys())[0]
                    out_arr = pred.members[out_key].data.data
                    if hasattr(out_arr, 'numpy'):
                        out_arr = out_arr.numpy()
                    out_arr = np.array(out_arr, dtype=np.float32)

                    out_arr = out_arr[0]

                    out_slc = list(slc)
                    out_slc[_c_ax_idx] = slice(None)
                    result[tuple(out_slc)] = out_arr

                return result

            result_dask = da.map_overlap(
                predict_tile,
                dask_rechunked,
                depth=overlap_depth,
                boundary=overlap_boundary,
                trim=True,
                dtype=np.float32,
                meta=np.array([], dtype=np.float32),
            )

            if added_c_dim and c_out == 1:
                squeeze_slc = [slice(None)] * ndim
                squeeze_slc[c_ax_idx] = 0
                result_dask = result_dask[tuple(squeeze_slc)]
                ndim -= 1

            if c_ax_idx is not None and c_out < c_in and not added_c_dim:
                trim_slc = [slice(None)] * ndim
                trim_slc[c_ax_idx] = slice(0, c_out)
                result_dask = result_dask[tuple(trim_slc)]

            if status_callback:
                status_callback.emit(
                    f"Computing tiles for level {pth} "
                    f"(tile-by-tile via dask)..."
                )

            result_computed = result_dask.compute(scheduler='synchronous')

            if not output_pyr.has_axes:
                output_pyr.parse_axes(axis_order, unit_list=pyr.unit_list)

            scale = pyr.get_scale(pth)
            translation = pyr.get_translation(pth)
            zarr_meta = pyr.array_meta[pth].copy()
            zarr_meta['dtype'] = np.float32

            out_shape = list(result_computed.shape)
            out_chunks = []
            for di in range(len(out_shape)):
                ax = axis_order[di] if di < len(axis_order) else '?'
                if ax in ('y', 'x') or (ax == 'z' and is_3d):
                    out_chunks.append(min(tile_size, out_shape[di]))
                else:
                    out_chunks.append(out_shape[di])
            zarr_meta['chunks'] = tuple(out_chunks)

            result_as_dask = da.from_array(result_computed, chunks=tuple(out_chunks))
            output_pyr.add_layer(result_as_dask, pth, scale, translation, zarr_meta=zarr_meta)

            if progress_callback:
                progress = int(10 + (70 * (level_idx + 1) / total_paths))
                progress_callback.emit(progress)

        if status_callback:
            status_callback.emit("Saving output as OME-Zarr...")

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
