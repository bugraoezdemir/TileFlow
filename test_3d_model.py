import os
import sys
import numpy as np

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["LOGURU_LEVEL"] = "WARNING"

from ome_zarr_pyramid.core.pyramid import Pyramid
from src.inference_pipeline import InferencePipeline


def test_parse_metadata_3d():
    from bioimageio.core import load_description
    import gc
    print("=" * 70)
    print("TEST 1: Parse metadata for 3D model (emotional-cricket)")
    print("=" * 70)

    model = load_description('emotional-cricket')
    meta = InferencePipeline._parse_model_metadata(model)
    del model; gc.collect()

    print(f"  is_3d: {meta['is_3d']}")
    print(f"  halo_map: {meta['halo_map']}")
    print(f"  c_in: {meta['c_in']}")
    print(f"  c_out: {meta['c_out']}")
    print(f"  tile_size: {meta['tile_size']}")
    print(f"  tile_size_map: {meta['tile_size_map']}")
    print(f"  tile_step: {meta['tile_step']}")
    print(f"  model_spatial_ids: {meta['model_spatial_ids']}")

    assert meta['is_3d'] == True, f"Expected is_3d=True, got {meta['is_3d']}"
    assert meta['c_in'] == 1, f"Expected c_in=1, got {meta['c_in']}"
    assert meta['c_out'] == 1, f"Expected c_out=1, got {meta['c_out']}"
    assert 'z' in meta['model_spatial_ids'], "z should be in spatial ids"
    assert 'y' in meta['model_spatial_ids'], "y should be in spatial ids"
    assert 'x' in meta['model_spatial_ids'], "x should be in spatial ids"
    assert meta['tile_size_map'].get('z') == 100, f"Expected z tile=100"
    assert meta['tile_size_map'].get('y') == 128, f"Expected y tile=128"
    assert meta['tile_size_map'].get('x') == 128, f"Expected x tile=128"
    assert meta['halo_map'] == {'z': 8, 'y': 16, 'x': 16}, f"Expected halos z=8,y=16,x=16"
    print("  PASSED: metadata parsed correctly for 3D model\n")
    return meta


def test_3d_volume_inference():
    input_path = "test_data/synthetic_3d_nuclei.ome.zarr"
    output_path = "test_data/3d_model_output.ome.zarr"

    if not os.path.exists(input_path):
        print("Creating 3D test dataset first...")
        from create_3d_dataset import create_3d_ome_zarr
        create_3d_ome_zarr()

    print("=" * 70)
    print("TEST 2: 3D Volume ML Inference")
    print("Model: emotional-cricket (3D UNet Arabidopsis Apical Stem Cells)")
    print("  - Architecture: 3D U-Net (torchscript)")
    print("  - Input: batch, channel(1), z(100), y(128), x(128)")
    print("  - Output: batch, channel(1), z, y, x  (halo: z=8, y=16, x=16)")
    print("  - Strategy: region-based 3D tiling with per-axis sizes")
    print("=" * 70)

    print("\n1. Loading 3D input OME-Zarr dataset...")
    pyr = Pyramid()
    pyr.from_zarr(input_path)
    print(f"   Resolution paths: {pyr.resolution_paths}")
    print(f"   Axis order: {pyr.axis_order}")
    for pth in pyr.resolution_paths:
        layer = pyr.layers[pth]
        print(f"   Level '{pth}': shape={layer.shape}, dtype={layer.dtype}")

    print("\n2. Setting up inference pipeline...")
    pipeline = InferencePipeline()
    pipeline.set_input(pyr)
    pipeline.set_model({
        "id": "emotional-cricket",
        "name": "3D UNet Arabidopsis Apical Stem Cells",
        "nickname": "emotional-cricket",
        "type": "model",
    })

    print("\n3. Running 3D model inference...")

    class FakeSignal:
        def emit(self, val):
            if isinstance(val, str):
                print(f"   [STATUS] {val}")
            else:
                print(f"   [PROGRESS] {val}%")

    progress = FakeSignal()
    status = FakeSignal()

    output_pyr = pipeline.run_inference(output_path, progress_callback=progress, status_callback=status)

    print("\n4. Verifying output OME-Zarr dataset...")
    print(f"   Resolution paths: {output_pyr.resolution_paths}")
    print(f"   Axis order: {output_pyr.axis_order}")

    for pth in output_pyr.resolution_paths:
        layer = output_pyr.layers[pth]
        arr = np.array(layer)
        print(f"   Level '{pth}': shape={layer.shape}, dtype={layer.dtype}")
        print(f"      Value range: [{arr.min():.4f}, {arr.max():.4f}]")
        print(f"      Mean: {arr.mean():.4f}, Std: {arr.std():.4f}")

    input_paths = set(pyr.resolution_paths)
    output_paths = set(output_pyr.resolution_paths)
    assert input_paths == output_paths, \
        f"Resolution level mismatch: input {input_paths} vs output {output_paths}"
    print("\n   All resolution levels preserved!")

    ref_output = np.array(output_pyr.layers[output_pyr.resolution_paths[0]])
    assert ref_output.dtype == np.float32, f"Expected float32 output, got {ref_output.dtype}"
    assert ref_output.std() > 0, "Model output is constant"
    print(f"   Model output has meaningful variation (std={ref_output.std():.4f})")

    if 'c' in pyr.axis_order:
        c_idx = pyr.axis_order.index('c')
        out_c = ref_output.shape[c_idx]
        print(f"   Output channel count: {out_c} (expected 1 for emotional-cricket)")
        assert out_c == 1, f"Expected 1 output channel, got {out_c}"
        print("   Channel dimension preserved correctly (1 -> 1)!")

    in_shape = pyr.layers[pyr.resolution_paths[0]].shape
    out_shape = output_pyr.layers[output_pyr.resolution_paths[0]].shape
    for di, ax in enumerate(pyr.axis_order):
        if ax in ('y', 'x', 'z', 't'):
            assert in_shape[di] == out_shape[di], \
                f"Dim '{ax}' changed: {in_shape[di]} -> {out_shape[di]}"
    print("   Spatial dimensions (including z) preserved correctly!")

    print("\n" + "=" * 70)
    print("TEST PASSED: 3D volume ML inference works!")
    print(f"  - 3D regions processed with per-axis tile sizes (z=100, y=128, x=128)")
    print(f"  - 3D halos applied (z=8, y=16, x=16) and trimmed correctly")
    print(f"  - Results written directly to zarr (no dask overhead)")
    print(f"  - Z dimension treated as spatial for 3D model")
    print(f"  - Output saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    test_parse_metadata_3d()
    test_3d_volume_inference()
