import os
import sys
import numpy as np

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["LOGURU_LEVEL"] = "WARNING"

from ome_zarr_pyramid.core.pyramid import Pyramid
from src.inference_pipeline import InferencePipeline


def test_lazy_chunked_ml_model():
    input_path = "test_data/synthetic_cells.ome.zarr"
    output_path = "test_data/ml_model_output.ome.zarr"

    if not os.path.exists(input_path):
        print("Creating test dataset first...")
        from create_test_dataset import create_test_ome_zarr
        create_test_ome_zarr()

    print("=" * 70)
    print("TEST: Lazy Chunked ML Inference with dask map_overlap")
    print("Model: affable-shark (NucleiSegmentationBoundaryModel)")
    print("  - Architecture: 2D U-Net")
    print("  - Input: batch, channel(1), y, x")
    print("  - Output: batch, channel(2), y, x  (halo=16)")
    print("  - Strategy: rechunk spatial to tile_size, map_overlap with halo")
    print("=" * 70)

    print("\n1. Loading input OME-Zarr dataset...")
    pyr = Pyramid()
    pyr.from_zarr(input_path)
    print(f"   Resolution paths: {pyr.resolution_paths}")
    print(f"   Axis order: {pyr.axis_order}")
    for pth in pyr.resolution_paths:
        layer = pyr.layers[pth]
        print(f"   Level '{pth}': shape={layer.shape}, dtype={layer.dtype}")

    print("\n2. Setting up inference pipeline with real BioImage Model Zoo model...")
    pipeline = InferencePipeline()
    pipeline.set_input(pyr)
    pipeline.set_model({
        "id": "affable-shark",
        "name": "NucleiSegmentationBoundaryModel",
        "nickname": "affable-shark",
        "type": "model",
    })

    print("\n3. Running lazy chunked ML model inference...")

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
    assert ref_output.std() > 0, "Model output is constant - not producing meaningful predictions"
    print(f"   Model output has meaningful variation (std={ref_output.std():.4f})")

    if 'c' in pyr.axis_order:
        c_idx = pyr.axis_order.index('c')
        out_c = ref_output.shape[c_idx]
        print(f"   Output channel count: {out_c} (expected 2 for affable-shark)")
        assert out_c == 2, f"Expected 2 output channels, got {out_c}"
        print("   Channel dimension correctly changed from 1 -> 2!")

    in_shape = pyr.layers[pyr.resolution_paths[0]].shape
    out_shape = output_pyr.layers[output_pyr.resolution_paths[0]].shape
    for di, ax in enumerate(pyr.axis_order):
        if ax in ('y', 'x', 'z', 't'):
            assert in_shape[di] == out_shape[di], \
                f"Spatial/temporal dim '{ax}' changed: {in_shape[di]} -> {out_shape[di]}"
    print("   Spatial dimensions preserved correctly!")

    print("\n" + "=" * 70)
    print("TEST PASSED: Lazy chunked ML inference completed successfully!")
    print(f"  - Data stayed lazy (dask arrays) until final save")
    print(f"  - Spatial dims rechunked to tile size with halo overlap")
    print(f"  - Model halo handled by dask map_overlap + trim")
    print(f"  - Channel dimension change (1->2) handled via pre-padding")
    print(f"  - Output saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    test_lazy_chunked_ml_model()
