import os
import sys
import numpy as np

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["LOGURU_LEVEL"] = "WARNING"

from ome_zarr_pyramid.core.pyramid import Pyramid
from src.inference_pipeline import InferencePipeline


def test_real_ml_model():
    input_path = "test_data/synthetic_cells.ome.zarr"
    output_path = "test_data/ml_model_output.ome.zarr"

    if not os.path.exists(input_path):
        print("Creating test dataset first...")
        from create_test_dataset import create_test_ome_zarr
        create_test_ome_zarr()

    print("=" * 60)
    print("TEST: Real BioImage Model Zoo ML Model")
    print("Model: affable-shark (NucleiSegmentationBoundaryModel)")
    print("  - Architecture: 2D U-Net")
    print("  - Task: Nuclei boundary prediction")
    print("  - Framework: PyTorch")
    print("=" * 60)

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

    print("\n3. Running real ML model inference (this downloads the model + weights)...")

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
    assert input_paths == output_paths, f"Resolution level mismatch: input {input_paths} vs output {output_paths}"
    print("\n   All resolution levels preserved!")

    ref_output = np.array(output_pyr.layers[output_pyr.resolution_paths[0]])
    assert ref_output.dtype == np.float32, f"Expected float32 output, got {ref_output.dtype}"
    assert ref_output.std() > 0, "Model output is constant - likely not producing meaningful predictions"
    print(f"   Model output has meaningful variation (std={ref_output.std():.4f})")

    print("\n" + "=" * 60)
    print("TEST PASSED: Real ML model inference completed successfully!")
    print(f"Model: affable-shark (NucleiSegmentationBoundaryModel)")
    print(f"Output saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    test_real_ml_model()
