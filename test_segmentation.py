import os
import sys
import numpy as np

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from ome_zarr_pyramid.core.pyramid import Pyramid
from src.inference_pipeline import InferencePipeline


def test_cell_segmentation():
    input_path = "test_data/synthetic_cells.ome.zarr"
    output_path = "test_data/segmentation_output.ome.zarr"

    if not os.path.exists(input_path):
        print("Creating test dataset first...")
        from create_test_dataset import create_test_ome_zarr
        create_test_ome_zarr()

    print("=" * 60)
    print("TEST: Cell Segmentation Pipeline")
    print("=" * 60)

    print("\n1. Loading input OME-Zarr dataset...")
    pyr = Pyramid()
    pyr.from_zarr(input_path)
    print(f"   Resolution paths: {pyr.resolution_paths}")
    print(f"   Axis order: {pyr.axis_order}")
    for pth in pyr.resolution_paths:
        layer = pyr.layers[pth]
        print(f"   Level '{pth}': shape={layer.shape}, dtype={layer.dtype}")

    print("\n2. Setting up inference pipeline with cell segmentation model...")
    pipeline = InferencePipeline()
    pipeline.set_input(pyr)
    pipeline.set_model({
        "id": "cell_segmentation",
        "name": "Cell Segmentation (Otsu + Watershed)",
        "type": "segmentation",
    })

    print("\n3. Running cell segmentation...")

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
        n_labels = len(np.unique(arr)) - (1 if 0 in arr else 0)
        print(f"   Level '{pth}': shape={layer.shape}, dtype={layer.dtype}")
        print(f"      Value range: [{arr.min()}, {arr.max()}]")
        print(f"      Unique labels (excluding background): {n_labels}")

    input_paths = set(pyr.resolution_paths)
    output_paths = set(output_pyr.resolution_paths)
    assert input_paths == output_paths, f"Mismatch: input {input_paths} vs output {output_paths}"
    print("\n   All resolution levels preserved!")

    ref_layer = np.array(output_pyr.layers[output_pyr.resolution_paths[0]])
    assert ref_layer.max() > 0, "Segmentation produced no labels!"
    print(f"   Segmentation successful - found labeled regions!")

    print("\n" + "=" * 60)
    print("TEST PASSED: Cell segmentation completed successfully!")
    print(f"Output saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    test_cell_segmentation()
