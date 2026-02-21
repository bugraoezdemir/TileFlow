import numpy as np
import dask.array as da
from skimage.draw import disk, ellipse
from skimage.filters import gaussian
from scipy.ndimage import zoom
from ome_zarr_pyramid.core.pyramid import Pyramid


def create_synthetic_cells(shape=(256, 256), num_cells=15, seed=42):
    rng = np.random.RandomState(seed)
    image = rng.normal(loc=30, scale=5, size=shape).astype(np.float32)

    for _ in range(num_cells):
        cy = rng.randint(20, shape[0] - 20)
        cx = rng.randint(20, shape[1] - 20)
        ry = rng.randint(8, 25)
        rx = rng.randint(8, 25)
        intensity = rng.uniform(120, 220)

        rr, cc = ellipse(cy, cx, ry, rx, shape=shape)
        cell_mask = np.zeros(shape, dtype=np.float32)
        cell_mask[rr, cc] = 1.0
        cell_mask = gaussian(cell_mask, sigma=2.0)
        cell_mask = cell_mask / (cell_mask.max() + 1e-8)
        image += cell_mask * intensity

    image = gaussian(image, sigma=0.8)
    image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def build_multiscale_pyramid(image_2d):
    zstack = np.stack([
        image_2d,
        np.roll(image_2d, 10, axis=0),
        np.roll(image_2d, -10, axis=1),
    ], axis=0)

    data_5d = zstack[np.newaxis, np.newaxis, :, :, :]

    scales = {
        '0': data_5d,
        '1': zoom(data_5d.astype(np.float32), (1, 1, 1, 0.5, 0.5), order=1).astype(np.uint8),
        '2': zoom(data_5d.astype(np.float32), (1, 1, 1, 0.25, 0.25), order=1).astype(np.uint8),
    }
    return scales


def create_test_ome_zarr(output_path="test_data/synthetic_cells.ome.zarr"):
    print("Generating synthetic cell image...")
    image_2d = create_synthetic_cells()
    print(f"  2D image shape: {image_2d.shape}, dtype: {image_2d.dtype}")

    print("Building multiscale pyramid...")
    scales = build_multiscale_pyramid(image_2d)

    pyr = Pyramid()
    axis_order = 'tczyx'
    unit_list = ['second', 'channel', 'micrometer', 'micrometer', 'micrometer']
    pyr.parse_axes(axis_order, unit_list=unit_list)

    scale_factors = {
        '0': [1.0, 1.0, 1.0, 0.5, 0.5],
        '1': [1.0, 1.0, 1.0, 1.0, 1.0],
        '2': [1.0, 1.0, 1.0, 2.0, 2.0],
    }
    translation = [0.0, 0.0, 0.0, 0.0, 0.0]

    for pth, arr in scales.items():
        print(f"  Adding resolution level '{pth}': shape={arr.shape}")
        dask_arr = da.from_array(arr, chunks=(1, 1, 1, 128, 128))
        zarr_meta = {
            'chunks': (1, 1, 1, 128, 128),
            'dtype': arr.dtype,
            'compressor': 'default',
        }
        pyr.add_layer(
            dask_arr,
            pth,
            scale=scale_factors[pth],
            translation=translation,
            zarr_meta=zarr_meta,
        )

    print(f"Writing OME-Zarr to '{output_path}'...")
    pyr.to_zarr(output_path, overwrite=True)
    print("Done!")

    print("\nVerifying written dataset...")
    verify_pyr = Pyramid()
    verify_pyr.from_zarr(output_path)
    print(f"  Resolution paths: {verify_pyr.resolution_paths}")
    print(f"  Axis order: {verify_pyr.axis_order}")
    for pth in verify_pyr.resolution_paths:
        layer = verify_pyr.layers[pth]
        print(f"  Level '{pth}': shape={layer.shape}, dtype={layer.dtype}")

    return output_path


if __name__ == "__main__":
    create_test_ome_zarr()
