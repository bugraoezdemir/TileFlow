import numpy as np
import dask.array as da
from skimage.morphology import ball
from scipy.ndimage import gaussian_filter, zoom
from ome_zarr_pyramid.core.pyramid import Pyramid


def create_synthetic_3d_nuclei(shape=(96, 192, 192), num_nuclei=30, seed=42):
    rng = np.random.RandomState(seed)
    volume = rng.normal(loc=30, scale=5, size=shape).astype(np.float32)

    for _ in range(num_nuclei):
        cz = rng.randint(10, shape[0] - 10)
        cy = rng.randint(15, shape[1] - 15)
        cx = rng.randint(15, shape[2] - 15)
        rz = rng.randint(3, 8)
        ry = rng.randint(5, 14)
        rx = rng.randint(5, 14)
        intensity = rng.uniform(120, 230)

        zz, yy, xx = np.ogrid[
            max(0, cz-rz):min(shape[0], cz+rz+1),
            max(0, cy-ry):min(shape[1], cy+ry+1),
            max(0, cx-rx):min(shape[2], cx+rx+1)
        ]
        dist = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        mask = (dist <= 1.0).astype(np.float32)
        mask = gaussian_filter(mask, sigma=1.5)
        mask = mask / (mask.max() + 1e-8)

        volume[
            max(0, cz-rz):min(shape[0], cz+rz+1),
            max(0, cy-ry):min(shape[1], cy+ry+1),
            max(0, cx-rx):min(shape[2], cx+rx+1)
        ] += mask * intensity

    volume = gaussian_filter(volume, sigma=0.8)
    volume = np.clip(volume, 0, 255).astype(np.uint8)
    return volume


def build_3d_multiscale(volume_3d):
    data_5d = volume_3d[np.newaxis, np.newaxis, :, :, :]

    scales = {
        '0': data_5d,
        '1': zoom(data_5d.astype(np.float32), (1, 1, 0.5, 0.5, 0.5), order=1).astype(np.uint8),
        '2': zoom(data_5d.astype(np.float32), (1, 1, 0.25, 0.25, 0.25), order=1).astype(np.uint8),
    }
    return scales


def create_3d_ome_zarr(output_path="test_data/synthetic_3d_nuclei.ome.zarr"):
    print("Generating synthetic 3D nuclei volume...")
    volume = create_synthetic_3d_nuclei(shape=(96, 192, 192), num_nuclei=30)
    print(f"  3D volume shape: {volume.shape}, dtype: {volume.dtype}")
    print(f"  Value range: [{volume.min()}, {volume.max()}]")

    print("Building 3D multiscale pyramid...")
    scales = build_3d_multiscale(volume)

    pyr = Pyramid()
    axis_order = 'tczyx'
    unit_list = ['second', 'channel', 'micrometer', 'micrometer', 'micrometer']
    pyr.parse_axes(axis_order, unit_list=unit_list)

    scale_factors = {
        '0': [1.0, 1.0, 1.0, 0.5, 0.5],
        '1': [1.0, 1.0, 2.0, 1.0, 1.0],
        '2': [1.0, 1.0, 4.0, 2.0, 2.0],
    }
    translation = [0.0, 0.0, 0.0, 0.0, 0.0]

    for pth, arr in scales.items():
        print(f"  Adding resolution level '{pth}': shape={arr.shape}")
        chunk_z = min(32, arr.shape[2])
        chunk_y = min(96, arr.shape[3])
        chunk_x = min(96, arr.shape[4])
        chunks = (1, 1, chunk_z, chunk_y, chunk_x)
        dask_arr = da.from_array(arr, chunks=chunks)
        zarr_meta = {
            'chunks': chunks,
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

    print("\nVerifying written 3D dataset...")
    verify_pyr = Pyramid()
    verify_pyr.from_zarr(output_path)
    print(f"  Resolution paths: {verify_pyr.resolution_paths}")
    print(f"  Axis order: {verify_pyr.axis_order}")
    for pth in verify_pyr.resolution_paths:
        layer = verify_pyr.layers[pth]
        print(f"  Level '{pth}': shape={layer.shape}, dtype={layer.dtype}")

    return output_path


if __name__ == "__main__":
    create_3d_ome_zarr()
