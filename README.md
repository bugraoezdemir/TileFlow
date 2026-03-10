# TileFlow

TileFlow is a browser-based OME-Zarr processing tool for interactive Cellpose and BioImage.IO workflows. It serves a React frontend from a Flask backend, reads multiscale OME-Zarr datasets, runs AI models on selected image data, and writes the outputs back as OME-Zarr.

The tool currently focuses on the active web application in this repository:

- OME-Zarr loading, browsing, and slice viewing
- Cellpose (**CPSAM**) inference
- BioImage.IO (**49 app-visible models**) inference
- Probability output and optional thresholded mask export for BioImage.IO

## Installation

Install TileFlow directly from GitHub into a Python 3.11 environment:

```bash
pip install git+https://github.com/bugraoezdemir/TileFlow.git
```

This package includes multiple runtime dependencies needed by the active app path, including (but not limited to):

- `biapy`
- `cellpose`
- `bioimageio.core`
- `careamics`
- `onnxruntime`

## Launch

After installation, start the browser app with:

```bash
tileflow
```

The Flask server starts on `http://127.0.0.1:8000` and serves the packaged frontend.

If you are running from the source instead of an installed package, this also works:

```bash
python server.py
```

## Source Development

For development from the repository checkout:

```bash
pip install -e .
cd client
npm install
npm run build
cd ..
python server.py
```

The backend serves the built frontend from `client/dist`, so rebuild the client after frontend changes.

## Notes

- The active application is the Flask + React app rooted in `server.py`, `client/`, and `src/`.
- Active BioImage.IO support code is packaged from `src/bioimageio_support/`.
- At the moment, BioImage.IO model availability in the UI is filtered by the app's current validation results in `bioimageio_validation_results.json`.

## Repository

- Repository: https://github.com/bugraoezdemir/TileFlow
- Issue tracker: https://github.com/bugraoezdemir/TileFlow/issues
