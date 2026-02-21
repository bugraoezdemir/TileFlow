# OME-Zarr AI Processor

## Overview
A Python-based PyQt5 GUI application for AI-powered n-dimensional image processing. The app natively works with OME-Zarr datasets using the `ome_zarr_pyramid` library for reading and writing, and integrates with the BioImage Model Zoo for pretrained model access.

## Current State
- MVP version with functional GUI, dataset loading, visualization, model browsing, and demo processing pipeline
- Uses ome_zarr_pyramid library (cloned as a sub-project in `libs/ome_zarr_pyramid/`) installed in editable mode
- BioImage Model Zoo browser with search and filtering
- Chunk-based lazy loading image viewer using pyqtgraph
- Demo Gaussian filter processing when bioimageio.core is not installed

## Project Architecture

### Directory Structure
```
/
├── main.py                      # Application entry point
├── src/
│   ├── __init__.py
│   ├── main_window.py           # Main PyQt5 window with layout
│   ├── zarr_viewer.py           # Chunk-based lazy loading image viewer (pyqtgraph)
│   ├── metadata_panel.py        # Dataset metadata display panel
│   ├── model_browser.py         # BioImage Model Zoo browser widget
│   ├── inference_pipeline.py    # Processing pipeline (model inference / demo filter)
│   └── workers.py               # QRunnable workers for background threading
├── libs/
│   └── ome_zarr_pyramid/        # Git clone (editable install) - push changes to its own repo
├── pyproject.toml               # Python dependencies
├── .gitignore
└── replit.md                    # This file
```

### Key Dependencies
- Python 3.11
- PyQt5 (GUI framework)
- pyqtgraph (scientific image visualization)
- ome_zarr_pyramid (OME-Zarr I/O, cloned from https://github.com/Euro-BioImaging/ome_zarr_pyramid)
- zarr v2.x (required by ome_zarr_pyramid)
- dask (lazy array operations)
- scipy (image filtering)
- numpy, pandas, scikit-image, matplotlib
- requests (BioImage Model Zoo API)

### Important Notes
- zarr must stay at v2.x (< 3.0) for ome_zarr_pyramid compatibility
- ome_zarr_pyramid is installed in editable mode (`pip install -e`) so code changes take effect immediately
- Changes to ome_zarr_pyramid can be committed and pushed to its own GitHub repository
- The app runs as a VNC desktop application (QT_QPA_PLATFORM=xcb)

## Recent Changes
- 2025-02-21: Initial project setup and MVP implementation
  - Created PyQt5 GUI with split viewer (input/output), metadata panel, model browser
  - Implemented chunk-based lazy loading viewer with dimension sliders
  - Added BioImage Model Zoo browser with search and category filtering
  - Created inference pipeline with demo Gaussian filter fallback
  - Set up ome_zarr_pyramid as editable install in libs/ directory

## User Preferences
- Uses ome_zarr_pyramid library for all OME-Zarr I/O operations
- PyQt5 for GUI (not Tkinter)
- BioImage Model Zoo as model source
- Chunk-based lazy loading for visualization
- ome_zarr_pyramid should maintain its own git history for independent pushes

## Next Steps
- Install bioimageio.core for actual model inference
- Add batch processing support
- Advanced multi-dimensional visualization with viewport-based chunk streaming
- Model parameter configuration interface
- Training capabilities for fine-tuning pretrained models
