# OME-Zarr AI Processor

## Overview
A Python-based PyQt5 GUI application for AI-powered n-dimensional image processing. The app natively works with OME-Zarr datasets using the `ome_zarr_pyramid` library for reading and writing, and integrates with the BioImage Model Zoo for pretrained model access.

## Current State
- MVP version with functional GUI, dataset loading, visualization, model browsing, and processing pipeline
- Uses ome_zarr_pyramid library (cloned as a sub-project in `libs/ome_zarr_pyramid/`) installed in editable mode
- BioImage Model Zoo browser with search and filtering
- Chunk-based lazy loading image viewer using pyqtgraph
- Built-in ML models: Cell Segmentation (Otsu + Watershed), Edge Detection (Sobel), Demo Gaussian Filter
- Synthetic test dataset generator and headless segmentation test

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
├── create_test_dataset.py       # Synthetic 2D cell OME-Zarr generator
├── create_3d_dataset.py         # Synthetic 3D nuclei volume OME-Zarr generator
├── test_segmentation.py         # Headless segmentation test script
├── test_bioimage_model.py       # 2D BioImage Model Zoo inference test (affable-shark)
├── test_3d_model.py             # 3D BioImage Model Zoo inference test (emotional-cricket)
├── test_data/                   # Generated test datasets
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
- bioimageio.core (BioImage Model Zoo model loading and inference)
- torch (PyTorch CPU, deep learning backend)
- onnxruntime (ONNX inference backend)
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
- 2026-02-22: ImplicitOutputShape support and broad model compatibility
  - Fixed _parse_model_metadata to handle bioimageio v0.4 ImplicitOutputShape (reference_tensor, scale, offset lists)
  - Models like powerful-fish, loyal-squid, thoughtful-turtle, noisy-fish now parse correctly
  - Binary segmentation threshold: GUI checkbox + spinbox converts probability maps to 0/1
  - Model loading uses nickname instead of DOI for bioimageio.core compatibility
  - Removed silent fallback to demo filter; errors now surface properly to user
  - Tested 11 working models (2D + 3D): affable-shark, emotional-cricket, passionate-t-rex, powerful-fish, loyal-squid, thoughtful-turtle, noisy-fish, loyal-parrot, conscientious-seashell, wild-whale, pioneering-rhino, laid-back-lobster
  - Known incompatible: efficient-chipmunk (needs plantseg), joyful-deer (deprecated v0.4 ScaleLinearKwargs)
- 2026-02-22: 3D volumetric model support with per-axis tile sizes
  - Added create_3d_dataset.py: generates 3D synthetic nuclei volume (tczyx: 1x1x96x192x192) with 3-level pyramid
  - Fixed _parse_model_metadata to handle both string axes format ('bczyx') and structured axis objects (SpaceInputAxis etc.)
  - Per-axis tile_size_map for 3D models with non-uniform spatial dimensions (e.g., z=100, y=128, x=128)
  - Fixed-shape model detection (tile_step=0) uses exact model input sizes
  - Per-axis halo_map support (e.g., z=8, y=16, x=16) for proper 3D halo trimming
  - Successfully tested with emotional-cricket (3D UNet, torchscript) on 3D volume
  - Both 2D (affable-shark) and 3D (emotional-cricket) models pass end-to-end tests
- 2026-02-21: Region-based ML inference with direct zarr I/O
  - Replaced dask map_overlap approach (caused graph construction timeouts) with direct region-based tiling
  - Creates output zarr group, iterates over spatial regions with halo overlap, runs bioimageio model per region, trims halo, writes directly to zarr arrays
  - Handles channel dimension changes (e.g., 1->2 for affable-shark) by writing OME-Zarr multiscales metadata directly
  - Supports 2D models on tczyx data: iterates over non-spatial dims (t, z), processes (c, y, x) regions
  - Successfully tested with affable-shark U-Net model across all resolution levels
- 2025-02-21: Added built-in ML models, test dataset, and segmentation test
  - Added Cell Segmentation (Otsu + Watershed), Edge Detection (Sobel) as built-in models
  - Created synthetic cell test dataset generator (create_test_dataset.py)
  - Headless segmentation test (test_segmentation.py) validates end-to-end pipeline
  - Built-in model dropdown added to GUI for quick model selection
  - Inference pipeline refactored with proper chunk-aware processing and output dtype support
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
- Add batch processing support
- Advanced multi-dimensional visualization with viewport-based chunk streaming
- Model parameter configuration interface
- Training capabilities for fine-tuning pretrained models
- Add more 3D model tests with different weight formats (pytorch_state_dict, onnx)
