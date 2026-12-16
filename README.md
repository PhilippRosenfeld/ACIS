# ACIS – Automated Camera & Imaging System

Bachelor thesis @ TU Wien / MPEI-OGS
Title: "High-resolution Planetary and Satellite Imaging"
Author: Philipp Rosenfeld

Lucky Imaging pipeline and automated camera control for 
high-resolution planetary and satellite imaging.

## Pipeline Overview
`main.py` runs the following stages in order, each configured via `config/config.yaml`:

1. **AutoExposure** ([control/autoexposure.py](control/autoexposure.py)) — searches for an exposure time that brings the target to the desired brightness.
2. **ObjectSearch** ([control/objectSearch.py](control/objectSearch.py)) — optional; if AutoExposure saturates at its maximum exposure (target likely out of frame), spirals the telescope to reacquire it, then reruns AutoExposure.
3. **AutoFocus** ([control/autofocus.py](control/autofocus.py), [control/autofocus_combined.py](control/autofocus_combined.py)) — hill-climbing search over focuser position, guided by a configurable sharpness metric ([utils/metrics.py](utils/metrics.py)).
4. **Capture** ([hardware/camera.py](hardware/camera.py)) — captures a sequence of frames at the final exposure/gain; color frames are debayered ([processing/debayer.py](processing/debayer.py)).
5. **ImageStacking** ([processing/imageStacking.py](processing/imageStacking.py)) — Lucky Imaging: selects and averages the sharpest regions across frames.
6. **ColorCorrection** ([processing/colorCorrection.py](processing/colorCorrection.py)) — optional; corrects color-camera white balance for atmospheric extinction based on the target's airmass ([utils/atmosphere.py](utils/atmosphere.py)).
7. **PostProcessing** ([processing/postprocessing.py](processing/postprocessing.py)) — optional; denoising, sharpening, and histogram stretching.

Each stage's output (raw stack, color-corrected, post-processed) is saved as a separate FITS file with metadata in the header (exposure, gain, focuser position, airmass, etc.).

## Requirements
- Python 3.10+
- Alpaca-compatible focuser and camera (e.g. ZWO ASI, QHY)

**Installation**
```bash
pip install -e ".[dev]"
```

## Hardware Setup
All devices are controlled via the ASCOM Alpaca REST protocol.
Each device runs behind a local Alpaca server (default: `127.0.0.1:11111`).
Configure device addresses and ports in `config/config.yaml`.

| Device     | Default Address    |
|------------|--------------------|
| Telescope  | 127.0.0.1:11111    |
| Camera     | 127.0.0.1:11111    |
| Focuser    | 127.0.0.1:11112    |


## Usage
```bash
python main.py
```
Parameters are configured via `config/config.yaml` — no command line arguments needed.

### Key Parameters

**Meta**
- `debug` — enables verbose debug logging.
- `profiler` — profiles the pipeline run with `cProfile` and dumps stage timings to `pipeline_profile.prof` on exit.
- `metric` — sharpness metric used by AutoFocus and image stacking. Options: `laplacian`, `tenengrad`, `brenner`, `fft`, `combined` (AutoFocus only: FFT direction test + Brenner hill climbing; image stacking then uses Brenner).

**Hardware**
- `address` — Alpaca server address.
- `device_number` — index of the device on the Alpaca server.
- `camera_name` — substring used to pick a specific camera when multiple are connected (e.g. `'385'` for an OSC, `'6200'` for a mono camera). Leave `null` to use the first camera found.

**AutoExposure**
- `exposure_min` / `exposure_max` — optional user-defined limits in seconds to narrow the coarse search range. Hardware limits are used as fallback if not set.
- `target_percentile` — brightness percentile used as the control signal (default: 99.99). A high percentile focuses on the bright planet rather than the dark background.
- `target_fraction` — desired brightness as a fraction of the sensor maximum ADU (default: 0.9, i.e. 90% of 65535 for a 16-bit camera).
- `measurement_roi_fraction` — fraction of the frame (centered) used when measuring brightness during the search.
- `max_iterations` — maximum number of fine-search iterations after the coarse search. (default: 10)
- `search_gain` — camera gain used during autofocus/autoexposure search.
- `capture_gain` — camera gain used for the final science capture.
- `object_search` — if the first autoexposure saturates at `exposure_max` (target likely out of frame), run a spiral search ([control/objectSearch.py](control/objectSearch.py)) with the telescope to reacquire it before retrying autoexposure.

**AutoFocus**
- `n_frames` — base number of frames averaged per sharpness measurement. Higher values reduce noise but increase runtime. Automatically increased at finer steps (up to `4 × n_frames`) to maintain signal-to-noise ratio.
- `min_step_size` — hill climbing stops when the step size falls below this value. Defines the theoretical accuracy limit of the algorithm. In practice, noise limits accuracy to approximately `initial_step_size / 4` regardless of min_step_size — compensate with higher `n_frames`.
- `start_pos` — starting focuser position in steps. Set to a negative value to use the focuser's current position. Set this if the expected focus position is approximately known.
- `initial_step_size` — starting step size for the direction test and hill climbing. Should be large enough to span the expected focus uncertainty.
- `debug_save` — save intermediate focus-sweep frames to disk for later inspection.

**ImageStacking**
- `enabled` — if disabled, only a single frame is captured and used as the result.
- `frames` — number of frames captured for stacking.
- `region_size` - size of regions used in image stacking. If the image size is not a multiple of the region size, outer edge will be cut off. Smaller values may result in higher quality images but require more time.
- `avg_frames` - number of frames used to construct the stacked region. E.g. if avg_frames = 5, the 5 best regions will be used for the final region. Higher avg_frames may smoothe out noise, but will decrease the final quality.
- `feathering` - float value ranging from 0 to 1. 0 corresponds to none, while 1 to full gaussian border smoothing between the regions.

**Capture**
- `output` - Directory in which the images are to be saved.
- `roi_w` / `roi_h`  - Width and height of the ROI.
- `roi_x` / `roi_y`  - x and y coordinates for the top left corner of the ROI. If set to a negative value, it will automatically be chosen.

**Color Correction**
- `enabled` — for color (OSC) cameras, applies an atmospheric-extinction-based white balance correction ([processing/colorCorrection.py](processing/colorCorrection.py)) using the target's airmass at capture time. Saved as a separate `captured_postcc*.fits` output alongside the uncorrected result.

**Post-Processing**
- `enabled` — runs the post-processing pipeline ([processing/postprocessing.py](processing/postprocessing.py)) on the stacked result and saves it as a separate `postprocessing_*.fits` output.
- `denoising.enabled` / `method` — `bilateral` or `nlm` (non-local means), plus their respective tuning parameters (`bilateral_d`, `bilateral_sigma_color`, `bilateral_sigma_space`, `nlm_h`, `nlm_template_window`, `nlm_search_window`).
- `unsharp_masking.enabled` / `strength` / `blur_radius` — classic unsharp mask sharpening.
- `laplacian_pyramid.enabled` / `levels` / `weights` — multi-scale Laplacian pyramid sharpening; `weights` sets the per-level boost factor.
- `histogram_stretching.enabled` / `method` / `low_pct` / `high_pct` / `beta` — contrast stretching, either `lin` (linear, percentile clipping) or `asinh` (asinh stretch with the given `beta`).

**Station Information**
- `latitude` / `longitude` — geographic coordinates of the observatory in decimal degrees.
- `altitude` — elevation above sea level in meters. Used for airmass-based color correction.

## Project Structure
```
.
├── main.py        Pipeline entry point
├── config/        config.yaml
├── hardware/      Alpaca device wrappers (telescope, camera, focuser)
├── control/       AutoExposure, AutoFocus and ObjectSearch controllers
├── processing/    Lucky Imaging pipeline (debayering, stacking, color correction, post-processing)
├── utils/         Config loading, logging, sharpness metrics, atmospheric model
├── scripts/       Standalone scripts for benchmarking, validation and thesis figures (see Scripts)
├── tests/         Unit tests and mock devices
```

## Scripts
`scripts/` contains standalone tools used during development of the thesis, run independently of `main.py`:
- `metric_test.py`, `metricEval.py`, `simulate_direction.py`, `autofocus_combined_testscript.py` — evaluation and simulation of sharpness metrics and AutoFocus direction-test strategies.
- `pp_benchmark.py`, `benchmark_ppmethods.py` — timing and quality benchmarking of post-processing methods.
- `g2v_validation.py` — captures a G2V reference star to validate the color correction model against known photometric ratios.
- `framecount_comparison.py`, `framecount_evaluate.py` — stack a saved raw sequence at different frame counts and selection fractions, then evaluate the resulting sharpness, background noise and stacking runtime.
- `plot_runtime_breakdown.py`, `graph.py` — generate the runtime and atmospheric-transmission figures used in the thesis.
- `star_test.py`, `pipeline_test.py`, `processing_test.py` — manual end-to-end/hardware smoke tests.

## Tests
```bash
python -m pytest tests/
```

## Configuration
All parameters are in `config/config.yaml` — hardware addresses,
exposure limits, autofocus search range, and imaging settings.
No source code changes needed for different hardware setups or targets.

## Contact
If you found any problems, contact e12314158@student.tuwien.ac.at