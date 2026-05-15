# ACIS – Automated Camera & Imaging System

Bachelor thesis @ TU Wien / MPEI-OGS
Lucky Imaging pipeline and automated camera control for 
high-resolution planetary and satellite imaging.

## Requirements
- Python 3.10+
- Alpaca-compatible focuser and camera (e.g. ZWO ASI, QHY)

## Installation
```bash
pip install -e ".[dev]"
```

## Hardware Setup
All devices are controlled via the ASCOM Alpaca REST protocol.
Each device runs behind a local Alpaca server (default: `localhost:11111`).
Configure device addresses and ports in `config/config.yaml`.

| Device   | Default Address    |
|----------|--------------------|
| Camera   | localhost:11111    |
| Focuser  | localhost:11112    |


## Usage
```bash
python main.py
```
Parameters are configured via `config/config.yaml` — no command line arguments needed.

### Key Parameters

**Hardware**
- `address` — Alpaca server address.
- `device_number` — index of the device on the Alpaca server.

**AutoFocus**
- `initial_step_size` — starting step size for the direction test and hill climbing. Should be large enough to span the expected focus uncertainty.
- `min_step_size` — hill climbing stops when the step size falls below this value. Defines the theoretical accuracy limit of the algorithm. In practice, noise limits accuracy to approximately `initial_step_size / 4` regardless of min_step_size — compensate with higher `n_frames`.
- `n_frames` — base number of frames averaged per sharpness measurement. Higher values reduce noise but increase runtime. Automatically increased at finer steps (up to `8 × n_frames`) to maintain signal-to-noise ratio.
- `start_pos` — starting focuser position in steps. Defaults to the midpoint of the focuser range. Set this if the expected focus position is approximately known.

**AutoExposure**
- `target_percentile` — brightness percentile used as the control signal (default: 90). A high percentile focuses on the bright planet rather than the dark background.
- `target_fraction` — desired brightness as a fraction of the sensor maximum ADU (default: 0.5, i.e. 50% of 65535 for a 16-bit camera).
- `exposure_min` / `exposure_max` — optional user-defined limits in seconds to narrow the coarse search range. Hardware limits are used as fallback if not set.
- `max_iterations` — maximum number of fine-search iterations after the coarse search. (default: 10)

**Station Information**
- `latitude` / `longitude` — geographic coordinates of the observatory in decimal degrees.
- `altitude` — elevation above sea level in meters.

## Project structure
hardware/    Alpaca device wrappers (camera, focuser)
control/     AutoExposure and Autofocus controllers
processing/  Lucky Imaging pipeline (frame selection, stacking)
tests/       Unit tests and mock devices
config/      config.yaml

## Tests
```bash
python -m pytest tests/
```

## Configuration
All parameters are in `config/config.yaml` — hardware addresses,
exposure limits, autofocus search range, and imaging settings.
No source code changes needed for different hardware setups or targets.

## Known Problems
Project is WIP