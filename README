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