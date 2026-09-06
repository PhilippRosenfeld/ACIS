"""
g2v_validation_run.py — Single-shot capture and stack of the G2V
reference star (18 Scorpii), to validate the photometric color
correction model. Run this script manually each time you want a new
measurement (e.g. once now, once in 20 minutes, once in 40 minutes).

Each run appends one row to a shared CSV, recording altitude/airmass
alongside the measured vs. model-predicted channel ratios.
"""

import os
import csv
from datetime import datetime, timezone
from astropy.io import fits
import numpy as np

from control.autoexposure import AutoExposure
from hardware.camera import CameraController
from hardware.telescope import TelescopeController
from hardware.ascomConnection import ascomConnection
from processing.imageStacking import ImageStacking
from processing.debayer import debayer_sequence
from processing.colorCorrection import channel_weights, apply_color_correction
from utils.atmosphere import airmass_kasten_young
from utils.logger import setup_logger

logger = setup_logger(debug=True)

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
OUTPUT_DIR = r'D:\Measurements\Philipp\ACIS_test\g2v_validation'
CSV_PATH = os.path.join(OUTPUT_DIR, 'g2v_measurements.csv')
N_FRAMES = 30
SEARCH_GAIN = 100
ROI_SIZE = 300

CSV_FIELDS = [
    'timestamp', 'altitude', 'airmass', 'exposure',
    'R_raw', 'G_raw', 'B_raw', 'RG_measured', 'BG_measured',
    'w_R_model', 'w_B_model', 'RG_corrected', 'BG_corrected',
    'fits_path',
]


def measure_once(camera, telescope, ts):
    ae = AutoExposure(camera=camera, exposure_min=0.001, exposure_max=1.0,
                      target_percentile=99.9, target_fraction=0.7)
    optimal_exposure = ae.run(max_iterations=10)
    logger.info(f"AE converged: {optimal_exposure:.4f}s")

    frames = camera.capture_sequence(exposure_s=optimal_exposure, n_frames=N_FRAMES)

    if camera.is_color:
        frames = debayer_sequence(frames, camera.bayer_pattern)

    stacker = ImageStacking(images=frames, region_size=64,
                            avg_frames=5, feathering=0.5, metric='brenner')
    result = stacker.process()

    obj_altitude = telescope.altitude  # adjust property name if needed
    X = airmass_kasten_young(obj_altitude)

    gray = result[..., 1] if result.ndim == 3 else result
    cy, cx = np.unravel_index(np.argmax(gray), gray.shape)
    r = 15
    aperture = result[cy-r:cy+r, cx-r:cx+r, :].astype(np.float64)
    R_raw, G_raw, B_raw = aperture[..., 0].sum(), aperture[..., 1].sum(), aperture[..., 2].sum()

    w_R, w_G, w_B = channel_weights(X)

    logger.info(f"alt={obj_altitude:.1f} X={X:.2f}  "
               f"measured R/G={R_raw/G_raw:.3f} B/G={B_raw/G_raw:.3f}  "
               f"model w_R={w_R:.3f} w_B={w_B:.3f}  "
               f"corrected R/G={R_raw*w_R/G_raw:.3f} B/G={B_raw*w_B/G_raw:.3f}")

    hdu = fits.PrimaryHDU(np.moveaxis(result, -1, 0) if result.ndim == 3 else result)
    hdu.header['ALT_DEG'] = round(obj_altitude, 2)
    hdu.header['AIRMASS'] = round(X, 3)
    hdu.header['EXPTIME'] = optimal_exposure
    hdu.header['NFRAMES'] = N_FRAMES
    hdu.header['WB_R'] = round(w_R, 4)
    hdu.header['WB_B'] = round(w_B, 4)
    path = os.path.join(OUTPUT_DIR, f'g2v_{ts}.fits')
    hdu.writeto(path, overwrite=True)

    return {
        'timestamp': ts, 'altitude': round(obj_altitude, 2), 'airmass': round(X, 3),
        'exposure': round(optimal_exposure, 4),
        'R_raw': round(R_raw, 1), 'G_raw': round(G_raw, 1), 'B_raw': round(B_raw, 1),
        'RG_measured': round(R_raw/G_raw, 4), 'BG_measured': round(B_raw/G_raw, 4),
        'w_R_model': round(w_R, 4), 'w_B_model': round(w_B, 4),
        'RG_corrected': round(R_raw*w_R/G_raw, 4), 'BG_corrected': round(B_raw*w_B/G_raw, 4),
        'fits_path': path,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ascom = ascomConnection()
    ascom.connectTelescope()
    telescope = TelescopeController(ascom.telescope)

    camera = CameraController()
    camera.connect(camera_name='385')
    camera.gain = SEARCH_GAIN

    x, y = camera.auto_roi(ROI_SIZE, ROI_SIZE, exposure_s=0.05)
    logger.info(f"ROI centered at ({x},{y})")

    ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    logger.info(f"=== G2V measurement at {ts} ===")

    try:
        row = measure_once(camera, telescope, ts)

        # Append to CSV; write header only if the file doesn't exist yet
        file_exists = os.path.exists(CSV_PATH)
        with open(CSV_PATH, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        logger.info(f"Measurement appended to {CSV_PATH}")

    finally:
        ascom.disconnectAll()
        logger.info("Application finished")


if __name__ == '__main__':
    main()