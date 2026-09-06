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
from utils.atmosphere import airmass
from utils.logger import setup_logger

logger = setup_logger(debug=True)

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
OUTPUT_DIR = r'D:\Measurements\Philipp\CapObj\g2validation' 
CSV_PATH = os.path.join(OUTPUT_DIR, 'g2v_measurements.csv')
N_FRAMES = 100
SEARCH_GAIN = 100
ROI_SIZE = 304

CSV_FIELDS = [
    'timestamp', 'altitude', 'airmass', 'exposure',
    'R_raw', 'G_raw', 'B_raw', 'RG_measured', 'BG_measured',
    'w_R_model', 'w_B_model', 'RG_corrected', 'BG_corrected',
    'fits_path_raw', 'fits_path_postcc',
]


def measure_once(camera, ascom, ts, exposure_s):
    frames = camera.capture_sequence(exposure_s=exposure_s, n_frames=N_FRAMES)

    if camera.is_color:
        frames = debayer_sequence(frames, camera.bayer_pattern)

    # Simple mean stack instead of lucky-imaging region ranking: for
    # aperture photometry, an unweighted average avoids introducing a
    # channel-dependent bias from sharpness-based frame selection.
    result = np.mean(frames, axis=0).astype(np.uint16)

    obj_altitude = ascom.telescope.Altitude
    X = airmass(obj_altitude)

    gray = result[..., 1] if result.ndim == 3 else result
    cy, cx = np.unravel_index(np.argmax(gray), gray.shape)
    r = 15
    aperture = result[cy-r:cy+r, cx-r:cx+r, :].astype(np.float64)
    R_raw, G_raw, B_raw = aperture[..., 0].sum(), aperture[..., 1].sum(), aperture[..., 2].sum()

    w_R, w_G, w_B = channel_weights(X, A0=0.14)
    print(f"DEBUG: called with defaults, w_B={w_B}")

    logger.info(f"alt={obj_altitude:.1f} X={X:.2f}  "
               f"measured R/G={R_raw/G_raw:.3f} B/G={B_raw/G_raw:.3f}  "
               f"model w_R={w_R:.3f} w_B={w_B:.3f}  "
               f"corrected R/G={R_raw*w_R/G_raw:.3f} B/G={B_raw*w_B/G_raw:.3f}")

    # --- Save raw (uncorrected) result ---
    hdu_raw = fits.PrimaryHDU(np.moveaxis(result, -1, 0) if result.ndim == 3 else result)
    hdu_raw.header['ALT_DEG'] = round(obj_altitude, 2)
    hdu_raw.header['AIRMASS'] = round(X, 3)
    hdu_raw.header['EXPTIME'] = exposure_s
    hdu_raw.header['NFRAMES'] = N_FRAMES
    hdu_raw.header['WB_R'] = round(w_R, 4)
    hdu_raw.header['WB_B'] = round(w_B, 4)
    path_raw = os.path.join(OUTPUT_DIR, f'g2v_{ts}.fits')
    hdu_raw.writeto(path_raw, overwrite=True)
    logger.info(f"Raw result saved to {path_raw}")

    # --- Apply color correction and save separately ---
    result_cc = apply_color_correction(result.astype(np.float32), (w_R, w_G, w_B))
    result_cc = np.clip(result_cc, 0, 65535).astype(np.uint16)

    hdu_cc = fits.PrimaryHDU(np.moveaxis(result_cc, -1, 0) if result_cc.ndim == 3 else result_cc)
    hdu_cc.header = hdu_raw.header.copy()
    hdu_cc.header['CORRECTD'] = (True, 'Color correction applied')
    path_cc = os.path.join(OUTPUT_DIR, f'g2v_postcc_{ts}.fits')
    hdu_cc.writeto(path_cc, overwrite=True)
    logger.info(f"Color-corrected result saved to {path_cc}")

    return {
        'timestamp': ts, 'altitude': round(obj_altitude, 2), 'airmass': round(X, 3),
        'exposure': exposure_s,
        'R_raw': round(R_raw, 1), 'G_raw': round(G_raw, 1), 'B_raw': round(B_raw, 1),
        'RG_measured': round(R_raw/G_raw, 4), 'BG_measured': round(B_raw/G_raw, 4),
        'w_R_model': round(w_R, 4), 'w_B_model': round(w_B, 4),
        'RG_corrected': round(R_raw*w_R/G_raw, 4), 'BG_corrected': round(B_raw*w_B/G_raw, 4),
        'fits_path_raw': path_raw,
        'fits_path_postcc': path_cc,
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
        row = measure_once(camera, ascom, ts, 0.15)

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