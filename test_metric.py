"""
test_metrics.py — Capture frames across focus range and evaluate sharpness metrics.

For the bachelor thesis: compares Laplacian Variance, Tenengrad, and Brenner
Gradient at known focuser positions to find the best metric for planetary
imaging.
"""

import os
import csv
from datetime import datetime, timezone
from astropy.io import fits
import numpy as np
from utils.logger import setup_logger
from utils.metrics import laplacian_variance, tenengrad, brenner, fft_high_frequency
from hardware.ascomConnection import ascomConnection
from hardware.focuser import FocuserController
from hardware.camera import CameraController


# ---------- Main ----------
logger = setup_logger()
logger.info("=== Metric comparison test ===")

# Config
OUTPUT_DIR = r"D:\Measurements\Philipp\ACIS_test\metric_test"
FOCUS_START = 7000
FOCUS_END = 11000
FOCUS_STEP = 250
EXPOSURE_S = 0.1      # passend wählen damit kein Saturn-Saturation
N_FRAMES = 3
ROI_W, ROI_H = 2000, 2000

os.makedirs(OUTPUT_DIR, exist_ok=True)
ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
csv_path = os.path.join(OUTPUT_DIR, f'metrics_{ts}.csv')

# Connect
ascom = ascomConnection()
ascom.connectFocuser()
focuser = FocuserController(ascom.focuser)
logger.info(f"Focuser at: {focuser.position}")

camera = CameraController()
camera.connect()
camera.gain = 100

# ROI um Bildzentrum
center_x = (9576 - ROI_W) // 2
center_y = (6388 - ROI_H) // 2
camera.set_roi(center_x, center_y, ROI_W, ROI_H, binning=1)

# Sweep
positions = list(range(FOCUS_START, FOCUS_END + 1, FOCUS_STEP))
logger.info(f"Sweeping {len(positions)} positions: {positions}")

results = []

try:
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['position', 'frame', 'laplacian', 'tenengrad', 'brenner', 'fft_high_frequency'])

        for pos in positions:
            focuser.move_to(pos)
            logger.info(f"--- Position {pos} ---")
            
            for i in range(N_FRAMES):
                img = camera.capture(EXPOSURE_S)
                
                lap = laplacian_variance(img)
                ten = tenengrad(img)
                bre = brenner(img)
                fft = fft_high_frequency(img)
                logger.info(
                    f"  Frame {i+1}: lap={lap:.2e}, ten={ten:.2f}, bre={bre:.2e}, fft={fft:.2e}, "
                    f"max={img.max()}, mean={img.mean():.0f}"
                )
                
                # FITS speichern
                hdu = fits.PrimaryHDU(img)
                hdu.header['FOCUSPOS'] = (pos, 'Focuser position')
                hdu.header['FRAMENUM'] = (i, 'Frame number at this position')
                hdu.header['EXPTIME']  = (EXPOSURE_S, 'Exposure time in seconds')
                hdu.header['GAIN']     = (camera.gain, 'Camera gain')
                hdu.header['LAPLACE'] = (lap, 'Laplacian variance metric')
                hdu.header['TENENGRD'] = (ten, 'Tenengrad metric')
                hdu.header['BRENNER'] = (bre, 'Brenner gradient metric')
                hdu.header['FFT_HF'] = (fft, 'High-frequency content metric')
                fname = os.path.join(OUTPUT_DIR, f'pos{pos}_frame{i}_{ts}.fits')
                hdu.writeto(fname, overwrite=True)
                
                writer.writerow([pos, i, lap, ten, bre, fft])
                csvfile.flush()  # sofort schreiben falls Skript abbricht
                
                results.append({'pos': pos, 'frame': i, 'lap': lap, 'ten': ten, 'bre': bre, 'fft': fft})

    # Summary
    logger.info("=== Summary ===")
    logger.info(f"CSV saved to: {csv_path}")
    logger.info(f"FITS files saved to: {OUTPUT_DIR}")

    # Beste Position laut jeder Metrik
    positions_unique = sorted(set(r['pos'] for r in results))
    for metric in ['lap', 'ten', 'bre', 'fft']:
        avg_per_pos = {p: np.mean([r[metric] for r in results if r['pos'] == p]) for p in positions_unique}
        best_pos = max(avg_per_pos, key=avg_per_pos.get)
        logger.info(f"  {metric}: best position = {best_pos} (value = {avg_per_pos[best_pos]:.2e})")
    
except KeyboardInterrupt:
    logger.warning("Test interrupted by user. Saving results so far...")
    focuser.halt()
finally:
    logger.info("=== Test complete ===")

