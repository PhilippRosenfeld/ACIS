import logging
import sys
from datetime import datetime, timezone
from astropy.io import fits
from utils.logger import setup_logger

from hardware.ascomConnection import ascomConnection
from hardware.focuser import FocuserController
from hardware.camera import CameraController
from control.autoexposure import AutoExposure
from control.autofocus import AutoFocus
import os

logger = setup_logger()
logger.info("=== Star test ===")

OUTPUT_DIR = r"D:\Measurements\Philipp\ACIS_test"

# ---------- Connect ----------
ascom = ascomConnection()
ascom.connectFocuser()
focuser = FocuserController(ascom.focuser)
logger.info(f"Focuser at: {focuser.position}")

camera = CameraController()
camera.connect()

# ---------- Set ROI ----------
# ASI6200 is 9576x6388, center the ROI
ROI_W, ROI_H = 2000, 2000
center_x = (9576 - ROI_W) // 2
center_y = (6388 - ROI_H) // 2
camera.set_roi(center_x, center_y, ROI_W, ROI_H, binning=1)
camera.gain = 100
print(camera.gain)
logger.info(f"ROI set to {ROI_W}x{ROI_H} at ({center_x},{center_y})")

# ---------- AutoExposure ----------
logger.info("--- AutoExposure ---")
ae = AutoExposure(
    camera=camera,
    exposure_min=0.01,
    exposure_max=1.0,
    target_percentile=99.99,    # high percentile = follow the bright star
    target_fraction=0.3
)
optimal_exposure = ae.run()
logger.info(f"Optimal exposure: {optimal_exposure*1000:.2f} ms")

# ---------- Capture before-focus image ----------
before_img = camera.capture(optimal_exposure)
logger.info(f"Before AF: min={before_img.min()}, max={before_img.max()}, mean={before_img.mean():.0f}")

# ---------- AutoFocus ----------
logger.info("--- AutoFocus ---")
af = AutoFocus(
    camera=camera,
    focuser=focuser,
    exposure=optimal_exposure,
    n_frames=3,
    min_step_size=10,
    start_pos=focuser.position,   # start from current position
    initial_step_size=500         # small search range — safe for first test
)
optimal_pos = af.run()
logger.info(f"Optimal focuser position: {optimal_pos}")
logger.info(f"Focuser still at: {focuser.position}")

# ---------- Move focuser to optimal position ----------
focuser.move_to(optimal_pos)
logger.info(f"Focuser moved to: {focuser.position}")

# ---------- Capture after-focus image ----------
exposure_before = optimal_exposure
after_img = camera.capture(optimal_exposure)
logger.info(f"After AF: min={after_img.min()}, max={after_img.max()}, mean={after_img.mean():.0f}")

# ---------- another ae run ----------
optimal_exposure = ae.run()
logger.info(f"Optimal exposure after af: {optimal_exposure*1000:.2f} ms")
after_af_img = camera.capture(optimal_exposure)

# ---------- Save both images ----------
ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
for name, img, exp in [('before', before_img, exposure_before), ('after', after_img, exposure_before), ('after_af_img', after_af_img, optimal_exposure)]:
    hdu = fits.PrimaryHDU(img)
    hdu.header['EXPTIME']  = exp
    hdu.header['GAIN']     = camera.gain
    hdu.header['DATE-OBS'] = datetime.now(timezone.utc).isoformat()
    hdu.header['FOCUSPOS'] = focuser.position if name == 'after' else 8899
    fname = os.path.join(OUTPUT_DIR, f'star_test_{name}_{ts}.fits')
    hdu.writeto(fname, overwrite=True)
    logger.info(f"Saved: {fname}")

logger.info("=== Test complete ===")