"""
test_af_combined.py — Live comparison of AutoFocus metric strategies
(Brenner only, FFT only, combined FFT+Brenner) at a fixed starting
position, to validate the offline simulation results from
simulate_direction_test.py against real telescope conditions.

Run this manually at the OGS, pointed at any suitable target (Saturn
or a bright star), with the focuser deliberately offset from the
known optimum beforehand.
"""

import time
from datetime import datetime, timezone

from control.autoexposure import AutoExposure
from control.autofocus_combined import AutoFocusCombined
from hardware.camera import CameraController
from hardware.focuser import FocuserController
from hardware.ascomConnection import ascomConnection
from utils.logger import setup_logger
from utils.configManager import load_config

logger = setup_logger(debug=True, log_dir=r'D:\Measurements\Philipp\ACIS_test',
                      tag='af_combined_test')

cfg = load_config()

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
START_POS = 10000          # deliberately far from the known optimum
N_FRAMES = 3
MIN_STEP_SIZE = 20
INITIAL_STEP_SIZE = 1000

CONFIGS = [
    ('brenner_only', 'brenner', 'brenner'),
    ('fft_only',      'fft',     'fft'),
    ('combined',      'fft',     'brenner'),
]

# ---------------------------------------------------------------
# Hardware setup
# ---------------------------------------------------------------
ascom = ascomConnection()
ascom.connectTelescope()
ascom.connectFocuser()

camera = CameraController()
camera.connect(camera_name=cfg['hardware']['camera'].get('camera_name'))
camera.gain = cfg['autoexposure']['search_gain']

focuser = FocuserController(ascom.focuser)

# ---------------------------------------------------------------
# Determine exposure once, reused for all three AF runs
# ---------------------------------------------------------------
ae = AutoExposure(camera=camera,
                  exposure_min=cfg['autoexposure']['exposure_min'],
                  exposure_max=cfg['autoexposure']['exposure_max'],
                  target_percentile=cfg['autoexposure']['target_percentile'],
                  target_fraction=cfg['autoexposure']['target_fraction'])
optimal_exposure = ae.run(max_iterations=cfg['autoexposure']['max_iterations'])
logger.info(f"Using exposure: {optimal_exposure:.4f}s for all AF runs")

# ---------------------------------------------------------------
# Run all three strategies from the same starting position
# ---------------------------------------------------------------
results = []

try:
    for name, dir_metric, climb_metric in CONFIGS:
        focuser.move_to(START_POS)
        logger.info(f"\n=== Strategy: {name} (direction={dir_metric}, "
                   f"hillclimb={climb_metric}) ===")

        af = AutoFocusCombined(camera=camera, focuser=focuser,
                               exposure=optimal_exposure,
                               n_frames=N_FRAMES,
                               min_step_size=MIN_STEP_SIZE,
                               start_pos=START_POS,
                               initial_step_size=INITIAL_STEP_SIZE,
                               direction_metric=dir_metric,
                               hillclimb_metric=climb_metric,
                               debug_save=False)

        t0 = time.time()
        final_pos = af.run()
        elapsed = time.time() - t0

        logger.info(f"[{name}] converged to {final_pos} in {elapsed:.1f}s")
        results.append({'strategy': name, 'final_position': final_pos, 'time_s': elapsed})

finally:
    ascom.disconnectAll()

# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
logger.info("\n=== Summary ===")
for r in results:
    logger.info(f"  {r['strategy']:<15} pos={r['final_position']:<8} time={r['time_s']:.1f}s")