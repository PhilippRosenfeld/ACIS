import sys
sys.path.insert(0, '.')

import logging
from hardware.ascomConnection import ascomConnection
from hardware.focuser import FocuserController
from hardware.camera import CameraController
from processing.imageStacking import ImageStacking


def setup_logger():
    logger = logging.getLogger('shared_logger')
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        file_handler = logging.FileHandler('shared_log_file.log')
        file_handler.setLevel(logging.DEBUG)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(filename)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    return logger

logger = setup_logger()
logger.info("=== Pipeline Test ===")

logger.info("Step 1: Connect focuser")
ascom = ascomConnection()
ascom.connectFocuser()
focuser = FocuserController(ascom.focuser)
logger.info(f"Focuser position: {focuser.position}")
logger.info(f"Focuser max step: {focuser.max_step}")

logger.info("Step 2: Connect camera")
camera = CameraController()
camera.connect()

logger.info("Step 3: Capture single frame")
img = camera.capture(0.01) 
logger.info(f"Image shape: {img.shape}")
logger.info(f"Min: {img.min()}, Max: {img.max()}, Mean: {img.mean():.1f}")

logger.info("Step 4: Capture sequence of 5 frames")
frames = camera.capture_sequence(exposure_s=0.01, n_frames=5)
logger.info(f"Sequence shape: {frames.shape}")

logger.info("Step 5: Run ImageStacking pipeline")
stacker = ImageStacking(images=frames, region_size=256, avg_frames=2, feathering=0.5)
result = stacker.process()
logger.info(f"Stacked image shape: {result.shape}")
logger.info(f"Stacked Min: {result.min()}, Max: {result.max()}, Mean: {result.mean():.1f}")

logger.info("=== Test complete ===")