import logging
from hardware.camera import CameraController
from hardware.focuser import FocuserController
from control.autoexposure import AutoExposure
from utils.configManager import load_config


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

if __name__ == '__main__':
    logger = setup_logger()
    logger.info("Application started")
    
    cfg = load_config()
    
    camera = CameraController()
    camera.connect(address=cfg['hardware']['camera']['address'])

    focuser = FocuserController()
    focuser.connect(address=cfg['hardware']['focuser']['address'])

    logger.info(f"Focuser position: {focuser.position}")

    ae = AutoExposure(
        camera,
        exposure_min=cfg['autoexposure']['exposure_min'],
        exposure_max=cfg['autoexposure']['exposure_max'],
    )
    ae.run()
    logger.info(f"Exposure set to: {ae.current_exposure:.4f}s")