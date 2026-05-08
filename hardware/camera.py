from alpaca.camera import Camera
import numpy as np
import logging
import time

logger = logging.getLogger('shared_logger')

class CameraController:

    def __init__(self):
        self.camera = None

    def connect(self, address: str = 'localhost:11111', device_number: int = 0):
        try:
            self.camera = Camera(address, device_number)
            self.camera.Connected = True
            logger.info(f'Connected to camera: {self.camera.Name}')
        except Exception as e:
            logger.error(f'Camera connect failed: {str(e)}')
            raise

    def disconnect(self):
        self.camera.Connected = False
        logger.info('Disconnected from camera')

    def capture(self, exposure_s: float) -> np.ndarray:
        logger.debug(f'Starting exposure: {exposure_s:.4f}s')
        self.camera.StartExposure(exposure_s, True)
        while not self.camera.ImageReady:
            time.sleep(0.05)
        frame = np.array(self.camera.ImageArray, dtype=np.uint16)
        logger.debug(f'Frame captured: {frame.shape}')
        return frame

    @property
    def gain(self) -> int:
        return self.camera.Gain

    @gain.setter
    def gain(self, value: int):
        self.camera.Gain = value

    @property
    def exposure_limits(self) -> tuple[float, float]:
        return self.camera.ExposureMin, self.camera.ExposureMax
    
    @property
    def max_adu(self) -> int:
        return self.camera.MaxADU
