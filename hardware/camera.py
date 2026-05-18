import numpy as np
import logging
import time

logger = logging.getLogger('shared_logger')

class CameraController:

    def __init__(self, camera):
        """
        Args:
            camera: Already connected alpyca Camera instance
                    from ascomConnection.camera
        """
        self._cam = camera
        self.max_adu = camera.MaxADU
        self.exposure_limits = (camera.ExposureMin, camera.ExposureMax)
        self.name = camera.Name

    def capture(self, exposure_s: float) -> np.ndarray:
        self._cam.StartExposure(exposure_s, True)
        while not self._cam.ImageReady:
            time.sleep(0.05)
        return np.array(self._cam.ImageArray, dtype=np.uint16)
    
    def capture_sequence(self, exposure_s: float, n_frames: int = 1) -> np.ndarray:
        logger.debug(f'Starting capture sequence: {n_frames} frames at {exposure_s:.4f}s exposure, gain {self.gain}')
        frames = []
        for i in range(n_frames):
            frames.append(self.capture(exposure_s))
            logger.debug(f'Captured frame {i+1}/{n_frames}')
        logger.info(f'Capture sequence complete: {n_frames} frames at {exposure_s:.4f}s')
        return np.array(frames, dtype=np.uint16)
    
    @property
    def gain(self) -> int:
        return self._cam.Gain

    @gain.setter
    def gain(self, value: int):
        self._cam.Gain = int(value)
        logger.debug(f'Gain set: {value}')

