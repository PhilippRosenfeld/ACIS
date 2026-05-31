import numpy as np
import logging
import time
import zwoasi as asi
import os

logger = logging.getLogger('shared_logger')

class CameraController:

    def __init__(self):
        """
        Args:
            camera: Already connected alpyca Camera instance
                    from ascomConnection.camera
        """
        self._cam = None
        self.max_adu = 65535
        self.exposure_limits = (0.000032, 2000.0)
        
    def connect(self):
        libraryFilePath = os.getenv('ZWO_ASI_LIB')
        if not libraryFilePath:
            libraryFilePath = r"C:\Program Files\ASIStudio\ASICamera2.dll"

        asi.init(libraryFilePath)
        self._cam = asi.Camera(0)
        self._cam.default_timeout = 10000
        
        props = self._cam.get_camera_property()
        self._height = props['MaxHeight']
        self._width = props['MaxWidth']

        self._cam.set_roi(0, 0, self._width, self._height, 1, asi.ASI_IMG_RAW16)

        logger.info(f'Connected to camera: {asi.list_cameras()[0]}')
        
    def disconnectCamera(self):
        try:
            self._cam.set_control_value(asi.ASI_COOLER_ON, False)
            self._cam.set_control_value(asi.ASI_FAN_ON, False)
            self._cam.close()
            print('Disconnected from Camera')
        except Exception as e:
            print(f'Camera disconnect failed: {str(e)}')
            raise

    def connectionStatusCamera(self):
        if self._cam is not None:
            return True
        else:
            return False
        
    def capture(self, exposure_s: float) -> np.ndarray:
        try:
            self._cam.stop_exposure()
        except:
            pass
        
        exposure_ms = exposure_s * 1000
        self._cam.set_control_value(asi.ASI_EXPOSURE, int(exposure_ms * 1000))  # µs
        self._cam.start_exposure()
        while self._cam.get_exposure_status() == asi.ASI_EXP_WORKING:
            time.sleep(0.01)
        buf = self._cam.get_data_after_exposure()

        return np.frombuffer(buf, dtype=np.uint16).reshape((self._height, self._width))

    
    def capture_sequence(self, exposure_s: float, n_frames: int = 1) -> np.ndarray:
        logger.debug(f'Starting capture sequence: {n_frames} frames at {exposure_s:.4f}s exposure, gain {self.gain}')
        frames = []
        for i in range(n_frames):
            frames.append(self.capture(exposure_s))
            logger.debug(f'Captured frame {i+1}/{n_frames}')
        logger.info(f'Capture sequence complete: {n_frames} frames at {exposure_s:.4f}s')
        return np.array(frames, dtype=np.uint16)
    
    def set_roi(self, x, y, width, height, binning, image_type=asi.ASI_IMG_RAW16):
        self._cam.set_roi(x, y, width, height, binning, image_type)
        self._width = width
        self._height = height
        logger.debug(f'ROI set to x:{x}, y:{y}, width:{width}, height:{height}')
    
    @property
    def gain(self) -> int:
        return self._cam.get_control_value(asi.ASI_GAIN)[0]

    @gain.setter
    def gain(self, value: int):
        self._cam.set_control_value(asi.ASI_GAIN, int(value))

