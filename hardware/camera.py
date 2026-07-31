import numpy as np
import logging
import time
import zwoasi as asi
import os
import cv2

logger = logging.getLogger('shared_logger')

class CameraController:
    """
    A wrapper around the ASCOM Camera interface to provide higher-level control methods.
    """

    def __init__(self):
        """
        Args:
            camera: Already connected alpyca Camera instance
                    from ascomConnection.camera
        """
        self._cam = None
        self.max_adu = None
        self.exposure_limits = None
        self.name = None
        self._roi_w = None
        self._roi_h = None   
        self._max_w = None    
        self._max_h = None
        
    def connect(self, camera_name: str = None):
        """
        Connect to a ZWO camera. If camera_name is given, selects the camera
        whose name contains the string (e.g. '385' or '6200'), otherwise
        connects to the first camera found.
        Args:
        camera_name: Substring to match against detected camera names
                     (default: None = first camera).

        Raises:
        RuntimeError: If no cameras are detected or no camera matches
                      camera_name.
        """

        libraryFilePath = os.getenv('ZWO_ASI_LIB')
        if not libraryFilePath:
            libraryFilePath = r"C:\Program Files\ASIStudio\ASICamera2.dll"

        asi.init(libraryFilePath)
        
        num_cameras = asi.get_num_cameras()
        if num_cameras == 0:
            raise RuntimeError("No ZWO cameras detected")
        
        cameras = asi.list_cameras()
        
        if camera_name is not None:
            matches = [i for i, name in enumerate(cameras) if camera_name in name]
            if not matches:
                raise RuntimeError(f"No camera matching '{camera_name}' found. Detected: {cameras}")
            camera_id = matches[0]
        else:
            camera_id = 0
        
        self._cam = asi.Camera(camera_id)
        self._cam.default_timeout = 10000
        
        props = self._cam.get_camera_property()
        self._max_w = props['MaxWidth']
        self._max_h = props['MaxHeight']
        self._cam.set_roi(0, 0, self._max_w, self._max_h, 1, asi.ASI_IMG_RAW16)
        self._roi_w = self._max_w 
        self._roi_h = self._max_h

        self.max_adu = 2 ** props['BitDepth'] - 1
        if props['BitDepth'] < 16:
            # RAW16 mode: Werte sind auf 16-bit hochskaliert
            self.max_adu = 65535
            logger.info(f"BitDepth={props['BitDepth']}, RAW16 mode: using max_adu=65535")
        self.name = props['Name']
        
        # Color properties for OSC cameras (e.g. ASI385MC)
        self.is_color = bool(props['IsColorCam'])
        self.bayer_pattern = props['BayerPattern'] if self.is_color else None
        
        controls = self._cam.get_controls()
        exp_min_us = controls['Exposure']['MinValue']
        exp_max_us = controls['Exposure']['MaxValue']
        self.exposure_limits = (exp_min_us / 1_000_000, exp_max_us / 1_000_000)  # µs → s


        logger.info(f'Connected to camera: {self.name} '
                        f'({"color, Bayer pattern " + str(self.bayer_pattern) if self.is_color else "mono"})')
        logger.debug(f'Exposure limits: {self.exposure_limits[0]*1000:.3f}ms to {self.exposure_limits[1]:.1f}s')

        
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

        return np.frombuffer(buf, dtype=np.uint16).reshape((self._roi_h, self._roi_w))

    def capture_sequence(self, exposure_s: float, n_frames: int = 1) -> np.ndarray:
        logger.debug(f'Starting capture sequence: {n_frames} frames at {exposure_s:.4f}s exposure, gain {self.gain}')
        frames = []
        for i in range(n_frames):
            frames.append(self.capture(exposure_s))
            logger.debug(f'Captured frame {i+1}/{n_frames}')
        logger.info(f'Capture sequence complete: {n_frames} frames at {exposure_s:.4f}s')
        return np.array(frames, dtype=np.uint16)
    
    def set_roi(self, x, y, width, height, binning, image_type=asi.ASI_IMG_RAW16):
        if width <= 0 or height <= 0 or width > self._max_w or height > self._max_h:
            raise ValueError(f"Width and height must be positive integers and within the camera's sensor dimensions. Width of ROI: {width}, Height of ROI: {height}, Sensor dimensions: {self._max_w}x{self._max_h}).")
        
        self._cam.set_roi(x, y, width, height, binning, image_type)
        self._roi_w = width
        self._roi_h = height
        logger.debug(f'ROI set to x:{x}, y:{y}, width:{width}, height:{height}')
        
    def auto_roi(self, roi_w, roi_h, binning=1, image_type=asi.ASI_IMG_RAW16, exposure_s: float = 0.1) -> tuple:
        """
        Take a full-frame image, find brightest target, and set ROI around it.

        Returns:
            (x, y) — center coordinates of the detected target.
        """
        self.set_roi(0, 0, self._max_w, self._max_h, binning, image_type)
        frame = self.capture(exposure_s)
        
        # smoothing to eliminate hot pixels
        smoothed = cv2.GaussianBlur(frame, (21, 21), 0)
        
        margin_x = self._max_w // 10
        margin_y = self._max_h // 10
        inner = smoothed.copy()
        inner[:margin_y, :] = 0
        inner[-margin_y:, :] = 0
        inner[:, :margin_x] = 0
        inner[:, -margin_x:] = 0
        
        y, x = np.unravel_index(inner.argmax(), inner.shape)
        
        roi_x = max(0, min(x - roi_w // 2, self._max_w - roi_w))
        roi_y = max(0, min(y - roi_h // 2, self._max_h - roi_h))
        self.set_roi(roi_x, roi_y, roi_w, roi_h, binning=1, image_type=image_type)
        
        logger.info(f"Object found at ({x},{y}), ROI set to ({roi_x},{roi_y})")
        return x, y
    
    @property
    def gain(self) -> int:
        return self._cam.get_control_value(asi.ASI_GAIN)[0]

    @gain.setter
    def gain(self, value: int):
        self._cam.set_control_value(asi.ASI_GAIN, int(value))

