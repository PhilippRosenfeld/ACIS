import logging
import time
import numpy as np
from hardware.telescope import TelescopeController
from hardware.camera import CameraController

logger = logging.getLogger('shared_logger')

class ObjectSearch:
    """
    Implements a spiral search algorithm to find an object in the telescope's field of view (FoV).
    The search starts at the current pointing and spirals outward until the object is detected in the camera image.
    """

    def __init__(self, 
                 telescope: TelescopeController, 
                 camera: CameraController, 
                 step_size_arcsec: float = 140.0,
                 max_steps: int = 100,
                 exposure_s: float = 0.5,
                 detection_threshold: int = 30000):
        """
        Initialize the spiral search.

        Args:
            camera:              Connected CameraController instance.
            telescope:           Connected TelescopeController instance.
            step_size_arcsec:    Step length per spiral move in arcseconds.
                                 Should be ≤ half the FoV to avoid gaps.
            max_steps:           Safety limit for the number of search steps.
            exposure_s:          Exposure time for each search frame.
            detection_threshold: Minimum pixel value to consider an object
                                 detected (in ADU, default 30000 = ~half
                                 saturated for 16-bit).
        """
        
        self.telescope = telescope
        self.camera = camera
        self.step_size_arcsec = step_size_arcsec
        self.exposure_s = exposure_s
        self.detection_threshold = detection_threshold
        self.max_steps = max_steps
        
    def object_detected(self, frame: np.ndarray) -> bool:
        """
        Check if the object is in the image using a sigma-based or absolute threshold.

        The brightest pixel must exceed both 5σ above the mean (adapts to
        background noise) and the absolute detection_threshold (filters noise
        spikes at low exposure).

        Args:
            frame: 2D numpy array representing the camera image.

        Returns:
            True if the object is detected, False otherwise.
        """
        sigma_threshold = frame.mean() + 5 * frame.std()
        return frame.max() >= max(sigma_threshold, self.detection_threshold)
    
    def _spiral_directions(self):
        """
        Generator yielding (dx, dy) offsets in arcseconds for a spiral.

        Pattern: 1 right, 1 up, 2 left, 2 down, 3 right, 3 up, ...
        Each leg is repeated twice before the leg length increases.
        """
        
        directions = [(1,0), (0,1), (-1,0), (0,-1)]
        leg_length = 1
        dir_idx = 0
        
        while True:
            for _ in range(2):  # Two legs per length (right, down, left, up)
                dx, dy = directions[dir_idx % 4]
                for _ in range(leg_length):
                    yield dx * self.step_size_arcsec, dy * self.step_size_arcsec
                dir_idx += 1
            leg_length += 1
            
    def run(self) -> bool:
        """
        Perform the spiral search until the object is found or
        max_steps is reached.

        Returns:
            True if an object was found, False otherwise.
        """
        logger.info(f'Starting spiral search...')

        # Check the current position first
        frame = self.camera.capture(self.exposure_s)
        if self.object_detected(frame):
            logger.info('Object already in field of view')
            return True

        directions = self._spiral_directions()
        for step in range(self.max_steps):
            d_ra, d_dec = next(directions)
            self.telescope.offset_arcsec(d_ra, d_dec)
            frame = self.camera.capture(self.exposure_s)

            if self.object_detected(frame):
                logger.info(f'Object found after {step+1} spiral steps')
                return True
            logger.debug(f'Step {step+1}/{self.max_steps}: max={frame.max()}')

        logger.warning(f'Object not found after {self.max_steps} spiral steps')
        return False