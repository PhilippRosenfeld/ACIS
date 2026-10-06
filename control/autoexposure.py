from hardware.camera import CameraController
import numpy as np
import time
import logging
import cv2

logger = logging.getLogger('shared_logger')

class AutoExposure:
    """
    Automatically determines the optimal camera exposure time for planetary imaging.

    Uses a two-phase approach:
        1. Coarse search: exponentially increases exposure until the image is
           neither too dark nor saturated, establishing a rough starting point.
        2. Fine search: iteratively refines exposure using a proportional
           brightness controller until convergence.

    Brightness is estimated using a configurable percentile of the frame
    histogram, making the controller robust to dark sky backgrounds.
    """

    def __init__(
        self,
        camera: CameraController,
        exposure_min: float = None,
        exposure_max: float = None,
        initial_exposure: float = None,
        target_percentile: int = 90,
        target_fraction: float = 0.5,
        measurement_roi_fraction=0.3
    ):
        """
        Initialize the AutoExposure controller.

        Args:
            camera:             Connected CameraController instance.
            exposure_min:       Minimum allowed exposure time in seconds.
                                Defaults to the camera hardware limit.
            exposure_max:       Maximum allowed exposure time in seconds.
                                Defaults to the camera hardware limit.
            initial_exposure:   Starting exposure time in seconds for the
                                fine search. Defaults to exposure_min.
            target_percentile:  Percentile of the brightness histogram used
                                as the brightness estimate (default: 90).
            target_fraction:    Desired brightness as a fraction of max_adu
                                (default: 0.5, i.e. 50% of sensor maximum).
        """
        hw_min, hw_max = camera.exposure_limits
        self.camera = camera
        self.exposure_min = exposure_min or hw_min
        self.exposure_max = exposure_max or hw_max
        self.current_exposure = initial_exposure or self.exposure_min
        self.max_adu = camera.max_adu
        self.target_percentile = target_percentile
        self.target_fraction = target_fraction
        self.measurement_roi_fraction = measurement_roi_fraction
        self.last_brightness = 0.0,
        self.target_reached = False,

        
    def _find_measurement_roi(self, frame):
        """
        Locate a sub-region around the brightest (smoothed) area of the
        frame, sized relative to the frame dimensions. This keeps the
        AE brightness metric focused on the object rather than being
        diluted by background (small object) or dominated only by the
        saturated core (large object).
        """
        blurred = cv2.GaussianBlur(frame.astype(np.float32), (15, 15), 0)
        cy, cx = np.unravel_index(np.argmax(blurred), blurred.shape)

        h, w = frame.shape
        roi_size = int(min(h, w) * self.measurement_roi_fraction)
        half = roi_size // 2

        y0, y1 = max(0, cy - half), min(h, cy + half)
        x0, x1 = max(0, cx - half), min(w, cx + half)
        return frame[y0:y1, x0:x1]

    def estimate_brightness(self, frame: np.ndarray) -> float:
        """
        Measure brightness within the object-centered ROI rather than
        the full frame, so the metric is not diluted by background
        pixels or skewed by the object's absolute size in the frame.
        """
        roi = self._find_measurement_roi(frame)
        return np.percentile(roi, self.target_percentile)

    def saturated(self, frame, max_saturated_fraction=0.005):
        """
        Checks for saturation within the object-centered measurement ROI,
        consistent with estimate_brightness(). Saturation outside the ROI
        (e.g. a bright star elsewhere in frame) is intentionally ignored,
        since it does not affect exposure of the target object.
        """
        roi = self._find_measurement_roi(frame)
        brightness_at_target_pct = np.percentile(roi, self.target_percentile)
        return brightness_at_target_pct >= self.max_adu * 0.995

    def adjust_exposure(self, current_brightness: float) -> float:
        """
        Calculate a new exposure time using proportional brightness control.

        Exploits the linear relationship between exposure time and image
        brightness: new_exposure = current_exposure * (target / current).

        Args:
            current_brightness: Measured brightness of the current frame
                                in ADU, as returned by estimate_brightness.

        Returns:
            New exposure time in seconds, clamped to [exposure_min, exposure_max].
        """
        target = self.target_fraction * self.camera.max_adu
        if current_brightness == 0:
            return self.exposure_max
        new_exposure = self.current_exposure * (target / current_brightness)
        return max(self.exposure_min, min(new_exposure, self.exposure_max))

    def _update_target_reached(self, min_fraction: float = 0.5) -> bool:
        """
        True if the last measured brightness reached at least
        `min_fraction` of the target brightness. A controller pinned at
        exposure_max with a dark frame is NOT a successful convergence.
        """
        target = self.target_fraction * self.max_adu
        self.target_reached = self.last_brightness >= min_fraction * target
        return self.target_reached

    def fine_search(self, frame: np.ndarray) -> bool:
        """
        Perform one iteration of proportional exposure refinement.

        Returns True if iteration should stop: either the exposure has
        converged (relative change < 5 %), or the target brightness is
        unreachable because the frame is still too dark at exposure_max
        (check `target_reached` afterwards to distinguish the two).
        """
        current_brightness = self.estimate_brightness(frame)
        self.last_brightness = current_brightness

        if self.saturated(frame):
            old = self.current_exposure
            self.current_exposure = max(self.current_exposure * 0.5, self.exposure_min)
            logger.debug(f"SATURATED: brightness={current_brightness:.2f} ADU. "
                         f"Halving exposure from {old:.4f}s to {self.current_exposure:.4f}s.")
            return False

        target = self.target_fraction * self.max_adu
        if (current_brightness < 0.95 * target
                and self.current_exposure >= self.exposure_max * 0.999):
            logger.debug(f"Target unreachable: {current_brightness:.2f} ADU "
                         f"at exposure_max ({self.exposure_max:.4f}s), target {target:.0f} ADU.")
            return True

        new_exposure = self.adjust_exposure(current_brightness)
        converged = abs(new_exposure - self.current_exposure) / self.current_exposure < 0.05
        logger.debug(f"ADJUST: Brightness={current_brightness:.2f} ADU "
                     f"Adjusting exposure from {self.current_exposure:.4f}s to {new_exposure:.4f}s. "
                     f"converged={converged}")
        self.current_exposure = new_exposure
        return converged

    def _coarse_search(self) -> float:
        """
        Find a rough starting exposure via exponential search.

        Doubles the exposure time from exposure_min until the frame
        brightness falls within 10–90% of max_adu, indicating a
        usable (neither too dark nor saturated) image.

        Returns:
            Estimated coarse exposure time in seconds. Falls back to
            exposure_max if no suitable exposure is found.
        """
        test_exposure = self.exposure_min
        while test_exposure <= self.exposure_max:
            frame = self.camera.capture(test_exposure)
            brightness = self.estimate_brightness(frame)
            if self.max_adu * 0.1 < brightness < self.max_adu * 0.9:
                return test_exposure
            test_exposure *= 2
        return self.exposure_max
    
    def run(self, max_iterations: int = 10):
        """
        Run the full auto-exposure routine.

        First performs a coarse exponential search to find a suitable
        starting exposure, then iteratively refines it until convergence
        or max_iterations is reached.

        Args:
            max_iterations: Maximum number of fine-search iterations
                            after the coarse search (default: 10).
        """
        start = time.time()
        logger.info('Starting auto-exposure routine...')

        self.current_exposure = self._coarse_search()
        logger.debug(f'Coarse search done in {time.time() - start:.2f}s → found exposure: {self.current_exposure:.4f}s')

        for i in range(max_iterations):
            frame = self.camera.capture(self.current_exposure)
            if self.fine_search(frame):
                self._update_target_reached()
                if self.target_reached:
                    logger.debug(f'Converged after {i+1} iterations in {time.time() - start:.2f}s → found exposure: {self.current_exposure:.4f}s')
                else:
                    logger.warning(f'AE stopped at {self.current_exposure:.4f}s without reaching the target '
                                   f'({self.last_brightness:.0f} ADU) – target may be too dark or not in frame.')
                return self.current_exposure

        self._update_target_reached()
        logger.warning(f'Did not converge after {max_iterations} iterations in {time.time() - start:.2f}s → found exposure: {self.current_exposure:.4f}s')
        return self.current_exposure