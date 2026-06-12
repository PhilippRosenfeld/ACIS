from hardware.camera import CameraController
import numpy as np
import time
import logging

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

    def estimate_brightness(self, frame: np.ndarray) -> float:
        """
        Estimate the brightness of a frame using a histogram percentile.

        Using a high percentile (e.g. 90th) focuses on the bright regions
        of the image (the planet), ignoring the dark sky background.

        Args:
            frame:  Captured image as a 2D numpy array.

        Returns:
            The target_percentile-th percentile of pixel values.
        """
        return np.percentile(frame, self.target_percentile)

    def saturated(self, frame: np.ndarray, threshold: float = 0.95, max_saturated_fraction: float = 0.005) -> bool:
        """
        Check whether a certain fraction of pixels in the frame are (over)saturated.

        A pixel is considered saturated if its value exceeds the given
        fraction of the sensor's maximum ADU value. Saturated frames
        cannot be used for proportional brightness control because the
        true brightness is unknown.

        Args:
            frame:      Captured image as a 2D numpy array.
            threshold:  Fraction of max_adu above which a pixel is
                        considered saturated (default: 0.95).
            max_saturated_fraction: Maximum allowed fraction of saturated pixels (default: 0.005).

        Returns:
            True if the fraction of saturated pixels exceeds the maximum allowed fraction.
        """
        saturated_count = (frame >= (self.camera.max_adu * threshold)).sum()
        return saturated_count / frame.size > max_saturated_fraction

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


    def fine_search(self, frame: np.ndarray) -> bool:
        """
        Perform one iteration of proportional exposure refinement.

        If the frame is saturated, halves the exposure time. Otherwise,
        applies proportional control and checks for convergence.

        Convergence is declared when the relative change in exposure
        time drops below 5%.

        Args:
            frame:  Captured image as a 2D numpy array.

        Returns:
            True if the exposure has converged, False otherwise.
        """
        current_brightness = self.estimate_brightness(frame)
        if self.saturated(frame):
            old = self.current_exposure
            self.current_exposure = max(self.current_exposure * 0.5, self.exposure_min)
            logger.debug(f"SATURATED: brightness={current_brightness:.2f} ADU. "
                         f"Halving exposure from {old:.4f}s to {self.current_exposure:.4f}s.")
            return False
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
                logger.debug(f'Converged after {i+1} iterations in {time.time() - start:.2f}s → found exposure: {self.current_exposure:.4f}s')
                return self.current_exposure
            
        logger.warning(f'Did not converge after {max_iterations} iterations in {time.time() - start:.2f}s → found exposure: {self.current_exposure:.4f}s')
        return self.current_exposure