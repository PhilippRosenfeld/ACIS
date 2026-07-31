from datetime import datetime
import os
from astropy.io import fits
from hardware.camera import CameraController
from hardware.focuser import FocuserController 
import numpy as np
import time
import logging
from utils.metrics import laplacian_variance, tenengrad, brenner, fft_high_frequency


logger = logging.getLogger('shared_logger')

class AutoFocus:
    """
    Automatically determines the optimal focuser position for planetary imaging.

    Uses a two-phase approach:
        1. Direction test: measures sharpness at the starting position and in
           both directions to determine which way to move. If neither direction
           improves sharpness, the step size is halved and the test repeated.
        2. Hill climbing: moves in the determined direction until sharpness
           decreases, then reverses and halves the step size. Repeats until
           the step size falls below min_step_size.

    Sharpness is estimated using one of the following metrics: 'laplacian', 'tenengrad', 'brenner', or 'fft'.
    """
    
    def __init__(self, 
                 camera: CameraController, 
                 focuser: FocuserController, 
                 exposure: float = 0.5, 
                 n_frames: int = 3, 
                 min_step_size: int = 1, 
                 start_pos: int = None, 
                 initial_step_size: int = None,
                 metric = 'laplacian',
                 debug_save: bool = False):
        """
        Initialize the AutoFocus controller.

        Args:
            camera:             Connected CameraController instance.
            focuser:            Connected FocuserController instance.
            exposure:           Exposure time in seconds used for each
                                captured frame (default: 0.5).
            n_frames:           Number of frames averaged per sharpness
                                measurement to reduce noise
                                (default: 3).
            min_step_size:      Convergence threshold in focuser steps.
                                Hill climbing stops when step size drops
                                below this value (default: 1).
            start_pos:          Initial focuser position in steps. Defaults
                                to the midpoint of the focuser range.
            initial_step_size:  Starting step size for direction test and
                                hill climbing. Defaults to 25% of the
                                focuser's maximum step range.
            metric:             Sharpness metric to use ('laplacian',
                                'tenengrad', 'brenner', 'fft').
                                Defaults to 'laplacian'.
        """
        self.camera = camera
        self.focuser = focuser
        self.exposure = exposure
        self.n_frames = n_frames
        self.min_step_size = min_step_size
        self.initial_step_size = initial_step_size or focuser.max_step // 4
        self.start_pos = start_pos or self.focuser.max_step // 2
        self.metric = metric
        self.debug_save = debug_save
        
    def measure_sharpness(self, position: int, n_frames: int = None) -> float:
        """
        Move the focuser to a position and measure image sharpness.

        Captures n_frames frames and returns the mean sharpness to reduce
        the effect of atmospheric seeing and sensor noise.

        Args:
            position:   Target focuser position in steps.
            n_frames:   Number of frames to average for the measurement.

        Returns:
            Mean sharpness metric across n_frames frames.
        """
        n_frames = n_frames or self.n_frames
        self.focuser.move_to(position)
        
        sharpnesses = []
        for i in range (n_frames):
            img = self.camera.capture(self.exposure)
            sharpnesses.append(self._sharpness_metric(img))
        
            if self.debug_save:
                ts = datetime.now().strftime('%H%M%S_%f')[:-3]
                hdu = fits.PrimaryHDU(img)
                hdu.header['FOCUSPOS'] = (position, 'Focuser position during AF')
                hdu.header['FRAMENUM'] = (i, 'Frame number at this position')
                hdu.header['EXPTIME']  = (self.exposure, 'Exposure time in seconds')
                hdu.writeto(
                    f'af_debug/frame_pos{position}_frame{i}_{ts}.fits',
                    overwrite=True)
                
        return np.mean(sharpnesses)
    
    def _sharpness_metric(self, frame: np.ndarray) -> float:
        """
        Compute the sharpness of a single frame using the specified metric.

        Args:
            frame:  Captured image as a 2D numpy array.

        Returns:
            Sharpness metric value. Higher is sharper.
        """
        
        if self.metric == 'laplacian':
            return laplacian_variance(frame)
        elif self.metric == 'tenengrad':
            return tenengrad(frame)
        elif self.metric == 'brenner':
            return brenner(frame)
        elif self.metric == 'fft':
            return fft_high_frequency(frame)
        else:
            raise ValueError(f"Unsupported sharpness metric: {self.metric}")

    def _direction_test(self, position: int, step_size: int = None, sharpness_center: float = None) -> int:
        """
        Determine the direction of improving sharpness from a given position.

        Measures sharpness at position-step_size, position, and
        position+step_size. If neither neighbour is sharper, halves the
        step size and retests recursively until convergence.

        Args:
            position:           Current focuser position.
            step_size:          Step size for the test. Defaults to
                                initial_step_size.
            sharpness_center:   Pre-computed sharpness at position, to
                                avoid redundant measurements across
                                recursive calls.

        Returns:
            +1 if sharpness improves in the positive direction,
            -1 if it improves in the negative direction,
             0 if step_size < min_step_size (converged).
        """
        plateau_threshold = 0.05  # If both neighbors are within 5% of center, consider it a plateau
        
        step_size = step_size or self.initial_step_size
        logger.debug(f"Direction test start at position: {position} with starting step size: {step_size}")
        if step_size < self.min_step_size:
            logger.debug(f"Direction test converged at position: {position} with current step size: {step_size}")
            return 0, step_size  # Converged
        
        if sharpness_center is None:
            sharpness_center = self.measure_sharpness(position)
        sharpness_up = self.measure_sharpness(position + step_size)
        sharpness_down = self.measure_sharpness(position - step_size)

        if sharpness_up > sharpness_center and sharpness_up > sharpness_down:
            return 1, step_size  # Move up
        elif sharpness_down > sharpness_center and sharpness_down > sharpness_up:
            return -1, step_size  # Move down
        else:
            rel_up = abs(sharpness_up - sharpness_center) / sharpness_center
            rel_down = abs(sharpness_down - sharpness_center) / sharpness_center
            
            if rel_up < plateau_threshold and rel_down < plateau_threshold:
                logger.debug(f"Plateau detected at {position}: rel_up={rel_up:.3f}, rel_down={rel_down:.3f}, terminating")
                return 0, step_size  # Converged
            
            return self._direction_test(position, step_size // 2, sharpness_center)  # Reduce step size and test again
        
    def hill_climb(self, 
                   start_pos: int, 
                   step_size: int = None, 
                   improvement_threshold: float = 0.02, 
                   plateau_threshold: float = 0.05) -> tuple:
        """
        Find the sharpest focuser position via adaptive hill climbing.

            Uses a three-way comparison at each step:
        - relative improvement above `improvement_threshold`: continue
          in the same direction, keep step size
        - relative decrease below `-plateau_threshold`: reverse
          direction and halve step size
        - otherwise (within noise floor): halve step size without
          reversing direction, avoiding unnecessary direction changes
          from noisy measurements near the optimum
        
        Frame averaging adapts to step size: as steps get smaller and
        sharpness differences between positions decrease, more frames are
        averaged to maintain a reliable signal-to-noise ratio. The number
        of frames scales as initial_step_size / step_size * n_frames, 
        capped at 3 * n_frames.

        Args:
            start_pos:  Starting focuser position in steps.
            step_size:  Initial step size. Defaults to initial_step_size.
            improvement_threshold: Relative sharpness increase required to
                accept a step as improvement (default: 0.02).
            plateau_threshold: Relative sharpness decrease below which a step
                is considered a clear worsening rather than noise-level
                variation (default: 0.05).

        Returns:
            Tuple of (optimal_position, sharpness) where optimal_position
            is the focuser position in steps and sharpness is the
            corresponding sharpness metric value.
        """
        step_size = step_size or self.initial_step_size
        best_sharpness = self.measure_sharpness(start_pos)
        best_pos = start_pos
        direction, step_size = self._direction_test(start_pos, step_size, best_sharpness)
        
        while step_size >= self.min_step_size:
            adaptive_frames = max(self.n_frames, int(self.initial_step_size / max(step_size, 1)) * self.n_frames)
            adaptive_frames = min(adaptive_frames, self.n_frames * 3)
            
            new_pos = int(np.clip(best_pos + direction * step_size, 0, self.focuser.max_step))
            new_sharpness = self.measure_sharpness(new_pos, adaptive_frames)
            rel_change = (new_sharpness - best_sharpness) / best_sharpness
            if rel_change > improvement_threshold:
                logger.debug(f"Improved: {best_sharpness:.2f} -> {new_sharpness:.2f} "
                            f"at {new_pos}, step={step_size}, frames={adaptive_frames}")
                best_pos, best_sharpness = new_pos, new_sharpness
            elif rel_change < -plateau_threshold:
                logger.debug(f"Worse: {best_sharpness:.2f} -> {new_sharpness:.2f} "
                            f"at {new_pos}. Reversing direction, halving step.")
                direction *= -1
                step_size //= 2
            else:
                logger.debug(f"Plateau at {new_pos} (rel_change={rel_change:.3f}). "
                            f"Halving step without reversing.")
                step_size //= 2
        return best_pos, best_sharpness
            
        
    def run(self):
        """
        Run the full auto-focus routine.

        Moves the focuser to start_pos, performs a direction test, then
        runs hill climbing until convergence. Logs total duration and
        the resulting position and sharpness metric.

        Returns:
            Optimal focuser position.
        """
        start = time.time()
        logger.info('Starting auto-focus routine...')
        
        if self.debug_save:
            logger.debug('Debug mode: saving frames during auto-focus for analysis.')
            os.makedirs('af_debug', exist_ok=True)

        
        optimal_position, optimal_sharpness = self.hill_climb(self.start_pos, self.initial_step_size)
        logger.info(f'Auto-focus done in {time.time() - start:.2f}s → optimal position: {optimal_position}, sharpness: {optimal_sharpness:.2f}')
        
        return optimal_position
        