"""
autofocus_combined.py — AutoFocus variant supporting a metric switch
between direction test and hill climbing (combined FFT/Brenner strategy,
suggested by the offline simulation simulate_direction.py).

Selectable in config/config.yaml via ``meta.metric: 'combined'``
(FFT direction test + Brenner hill climbing).

Usage: instantiate exactly like AutoFocus, but pass which metric to
use for the direction test vs. hill-climbing phase separately.
"""

import numpy as np
import logging
from control.autofocus import AutoFocus

logger = logging.getLogger('shared_logger')


class AutoFocusCombined(AutoFocus):
    """
    Extends AutoFocus to allow different sharpness metrics for the
    direction test (coarse, benefits from FFT's better per-frame
    stability at large distances) and hill climbing (fine, where
    Brenner's sharper peak may help once close to the optimum).

    Set direction_metric / hillclimb_metric to 'brenner', 'fft', or
    None (None = use self.metric, i.e. behave like the baseline).
    """

    def __init__(self, *args, direction_metric=None, hillclimb_metric=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.direction_metric = direction_metric or self.metric
        self.hillclimb_metric = hillclimb_metric or self.metric

    def _sharpness_metric_for(self, frame, metric_name):
        original = self.metric
        self.metric = metric_name
        try:
            value = self._sharpness_metric(frame)
            if metric_name == 'fft':
                value = 1.0 - value  # invert: raw FFT metric has minimum at focus
            return value
        finally:
            self.metric = original

    def measure_sharpness_with_metric(self, position, metric_name, n_frames=None):
        """Same as measure_sharpness but using a specific metric,
        without permanently changing self.metric."""
        n_frames = n_frames or self.n_frames
        self.focuser.move_to(position)

        sharpnesses = []
        for _ in range(n_frames):
            img = self.camera.capture(self.exposure)
            sharpnesses.append(self._sharpness_metric_for(img, metric_name))
        return np.mean(sharpnesses)

    def _direction_test_combined(self, position, step_size=None, sharpness_center=None):
        plateau_threshold = 0.05
        step_size = step_size or self.initial_step_size
        logger.debug(f"[combined] Direction test at {position}, step={step_size}, "
                    f"metric={self.direction_metric}")

        if step_size < self.min_step_size:
            return 0, step_size

        if sharpness_center is None:
            sharpness_center = self.measure_sharpness_with_metric(position, self.direction_metric)
        sharpness_up = self.measure_sharpness_with_metric(position + step_size, self.direction_metric)
        sharpness_down = self.measure_sharpness_with_metric(position - step_size, self.direction_metric)

        logger.debug(f"  center={sharpness_center:.4e}, up={sharpness_up:.4e}, down={sharpness_down:.4e}")

        if sharpness_up > sharpness_center and sharpness_up > sharpness_down:
            return 1, step_size
        elif sharpness_down > sharpness_center and sharpness_down > sharpness_up:
            return -1, step_size

        scale = max(abs(sharpness_center), 1e-12)  # avoid 0/0 on a flat (zero-sharpness) frame
        rel_up = abs(sharpness_up - sharpness_center) / scale
        rel_down = abs(sharpness_down - sharpness_center) / scale
        if rel_up < plateau_threshold and rel_down < plateau_threshold:
            logger.debug(f"[combined] Plateau detected at {position}")
            return 0, step_size

        return self._direction_test_combined(position, step_size // 2, sharpness_center)

    def hill_climb_combined(self, start_pos, step_size=None):
        step_size = step_size or self.initial_step_size
        best_sharpness = self.measure_sharpness_with_metric(start_pos, self.hillclimb_metric)
        best_pos = start_pos

        direction, step_size = self._direction_test_combined(start_pos, step_size, None)
        # NOTE: sharpness_center for direction test uses direction_metric;
        # re-measure with hillclimb_metric for consistent comparison below
        best_sharpness = self.measure_sharpness_with_metric(best_pos, self.hillclimb_metric)

        while step_size >= self.min_step_size:
            new_pos = int(np.clip(best_pos + direction * step_size, 0, self.focuser.max_step))
            new_sharpness = self.measure_sharpness_with_metric(new_pos, self.hillclimb_metric)

            if new_sharpness > best_sharpness:
                logger.debug(f"[combined] Improved: {best_sharpness:.4e} -> {new_sharpness:.4e} "
                            f"at {new_pos}, step={step_size}, metric={self.hillclimb_metric}")
                best_pos, best_sharpness = new_pos, new_sharpness
            else:
                logger.debug(f"[combined] Worse: {best_sharpness:.4e} -> {new_sharpness:.4e} "
                            f"at {new_pos}. Reversing, halving step.")
                direction *= -1
                step_size //= 2

        return best_pos, best_sharpness

    def run(self):
        import time, os
        start = time.time()
        logger.info(f'Starting combined auto-focus (direction={self.direction_metric}, '
                   f'hillclimb={self.hillclimb_metric})...')

        if self.debug_save:
            os.makedirs('af_debug', exist_ok=True)

        optimal_position, optimal_sharpness = self.hill_climb_combined(
            self.start_pos, self.initial_step_size)
        logger.info(f'Combined auto-focus done in {time.time()-start:.2f}s -> '
                   f'position: {optimal_position}, sharpness: {optimal_sharpness:.2f}')
        return optimal_position


COMBINED_METRIC = 'combined'


def stacking_metric(metric: str) -> str:
    """Return the sharpness metric to be used for image stacking.

    'combined' is an autofocus strategy only, so stacking falls back to
    the plain Brenner metric; all other metrics are passed through.
    """
    return 'brenner' if metric == COMBINED_METRIC else metric


def create_autofocus(metric: str, **kwargs) -> AutoFocus:
    """Build the AutoFocus instance for a ``meta.metric`` config value.

    'combined' selects AutoFocusCombined (FFT direction test, Brenner
    hill climbing); any other value is used as the plain metric of
    AutoFocus. kwargs are forwarded to the constructor.
    """
    if metric == COMBINED_METRIC:
        return AutoFocusCombined(metric='brenner',
                                 direction_metric='fft',
                                 hillclimb_metric='brenner',
                                 **kwargs)
    return AutoFocus(metric=metric, **kwargs)
