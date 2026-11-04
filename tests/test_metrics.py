import numpy as np
import pytest

from utils.metrics import laplacian_variance, tenengrad, brenner, fft_high_frequency
#python -m pytest tests/test_metrics.py

rng = np.random.default_rng(1)
SHARP = (rng.standard_normal((64, 64)) * 3000 + 20000).clip(0, 65535).astype(np.uint16)


def _blur(img, k=5):
    import cv2
    return cv2.blur(img, (k, k))


ALL_HIGHER_IS_SHARPER = [laplacian_variance, tenengrad, brenner]


@pytest.mark.parametrize('metric', ALL_HIGHER_IS_SHARPER)
def test_sharp_scores_higher_than_blurred(metric):
    assert metric(SHARP) > metric(_blur(SHARP))


def test_fft_metric_is_lower_for_sharp_frame():
    """fft_high_frequency returns 1 - high-frequency fraction (see AutoFocus):
    sharper frames contain more high-frequency energy -> smaller value."""
    assert fft_high_frequency(SHARP) < fft_high_frequency(_blur(SHARP))


@pytest.mark.parametrize('metric', ALL_HIGHER_IS_SHARPER)
def test_flat_frame_has_zero_sharpness(metric):
    flat = np.full((32, 32), 1234, dtype=np.uint16)
    assert metric(flat) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize('metric', ALL_HIGHER_IS_SHARPER + [fft_high_frequency])
def test_metrics_return_python_float(metric):
    assert isinstance(metric(SHARP), float)


@pytest.mark.parametrize('metric', ALL_HIGHER_IS_SHARPER + [fft_high_frequency])
def test_metrics_are_deterministic(metric):
    assert metric(SHARP) == metric(SHARP.copy())


def test_brenner_ignores_period_two_checker_pattern():
    """Brenner uses a 2-pixel baseline, so a Bayer-like period-2 pattern
    does not contribute (basis of its robustness on one-shot-color sensors)."""
    x = np.arange(64)
    checker = np.tile(np.where(x % 2 == 0, 1000, 5000), (64, 1)).astype(np.uint16)
    assert brenner(checker) == pytest.approx(0.0, abs=1e-9)


def test_brenner_detects_real_edge():
    edge = np.zeros((32, 32), dtype=np.uint16)
    edge[:, 16:] = 20000
    assert brenner(edge) > 0


def test_fft_cutoff_fraction_changes_result():
    assert fft_high_frequency(SHARP, cutoff_fraction=0.3) != \
        fft_high_frequency(SHARP, cutoff_fraction=0.9)


def test_fft_metric_value_range():
    value = fft_high_frequency(SHARP)
    assert 0.0 <= value <= 1.0
