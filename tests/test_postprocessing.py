import numpy as np
import pytest

from processing.postprocessing import PostProcessing
from utils.configManager import load_config
#python -m pytest tests/test_postprocessing.py

rng = np.random.default_rng(2)
GRAY = (rng.standard_normal((48, 48)) * 2000 + 20000).clip(0, 65535).astype(np.uint16)
COLOR = np.stack([GRAY, GRAY // 2, GRAY // 3], axis=2)


@pytest.fixture
def cfg():
    return load_config()['postprocessing']


@pytest.fixture
def pp(cfg):
    return PostProcessing(cfg)


@pytest.mark.parametrize('method', ['bilateral', 'nlm'])
@pytest.mark.parametrize('img', [GRAY, COLOR], ids=['gray', 'color'])
def test_denoising_keeps_shape_and_dtype(pp, method, img):
    out = pp.apply_denoising(img, method=method)
    assert out.shape == img.shape
    assert out.dtype == np.uint16


@pytest.mark.parametrize('method', ['bilateral', 'nlm'])
def test_denoising_reduces_noise(pp, method):
    out = pp.apply_denoising(GRAY, method=method)
    assert out.astype(float).std() < GRAY.astype(float).std()


def test_unknown_denoising_method_returns_input(pp):
    out = pp.apply_denoising(GRAY, method='does-not-exist')
    assert out is GRAY


def test_unsharp_masking_increases_contrast(pp):
    out = pp.apply_unsharp_masking(GRAY, strength=1.0, blur_radius=3)
    assert out.dtype == np.uint16
    assert out.astype(float).std() > GRAY.astype(float).std()


def test_unsharp_masking_zero_strength_is_identity(pp):
    out = pp.apply_unsharp_masking(GRAY, strength=0.0)
    assert np.abs(out.astype(int) - GRAY.astype(int)).max() <= 1


def test_laplacian_pyramid_keeps_shape_and_dtype(pp):
    out = pp.apply_laplacian_pyramid_sharpening(GRAY, levels=3,
                                                weights=[1.0, 1.5, 1.2])
    assert out.shape == GRAY.shape and out.dtype == np.uint16


def test_laplacian_pyramid_default_weights(pp):
    out = pp.apply_laplacian_pyramid_sharpening(GRAY)
    assert out.shape == GRAY.shape


def test_linear_stretch_maps_percentiles_to_range(pp):
    out = pp.apply_lin_stretch(GRAY, low_pct=2.0, high_pct=99.9)
    assert out.dtype == np.uint16
    assert out.min() == 0
    assert out.max() == 65535


def test_asinh_stretch_is_monotonic_and_brightens_dark_values(pp):
    ramp = np.linspace(0, 65535, 256).astype(np.uint16).reshape(1, -1)
    out = pp.apply_asinh_stretch(ramp, beta=10)
    assert np.all(np.diff(out.astype(int)[0]) >= 0)
    assert out[0, 0] == 0
    assert out[0, -1] >= 65534  # float truncation to uint16
    assert out[0, 64] > ramp[0, 64]


def test_is_color():
    assert PostProcessing._is_color(COLOR)
    assert not PostProcessing._is_color(GRAY)


def _cfg_with(cfg, **enabled):
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    for key in ('denoising', 'unsharp_masking', 'laplacian_pyramid',
                'histogram_stretching'):
        cfg[key]['enabled'] = enabled.get(key, False)
    return cfg


def test_process_all_disabled_returns_input_unchanged(cfg):
    pp = PostProcessing(_cfg_with(cfg))
    assert pp.process(GRAY) is GRAY


@pytest.mark.parametrize('step', ['denoising', 'unsharp_masking',
                                  'laplacian_pyramid', 'histogram_stretching'])
def test_process_each_step_individually(cfg, step):
    pp = PostProcessing(_cfg_with(cfg, **{step: True}))
    out = pp.process(GRAY)
    assert out.shape == GRAY.shape and out.dtype == np.uint16


def test_process_linear_stretch_selected_by_lin(cfg):
    cfg = _cfg_with(cfg, histogram_stretching=True)
    cfg['histogram_stretching']['method'] = 'lin'
    out = PostProcessing(cfg).process(GRAY)
    assert out.max() == 65535 and out.min() == 0


def test_process_all_steps_enabled(cfg):
    pp = PostProcessing(_cfg_with(cfg, denoising=True, unsharp_masking=True,
                                  laplacian_pyramid=True,
                                  histogram_stretching=True))
    out = pp.process(COLOR)
    assert out.shape == COLOR.shape
