import numpy as np
import pytest
from scipy import ndimage as ndi

from processing.imageStacking import ImageStacking
from processing.debayer import debayer_frame, debayer_sequence
from processing.postprocessing import PostProcessing
from processing.colorCorrection import channel_weights, apply_color_correction
from utils.atmosphere import airmass, atmospheric_transmission

def test_color_stacking_shape():
    images = np.random.randint(0, 65535, (5, 128, 128, 3), dtype=np.uint16)
    stacker = ImageStacking(images, region_size=32, avg_frames=2)
    result = stacker.process()
    assert result.ndim == 3 and result.shape[2] == 3

def test_color_stacking_channel_consistency():
    #All 3 channels filled identically → output channels must be identical
    mono = np.random.randint(0, 65535, (5, 128, 128), dtype=np.uint16)
    images = np.stack([mono]*3, axis=-1)
    result = ImageStacking(images, region_size=32, avg_frames=2).process()
    assert np.array_equal(result[...,0], result[...,1])
    assert np.array_equal(result[...,1], result[...,2])

def test_mono_stacking_still_works():
    """Mono input (N, H, W) must keep working unchanged (regression test)."""
    images = np.random.randint(0, 65535, (5, 128, 128), dtype=np.uint16)
    stacker = ImageStacking(images, region_size=32, avg_frames=2)
    result = stacker.process()

    assert result.ndim == 2
    assert result.dtype == np.uint16
    
def test_color_alignment_no_channel_shift():
    """
    Alignment must apply the identical shift to all channels: a colored
    square shifted between frames must come back with channels still
    congruent (no color fringing from per-channel offsets).
    """
    base = np.zeros((100, 100, 3), dtype=np.uint16)
    base[40:60, 40:60, 0] = 50000   # R
    base[40:60, 40:60, 1] = 40000   # G
    base[40:60, 40:60, 2] = 30000   # B

    shifts = [(0, 0), (2, -3), (-4, 5), (1, 1)]
    images = np.array([ndi.shift(base, shift=(*s, 0), order=1) for s in shifts])

    stacker = ImageStacking(images, region_size=32, avg_frames=2)
    aligned = stacker.align()

    # After alignment, R/G ratio inside the square must be uniform
    # (fringing would create ratio deviations at the edges)
    for img in aligned:
        core = img[45:55, 45:55, :].astype(np.float64)
        ratio_rg = core[..., 0] / np.maximum(core[..., 1], 1)
        assert np.allclose(ratio_rg, 1.25, atol=0.05), \
            "Channel misalignment detected (color fringing)"
            
# =====================================================================
# Debayering
# =====================================================================

def _make_rggb_mosaic(h, w, r_val, g_val, b_val):
    """Build a synthetic RGGB Bayer mosaic with constant channel values."""
    mosaic = np.zeros((h, w), dtype=np.uint16)
    mosaic[0::2, 0::2] = r_val   # R
    mosaic[0::2, 1::2] = g_val   # G
    mosaic[1::2, 0::2] = g_val   # G
    mosaic[1::2, 1::2] = b_val   # B
    return mosaic


def test_debayer_output_shape_and_dtype():
    mosaic = _make_rggb_mosaic(64, 64, 40000, 30000, 20000)
    rgb = debayer_frame(mosaic, bayer_pattern=0)   # ASI_BAYER_RG

    assert rgb.shape == (64, 64, 3)
    assert rgb.dtype == np.uint16


def test_debayer_channel_assignment():
    """
    A pure-red mosaic (only R pixels bright) must produce a red-dominant
    RGB image. Catches R/B swaps from a wrong pattern mapping.
    NOTE: passes for the synthetic pattern — the real zwoasi<->OpenCV
    mapping must additionally be verified once with a real capture.
    """
    mosaic = _make_rggb_mosaic(64, 64, r_val=50000, g_val=0, b_val=0)
    rgb = debayer_frame(mosaic, bayer_pattern=0)

    inner = rgb[8:-8, 8:-8, :].astype(np.float64)   # avoid border artifacts
    assert inner[..., 0].mean() > 10 * max(inner[..., 2].mean(), 1), \
        "Red mosaic did not land in the R channel — check Bayer mapping"


def test_debayer_sequence_shape():
    frames = np.stack([_make_rggb_mosaic(64, 64, 40000, 30000, 20000)] * 4)
    rgb = debayer_sequence(frames, bayer_pattern=0)
    assert rgb.shape == (4, 64, 64, 3)
    
# =====================================================================
# PostProcessing — color ratio preservation
# =====================================================================

@pytest.fixture
def pp_cfg():
    return {
        'denoising': {
            'enabled': True, 'method': 'bilateral',
            'bilateral_d': 5, 'bilateral_sigma_color': 0.02,
            'bilateral_sigma_space': 5,
            'nlm_h': 3, 'nlm_template_window': 7, 'nlm_search_window': 21,
        },
        'unsharp_masking': {'enabled': False, 'strength': 0.7, 'blur_radius': 5},
        'laplacian_pyramid': {'enabled': False, 'levels': 3, 'weights': [0.8, 1.5, 1.2]},
        'histogram_stretching': {'enabled': True, 'method': 'lin',
                                 'low_pct': 2.0, 'high_pct': 99.9, 'beta': 10},
    }


def test_pp_accepts_color_input(pp_cfg):
    img = np.random.randint(500, 40000, (128, 128, 3), dtype=np.uint16)
    result = PostProcessing(cfg=pp_cfg).process(img)

    assert result.shape == img.shape
    assert result.dtype == np.uint16


def test_pp_mono_still_works(pp_cfg):
    """Regression: mono path unchanged."""
    img = np.random.randint(500, 40000, (128, 128), dtype=np.uint16)
    result = PostProcessing(cfg=pp_cfg).process(img)
    assert result.shape == img.shape


def test_lin_stretch_preserves_color_ratio(pp_cfg):
    """
    Linear stretch uses global percentiles: a constant R=2xB ratio must
    survive the stretch (per-channel percentiles would equalize it).
    Uses a gradient so the stretch actually rescales.
    """
    gradient = np.linspace(2000, 30000, 128*128).reshape(128, 128).astype(np.float32)
    img = np.zeros((128, 128, 3), dtype=np.uint16)
    img[..., 0] = gradient.astype(np.uint16)              # R
    img[..., 1] = (gradient * 0.75).astype(np.uint16)     # G
    img[..., 2] = (gradient * 0.5).astype(np.uint16)      # B

    pp = PostProcessing(cfg=pp_cfg)
    result = pp.apply_lin_stretch(img).astype(np.float64)

    # Compare ratios in the bright half (avoid clipping at the black point)
    mask = result[..., 0] > 20000
    ratio = result[..., 0][mask] / np.maximum(result[..., 2][mask], 1)
    # Note: the subtraction of `lo` shifts ratios slightly — allow tolerance
    assert np.median(ratio) > 1.5, \
        f"R/B ratio collapsed to {np.median(ratio):.2f} — stretch not color-safe"


def test_nlm_color_runs(pp_cfg):
    """NLM on color input must run per channel without shape errors."""
    pp_cfg['denoising']['method'] = 'nlm'
    img = np.random.randint(500, 40000, (64, 64, 3), dtype=np.uint16)
    result = PostProcessing(cfg=pp_cfg).apply_denoising(img, method='nlm')
    assert result.shape == img.shape
    
# =====================================================================
# Atmosphere & color correction model
# =====================================================================

def test_airmass_zenith_is_one():
    assert airmass(90.0) == pytest.approx(1.0, abs=0.01)


def test_airmass_increases_towards_horizon():
    alts = [90, 60, 45, 30, 20, 10]
    airmasses =  [airmass(a) for a in alts]
    assert all(x2 > x1 for x1, x2 in zip(airmasses, airmasses[1:]))


def test_airmass_below_horizon_raises():
    with pytest.raises(ValueError):
     airmass(-5.0)


def test_transmission_blue_weaker_than_red():
    """Rayleigh scattering: blue must be attenuated more than red."""
    wl = np.array([450.0, 650.0])   # blue, red — in nanometers
    T = atmospheric_transmission(wl, airmass=2.0)
    assert T[0] < T[1]


def test_transmission_decreases_with_airmass():
    wl = np.array([550.0])   # nanometers
    T1 = atmospheric_transmission(wl, airmass=1.0)[0]
    T2 = atmospheric_transmission(wl, airmass=2.5)[0]
    assert T2 < T1


def test_channel_weights_normalized_to_green():
    _, w_G, _ = channel_weights(airmass=1.5)
    assert w_G == 1.0


def test_blue_weight_increases_with_airmass():
    """Lower altitude -> more blue extinction -> larger blue weight."""
    _, _, w_B_zenith = channel_weights(airmass=1.0)
    _, _, w_B_low    = channel_weights(airmass=2.5)
    assert w_B_low > w_B_zenith


def test_apply_color_correction_scales_channels():
    img = np.full((10, 10, 3), 1000.0, dtype=np.float32)
    out = apply_color_correction(img, (2.0, 1.0, 0.5))

    assert out[..., 0].mean() == pytest.approx(2000.0)
    assert out[..., 1].mean() == pytest.approx(1000.0)
    assert out[..., 2].mean() == pytest.approx(500.0)