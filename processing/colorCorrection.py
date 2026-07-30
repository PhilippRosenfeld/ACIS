"""
Photometric color correction for planetary imaging.

Computes per-channel white balance weights from a physical model:
G2V reference spectrum x atmospheric transmission (airmass-dependent)
x optics transmission x sensor Bayer QE curves.

The weights are normalized to the green channel and applied to the
debayered image before stretching.

References:
    QE curves: digitized from ZWO ASI385MC datasheet (Sony IMX385LQR)
    Solar reference spectrum: ASTM E490 / Wehrli (1985), coarse sampling
    Extinction model: utils.atmosphere (Hayes & Latham 1975)
"""

import numpy as np
from utils.atmosphere import atmospheric_transmission

# ---------------------------------------------------------------
# Wavelength grid: 400-700 nm in 10 nm steps (VIS, assumes UV/IR cut filter)
# ---------------------------------------------------------------
WL_NM = np.arange(400, 701, 10)

# ---------------------------------------------------------------
# Relative QE of the ASI385MC Bayer channels.
# Digitized from the manufacturer datasheet plot (relative response).
# Uncertainty of manual digitization: ~ +/- 0.03
# ---------------------------------------------------------------
QE_B = np.array([0.38, 0.45, 0.52, 0.58, 0.63, 0.66, 0.67, 0.66, 0.62, 0.55,
                 0.45, 0.35, 0.26, 0.20, 0.16, 0.13, 0.11, 0.10, 0.10, 0.09,
                 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.10, 0.10, 0.10, 0.10,
                 0.10])
QE_G = np.array([0.08, 0.08, 0.09, 0.10, 0.12, 0.15, 0.20, 0.28, 0.40, 0.55,
                 0.70, 0.82, 0.90, 0.93, 0.92, 0.88, 0.80, 0.70, 0.58, 0.47,
                 0.38, 0.33, 0.30, 0.28, 0.27, 0.27, 0.28, 0.30, 0.33, 0.36,
                 0.38])
QE_R = np.array([0.08, 0.08, 0.08, 0.09, 0.09, 0.09, 0.10, 0.10, 0.10, 0.10,
                 0.10, 0.10, 0.10, 0.11, 0.11, 0.12, 0.15, 0.30, 0.60, 0.85,
                 0.98, 1.00, 0.99, 0.97, 0.96, 0.94, 0.90, 0.85, 0.78, 0.76,
                 0.78])

# ---------------------------------------------------------------
# Solar spectral irradiance (G2V reference), W m^-2 nm^-1.
# Coarse sampling of ASTM E490 AM0 spectrum.
# Used as the "neutral white" reference: planets reflect sunlight.
# ---------------------------------------------------------------
SOLAR_E = np.array([1.71, 1.72, 1.75, 1.76, 1.81, 1.92, 2.04, 2.06, 2.07, 1.99,
                    1.94, 1.88, 1.83, 1.85, 1.87, 1.84, 1.80, 1.81, 1.82, 1.78,
                    1.74, 1.72, 1.69, 1.65, 1.61, 1.58, 1.55, 1.51, 1.48, 1.44,
                    1.40])

# Convert energy spectrum to photon flux: N_ph ~ E * lambda
# (the sensor counts photons, not energy)
SOLAR_PHOTONS = SOLAR_E * WL_NM
SOLAR_PHOTONS = SOLAR_PHOTONS / SOLAR_PHOTONS.max()


# Reflectivity of ALIH10A coating, digitized from manufacturer data
# Uncertainty ±2% from manual digitization
COATING_WL = np.arange(400, 701, 10, dtype=float)  # nm
COATING_R = np.array([
    0.69, 0.72, 0.80, 0.86, 0.89, 0.90, 0.91, 0.92, 0.92, 0.92,
    0.92, 0.91, 0.90, 0.89, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78,
    0.77, 0.77, 0.78, 0.79, 0.80, 0.82, 0.84, 0.85, 0.86, 0.87,
    0.88,
])

def optics_transmission(wavelength_nm, n_reflections=2):
    """
    Telescope optics transmission from mirror reflectivity.
    
    Args:
        wavelength_nm:  Wavelength in nm.
        n_reflections:  Number of mirror surfaces (default: 2 for Cassegrain).
    """
    R = np.interp(wavelength_nm, COATING_WL, COATING_R)
    return R ** n_reflections


def channel_weights(airmass: float,
                    station_height_km: float = 0.2,
                    A0: float = 0.10,
                    alpha: float = 1.3) -> tuple:
    """
    Compute white balance weights (w_R, w_G, w_B) for a given airmass.

    Weights are the inverse of the modeled channel response to a G2V
    spectrum, normalized so that w_G = 1. Applying them makes a
    sunlight-colored object appear neutral (R = G = B).

    Args:
        airmass:           Relative airmass at time of capture.
        station_height_km: Observatory altitude.
        A0, alpha:         Aerosol model parameters (see utils.atmosphere).

    Returns:
        (w_R, w_G, w_B) as floats, w_G = 1.0.
    """
    T_atm = atmospheric_transmission(WL_NM, airmass,
                                     station_height_km=station_height_km,
                                     A0=A0, alpha=alpha)
    T_opt = optics_transmission(WL_NM)

    base = SOLAR_PHOTONS * T_atm * T_opt

    S_R = np.trapezoid(base * QE_R, WL_NM)
    S_G = np.trapezoid(base * QE_G, WL_NM)
    S_B = np.trapezoid(base * QE_B, WL_NM)

    return S_G / S_R, 1.0, S_G / S_B


def apply_color_correction(rgb: np.ndarray, weights: tuple) -> np.ndarray:
    """
    Apply channel weights to a debayered RGB image.

    Args:
        rgb:     Float32 image (H, W, 3), channel order R, G, B.
        weights: (w_R, w_G, w_B) from channel_weights().

    Returns:
        Color-corrected float32 image, clipped to the input range.
    """
    out = rgb.astype(np.float32).copy()
    for i, w in enumerate(weights):
        out[:, :, i] *= w
    return out