"""
Atmospheric extinction model for photometric color correction.

Implements the three-component extinction model (Rayleigh scattering,
aerosol extinction, ozone absorption) after Hayes & Latham (1975),
with airmass computation after Kasten & Young (1989).

References:
    Hayes, D. S., & Latham, D. W. (1975), ApJ 197, 593
    Kasten, F., & Young, A. T. (1989), Applied Optics 28, 4735
"""

import numpy as np  

def airmass(altitude_deg: float) -> float:
    """
    Compute relative airmass from apparent altitude.

    Airmass approximation after Kasten & Young (1989).
    Valid down to the horizon, better than 1/cos(z) below ~30° altitude.
    
    Args:
        altitude_deg: Apparent altitude of the object in degrees.

    Returns:
        Relative airmass (1.0 at zenith).
    """
    if altitude_deg <= 0:
        raise ValueError("Object below horizon")
    return 1.0 / (np.sin(np.radians(altitude_deg)) 
                  + 0.50572 * (altitude_deg + 6.07995) ** -1.6364)
    
def k_rayleigh(wavelength_nm: np.ndarray, station_height_km: float = 0.2) -> np.ndarray:
    """
    Rayleigh scattering extinction coefficient.

    After Hayes & Latham (1975). Scales with station altitude via the
    atmospheric pressure scale height (7.996 km).

    Args:
        wavelength_nm:     Wavelengths in nanometers.
        station_height_km: Observatory altitude above sea level in km.

    Returns:
        Extinction coefficient in mag/airmass.
    """
    return 0.1451 * (510.0 / wavelength_nm)**4 * np.exp(-station_height_km / 7.996)


def k_aerosol(wavelength_nm: np.ndarray,
              aod_550: float = 0.10,
              alpha: float = 1.3,
              station_height_km: float = 0.2) -> np.ndarray:
    """
    Aerosol extinction coefficient (Ångström law).

    A0 is the extinction at 1 µm; typical values range from 0.05 (excellent mountain site)
    to 0.15 (urban site). alpha is the Ångström exponent.

    Args:
        wavelength_nm:     Wavelengths in nanometers.
        aod_550:           Aerosol optical depth at 550 nm.
        alpha:             Ångström exponent (typically 0.5-2.5).
        station_height_km: Observatory altitude in km. Aerosol scale
                           height is ~1.5 km.

    Returns:
        Extinction coefficient in mag/airmass.
    """
    return 1.0857 * aod_550 * (550.0 / wavelength_nm)**alpha * np.exp(-station_height_km / 1.5) #A0 ->aod_550
    #return A0 * wavelength_nm ** -alpha * np.exp(-station_height_km / 1.5)



def k_ozone(wavelength_nm: np.ndarray, ozone_column_atmcm: float = 0.33) -> np.ndarray:
    """
    Ozone absorption in the Chappuis band.

    Args:
        wavelength_nm:      Wavelengths in nanometers.
        ozone_column_atmcm: Ozone column in atm-cm (typical mid-latitude
                            value: 0.30-0.35).

    Returns:
        Extinction coefficient in mag/airmass.
    """
    # Chappuis band ozone absorption coefficients, tabulated
    # Wavelength [nm] -> a_oz [mag / airmass / atm-cm]
    # Digitized from Hayes & Latham (1975), Table 4
    _OZONE_WL = np.array([400, 410, 420, 430, 440, 450, 460, 470, 480, 490,
                  500, 510, 520, 530, 540, 550, 560, 570, 580, 590,
                  600, 610, 620, 630, 640, 650, 660, 670, 680, 690,
                  700])
    _OZONE_A  = np.array([0.000, 0.000, 0.001, 0.002, 0.003, 0.006, 0.009, 0.014, 0.021, 0.028,
                  0.036, 0.044, 0.054, 0.065, 0.077, 0.092, 0.108, 0.122, 0.131, 0.123,
                  0.132, 0.125, 0.116, 0.108, 0.098, 0.092, 0.082, 0.065, 0.044, 0.032,
                  0.023])

    return ozone_column_atmcm * np.interp(wavelength_nm, _OZONE_WL, _OZONE_A, left=0.0, right=0.0)

def k_total(wavelength_nm: np.ndarray,
            station_height_km: float = 0.2,
            A0: float = 0.10,
            alpha: float = 1.3,
            ozone_column_atmcm: float = 0.33) -> np.ndarray:
    """
    Total extinction coefficient: Rayleigh + aerosol + ozone.

    Returns:
        Extinction coefficient in mag/airmass.
    """
    return (k_rayleigh(wavelength_nm, station_height_km)
            + k_aerosol(wavelength_nm, A0, alpha, station_height_km)
            + k_ozone(wavelength_nm, ozone_column_atmcm))
    
def atmospheric_transmission(wavelength_nm: np.ndarray,
                             airmass: float,
                             **kwargs) -> np.ndarray:
    """
    Atmospheric transmission spectrum for a given airmass.

    T(lambda, X) = 10^(-0.4 * k(lambda) * X)

    Args:
        wavelength_nm: Wavelengths in nanometers.
        airmass:       Relative airmass (from airmass()).
        **kwargs:      Forwarded to k_total (A0, alpha, etc.).

    Returns:
        Transmission in [0, 1] per wavelength.
    """
    k = k_total(wavelength_nm, **kwargs)
    return 10 ** (-0.4 * k * airmass)