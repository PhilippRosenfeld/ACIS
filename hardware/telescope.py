import logging
import numpy as np
import time

logger = logging.getLogger('shared_logger')

class TelescopeController:
    """
    A wrapper around the ASCOM telescope interface to provide higher-level control methods.
    """
    
    def __init__(self, telescope):
        self._tel = telescope


    def offset_arcsec(self, d_ra_arcsec: float, d_dec_arcsec: float):
        """
        Shift the tracking target by a small angular offset.

        The mount continues to track sidereally after the offset.
        This is the primary method used by the spiral search algorithm
        to correct pointing errors when the object is not in the FoV.

        Args:
            d_ra_arcsec:  Offset in right ascension in arcseconds.
            d_dec_arcsec: Offset in declination in arcseconds.
        """
        cos_dec = np.cos(np.deg2rad(self.dec))
        d_ra_hours = (d_ra_arcsec / 3600.0) / 15.0 / max(cos_dec, 1e-6)
        d_dec_deg = d_dec_arcsec / 3600.0

        new_ra = self.ra + d_ra_hours
        new_dec = self.dec + d_dec_deg

        logger.debug(f'Offset by ΔRA={d_ra_arcsec:.1f}" ΔDEC={d_dec_arcsec:.1f}"')
        
        if self._tel.CanSlewAsync:
            self._tel.SlewToCoordinatesAsync(new_ra, new_dec)
            while self._tel.Slewing:
                time.sleep(0.1)
        else:
            self._tel.SlewToCoordinates(new_ra, new_dec)
    
    
    def halt(self):
        """Abort any current slew immediately."""
        try:
            self._tel.AbortSlew()
            logger.warning('Telescope slew aborted')
        except Exception as e:
            logger.error(f'Halt failed: {e}')

    @property
    def is_slewing(self) -> bool:
        """True while the mount is moving."""
        return self._tel.Slewing
    
    @property
    def ra(self) -> float:
        """Right ascension in hours (0-24)."""
        return self._tel.RightAscension

    @property
    def dec(self) -> float:
        """Declination in degrees (-90 to +90)."""
        return self._tel.Declination
