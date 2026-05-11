import numpy as np
import random

class MockCamera:
    """Mock camera for testing purposes"""

    def __init__(self, max_adu=65535):
        self.max_adu = max_adu
        self.exposure_limits = (0.0001, 60.0)

    def capture(self, exposure_s: float) -> np.ndarray:
        brightness = min(exposure_s * 100000, self.max_adu)
        noise = np.random.normal(0, 100, (100, 100))
        frame = np.clip(
            np.full((100, 100), brightness) + noise,
            0, self.max_adu
        ).astype(np.uint16)
        return frame
    
class MockFocusCamera:
    """Mock camera that simulates a focus curve for testing purposes"""

    def __init__(self, focuser, max_adu=65535, optimal_focus=None, focus_width=1000):
        self.max_adu = max_adu
        self.optimal_focus = optimal_focus  or random.randint(0, 10000)
        self.focus_width = focus_width
        self.focuser= focuser

    def capture(self, exposure_s: float) -> np.ndarray:
        current_pos = self.focuser.get_position()
        sharpness = np.exp(-0.5 * ((current_pos - self.optimal_focus) / self.focus_width) ** 2)
        
        noise_amplitude = self.max_adu * 0.1 * sharpness
        noise = np.random.normal(0, noise_amplitude + 1, (100, 100)) 
        frame = np.clip(
            np.full((100, 100), self.max_adu * 0.3) + noise,
            0, self.max_adu
        ).astype(np.uint16)
        return frame