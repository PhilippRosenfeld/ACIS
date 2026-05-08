import numpy as np

class MockCamera:
    """Mock camera for testing AutoExposure"""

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