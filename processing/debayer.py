# processing/debayer.py
"""
Debayering of raw Bayer mosaic frames to RGB.

Uses OpenCV edge-aware demosaicing (EA variant) which produces fewer
zipper artifacts on high-contrast planetary limbs than bilinear
interpolation.
"""

import cv2
import numpy as np

# zwoasi BayerPattern index -> OpenCV conversion code
# Note: OpenCV names the pattern by the 2x2 block starting at (0,0)
# of the *output*; the mapping below is the empirically correct one
# for zwoasi raw output. VERIFY against a known-color target once!
_BAYER_TO_CV2 = {
    0: cv2.COLOR_BayerBG2RGB_EA,  # ASI_BAYER_RG (RGGB sensor) → OpenCV "BG"
    1: cv2.COLOR_BayerRG2RGB_EA,  # ASI_BAYER_BG → OpenCV "RG"
    2: cv2.COLOR_BayerGB2RGB_EA,  # ASI_BAYER_GR → OpenCV "GB"
    3: cv2.COLOR_BayerGR2RGB_EA,  # ASI_BAYER_GB → OpenCV "GR"
}


def debayer_frame(frame: np.ndarray, bayer_pattern: int) -> np.ndarray:
    """
    Demosaic a single raw Bayer frame.

    Args:
        frame:         2D uint16 raw mosaic (H, W).
        bayer_pattern: zwoasi BayerPattern index (0-3).

    Returns:
        RGB image (H, W, 3), uint16, channel order R, G, B.
    """
    return cv2.cvtColor(frame, _BAYER_TO_CV2[bayer_pattern])


def debayer_sequence(frames: np.ndarray, bayer_pattern: int) -> np.ndarray:
    """
    Demosaic a stack of raw frames.

    Args:
        frames: (N, H, W) uint16 raw mosaics.

    Returns:
        (N, H, W, 3) uint16 RGB frames.
    """
    N, H, W = frames.shape
    out = np.empty((N, H, W, 3), dtype=frames.dtype)
    for i in range(N):
        out[i] = debayer_frame(frames[i], bayer_pattern)
    return out