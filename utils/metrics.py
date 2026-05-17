import cv2
import numpy as np

def laplacian_variance(frame: np.ndarray) -> float:
    """
    Estimate image sharpness using the variance of the Laplacian.
    Higher values indicate sharper images.

    Args:
        frame: 2D numpy array (single image or region)

    Returns:
        Variance of the Laplacian — higher is sharper.
    """
    return cv2.Laplacian(frame, cv2.CV_64F).var()

def tenengrad(frame: np.ndarray) -> float:
    """
    Estimate image sharpness using the Tenengrad metric (Sobel gradient magnitude).
    More sensitive than Laplacian variance, especially for fine detail.

    Args:
        frame: 2D numpy array (single image or region)

    Returns:
        Mean squared gradient magnitude — higher is sharper.
    """
    frame_8bit = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gx = cv2.Sobel(frame_8bit, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(frame_8bit, cv2.CV_64F, 0, 1)
    return (gx**2 + gy**2).mean()