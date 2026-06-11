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

def brenner(frame: np.ndarray) -> float:
    """
    Compute the Brenner gradient sharpness metric.

    Sums squared differences between pixels separated by a distance of 2
    in both horizontal and vertical directions. The 2-pixel offset acts as
    an implicit low-pass filter that reduces sensitivity to single-pixel
    noise compared to direct gradient measures.

    This 2D variant extends the classical 1D Brenner gradient (horizontal
    only) by adding the vertical component, which improves sensitivity for
    objects with structure in both directions, such as planetary disks
    with surface features.

    Args:
        frame: Captured image as a 2D numpy array.

    Returns:
        Sum of squared 2-pixel differences. Higher is sharper.
    """
    f = frame.astype(np.float64)
    diff_x = f[:, 2:] - f[:, :-2]
    diff_y = f[2:, :] - f[:-2, :]
    return float((diff_x ** 2).sum() + (diff_y ** 2).sum())


def fft_high_frequency(frame: np.ndarray, cutoff_fraction: float = 0.25) -> float:
    """
    Compute sharpness from high-frequency content in the Fourier spectrum.

    Defocus mathematically acts as a low-pass filter that attenuates high
    spatial frequencies. By measuring the energy in the high-frequency
    region of the FFT magnitude spectrum, this metric directly quantifies
    how much fine detail the image preserves.

    Physically the most direct sharpness measure but computationally
    expensive for large frames (O(N log N) for an N×N image).

    Args:
        frame:             Captured image as a 2D numpy array.
        cutoff_fraction:   Fraction of the spectrum radius considered
                           "low frequency" and excluded from the sum
                           (default: 0.25). Pixels outside a centered
                           circle of this radius are counted as
                           high-frequency content.

    Returns:
        Sum of high-frequency magnitudes. Higher is sharper.
    """
    f = np.fft.fft2(frame.astype(np.float64))
    f_shift = np.fft.fftshift(f)
    magnitude = np.abs(f_shift)

    h, w = frame.shape
    cy, cx = h // 2, w // 2
    r = int(min(cy, cx) * cutoff_fraction)

    # Maske: 0 im Zentrum (low freq), 1 außerhalb (high freq)
    y, x = np.ogrid[:h, :w]
    mask = ((x - cx) ** 2 + (y - cy) ** 2) > r ** 2

    return float(magnitude[mask].sum())