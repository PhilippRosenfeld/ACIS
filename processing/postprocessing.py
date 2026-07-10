import numpy as np
import cv2
from utils.logger import setup_logger


logger = setup_logger()
logger.info("=== Post-processing module loaded ===")

class PostProcessing:
    """
    Post-processing pipeline for stacked planetary images.

    Applies a configurable sequence of enhancement steps to a stacked
    image: noise reduction, unsharp masking, and wavelet-based sharpening.
    Each step can be enabled or disabled independently.
    """
    
    def __init__(self, cfg: dict = None):
        """
        Initialize the post-processing pipeline.
        """
        self.cfg = cfg

    def apply_denoising(self, img, method='bilateral') -> np.ndarray:
        """
        Reduce sensor noise while preserving planetary detail.

        Converts the image to float32, applies the selected filter, and
        returns a uint16 result. Two methods are supported:

        - 'bilateral': Edge-preserving spatial filter. Fast and effective
          for most seeing conditions.
        - 'nlm': Patch-based denoising. Higher quality but
          slower.

        Args:
            img:    Input image as a 2D uint16 array.
            method: Denoising algorithm — 'bilateral' or 'nlm'
                    (default: 'bilateral').

        Returns:
            Denoised image as a 2D uint16 array.
        """
        
        if method == 'bilateral':
            img_float = img.astype(np.float32) / 65535.0
            filtered = cv2.bilateralFilter(
                img_float,
                self.cfg['denoising']['bilateral_d'],
                self.cfg['denoising']['bilateral_sigma_color'],
                self.cfg['denoising']['bilateral_sigma_space']
            )
            return (filtered * 65535).astype(np.uint16)

        elif method == 'nlm':
            if self._is_color(img):
                out = np.empty_like(img)
                for c in range(img.shape[2]):
                    out[:, :, c] = cv2.fastNlMeansDenoising(
                        img[:, :, c],
                        h=[float(self.cfg['denoising']['nlm_h'])],
                        templateWindowSize=self.cfg['denoising']['nlm_template_window'],
                        searchWindowSize=self.cfg['denoising']['nlm_search_window'],
                        normType=cv2.NORM_L1
                    )
                return out
            return cv2.fastNlMeansDenoising(
                        img[:, :, c],
                        h=[float(self.cfg['denoising']['nlm_h'])],
                        templateWindowSize=self.cfg['denoising']['nlm_template_window'],
                        searchWindowSize=self.cfg['denoising']['nlm_search_window'],
                        normType=cv2.NORM_L1
                    )

        else:
            logger.warning(f"Unknown denoising method '{method}', returning unchanged")
            return img



    def apply_unsharp_masking(self, img: np.ndarray, strength: float = 1, blur_radius: int = 3) -> np.ndarray:
        """
        Enhance edge contrast using unsharp masking.

        Computes a blurred version of the image and adds a scaled
        difference back to the original:
            sharpened = original + strength × (original − blurred)

        Args:
            img:         Input image as a 2D uint16 array.
            strength:    Sharpening intensity. Values > 1 increase
                         sharpening; typical range 0.5–2.0 (default: 1).
            blur_radius: Radius of the Gaussian blur kernel in pixels.
                         Larger values affect coarser structures
                         (default: 3).

        Returns:
            Sharpened image as a 2D uint16 array, clipped to valid range.
        """
        img_float = img.astype(np.float32) / 65535.0
        
        blurred = cv2.GaussianBlur(img_float, (blur_radius*2+1, blur_radius*2+1), 0)
        sharpened = img_float + strength * (img_float - blurred)
        sharpened = np.clip(sharpened, 0, 1)
        
        return (sharpened * 65535).astype(np.uint16)

    def apply_laplacian_pyramid_sharpening(self, img: np.ndarray, 
                                levels: int = 3,
                                weights: list = None) -> np.ndarray:
        """
        Selectively sharpen planetary detail using multi-scale decomposition.

        Decomposes the image into frequency planes by iteratively
        subtracting Gaussian-blurred versions. Each plane captures detail
        at a specific spatial scale. Planes are recombined with individual
        weights, allowing fine detail (level 1) to be amplified more
        strongly than coarse structure (level N).

        Args:
            img:     Input image as a 2D uint16 array.
            levels:  Number of decomposition levels. More levels capture
                     coarser structures (default: 3).
            weights: Per-level amplification factors, finest level first.
                     Values > 1 sharpen, < 1 suppress. Defaults to
                     [1.5, 1.2, 0.8] if not provided.

        Returns:
            Sharpened image as a 2D uint16 array, clipped to valid range.
        """
        if weights is None:
            weights = [1.5, 1.2, 0.8]

        img_float = img.astype(np.float32) / 65535.0
        
        planes = []
        current = img_float.copy()
        
        for i in range(levels):
            blurred = cv2.GaussianBlur(current, (5, 5), 0)
            detail = current - blurred
            planes.append(detail)
            current = blurred
        
        residual = current
        
        result = residual.copy()
        for i, (plane, weight) in enumerate(zip(planes, weights)):
            result += weight * plane
        
        result = np.clip(result, 0, 1)
        return (result * 65535).astype(np.uint16)
    
    def apply_lin_stretch(self, img, low_pct=2.0, high_pct=99.9):
        """
        Linear stretching
        Rescales pixel values to enhance contrast. 
        The low and high percentiles are mapped to 0 and 65535, 
        respectively, with linear interpolation in between.
        Args:
            img: Input image as a 2D uint16 array.
            low_pct: lower percentile (default: 2.0)
            high_pct: upper percentile (default: 99.9)
        """
        img_float = img.astype(np.float32)
        lo = np.percentile(img_float, low_pct)
        hi = np.percentile(img_float, high_pct)
        stretched = (img_float - lo) / (hi - lo)
        stretched = np.clip(stretched, 0, 1)
        return (stretched * 65535).astype(np.uint16)
    
    def apply_asinh_stretch(self, img, beta=10):
        """
        Asinh stretching
        Compresses bright areas, enhances faint details.
        Args:
            img: Input image as a 2D uint16 array.
            beta: stretching factor (higher = more aggressive). Typical range 5–20 (default: 10).
        """
        img_float = img.astype(np.float32) / 65535.0
        stretched = np.arcsinh(img_float * beta) / np.arcsinh(beta)
        return (stretched * 65535).astype(np.uint16)

    def process(self, img: np.ndarray) -> np.ndarray:
        """
        Run the full post-processing pipeline on a stacked image.

        Applies enabled steps in sequence: denoising → unsharp masking →
        laplacian pyramid sharpening. Disabled steps are skipped. Each step receives
        the output of the previous one.

        Args:
            img: Stacked image as a 2D uint16 array.

        Returns:
            Post-processed image as a 2D uint16 array.
        """

        if self.cfg['denoising']['enabled']:
            logger.info("Applying denoising...")
            img = self.apply_denoising(
                img,
                method=self.cfg['denoising']['method']
            )
        if self.cfg['unsharp_masking']['enabled']:
            logger.info("Applying unsharp masking...")
            img = self.apply_unsharp_masking(
                img,
                strength=self.cfg['unsharp_masking']['strength'],
                blur_radius=self.cfg['unsharp_masking']['blur_radius']
            )
        if self.cfg['laplacian_pyramid']['enabled']:
            logger.info("Applying laplacian pyramid sharpening...")
            img = self.apply_laplacian_pyramid_sharpening(
                img,
                levels=self.cfg['laplacian_pyramid']['levels'],
                weights=self.cfg['laplacian_pyramid']['weights']
            )
            
        if self.cfg['histogram_stretching']['enabled']:
            logger.info("Applying histogram stretching...")
            if self.cfg['histogram_stretching']['method'] == 'lin':
                img = self.apply_lin_stretch(
                    img,
                    low_pct=self.cfg['histogram_stretching']['low_pct'],
                    high_pct=self.cfg['histogram_stretching']['high_pct']
                )
            elif self.cfg['histogram_stretching']['method'] == 'asinh':
                img = self.apply_asinh_stretch(
                    img,
                    beta=self.cfg['histogram_stretching']['beta']
                )

        return img
    
    @staticmethod
    def _is_color(img: np.ndarray) -> bool:
        return img.ndim == 3
