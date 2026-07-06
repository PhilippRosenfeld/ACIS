import numpy as np
import scipy.ndimage as ndi
from skimage.registration import phase_cross_correlation
from utils.metrics import laplacian_variance, tenengrad, brenner, fft_high_frequency
import cv2


class ImageStacking:
    """
    Implements a regional Lucky Imaging pipeline with overlapping tiles.

    Frames are aligned to a common reference, divided into overlapping
    square regions (50% overlap), and the sharpest frames per region are
    selected and averaged. A Hanning window weights each region's
    contribution, producing seamless transitions in the assembled image.
    """
    def __init__(self,
                 images: np.ndarray,
                 region_size: int = 128,
                 avg_frames: int = 3,
                 feathering: float = 1,
                 metric='brenner'):
        """
        Initialize the ImageStacking processor.

        Args:
            images: (N, H, W) Mono  or  (N, H, W, 3) RGB.
            region_size:   Size of square regions for quality ranking
                           (default: 128 pixels). Adjacent regions
                           overlap by region_size // 2.
            avg_frames:    Number of top frames to average per region
                           (default: 3).
            feathering:    Blend factor for feathering mask (0 = flat,
                           1 = full Hanning, default: 1).
            metric:        Sharpness metric ('laplacian', 'tenengrad', 'brenner', or 'fft').
        """
        self.images = images
        self.region_size = region_size
        self.frame_avg = avg_frames
        self.feathering = feathering
        self.metric = metric
        self.is_color = False  # This will be set based on camera properties
    def _analysis_channel(self, frames):
        """Green channel for color data, identity for mono"""
        return frames[...,1] if self.is_color else frames

    def align(self) -> np.ndarray:
        """
        Align all frames to the sharpest frame using phase cross-correlation.

        The sharpest frame is selected as reference by Laplacian variance.
        Translation offsets are measured on a central 50% patch for speed,
        as seeing shifts affect the whole image uniformly, then applied to
        the full frame.

        Returns:
            Aligned frames as a 3D array (N, H, W).
        """
        analysis = self._analysis_channel(self.images)
        sharpness = [self.__measure_quality(frame) for frame in self.images]
        ref_idx = np.argmax(sharpness)

        H, W = analysis[0].shape
        y0, y1 = H // 4, 3 * H // 4
        x0, x1 = W // 4, 3 * W // 4
        ref_patch = analysis[ref_idx][y0:y1, x0:x1]

        for i in range(len(self.images)):
            if i == ref_idx:
                continue
            offset, _, _ = phase_cross_correlation(ref_patch,
                                                   analysis[i][y0:y1, x0:x1])
            if self.is_color:
                # same shift for all 3 channels
                self.images[i] = ndi.shift(self.images[i],
                                           shift=(*offset, 0), order=1)
            else:
                self.images[i] = ndi.shift(self.images[i], shift=offset, order=1)
        return self.images

    def region_splitting(self, frames: np.ndarray) -> np.ndarray:
        """
        Divide frames into overlapping square regions using sliding windows.

        With stride = region_size // 2, neighbouring regions overlap by 50%,
        enabling seamless blending in stack_images via the Hanning mask.

        Args:
            frames: Aligned frames (N, H, W).

        Returns:
            Regions as a 5D array (N, n_y, n_x, region_size, region_size).
        """
        N, H, W = frames.shape
        R = self.region_size
        stride = R // 2

        n_y = (H - R) // stride + 1
        n_x = (W - R) // stride + 1

        regions = np.empty((N, n_y, n_x, R, R), dtype=frames.dtype)
        for j in range(n_y):
            for k in range(n_x):
                y0 = j * stride
                x0 = k * stride
                regions[:, j, k] = frames[:, y0:y0+R, x0:x0+R]

        return regions

    def __measure_quality(self, frame: np.ndarray) -> float:
        """
        Measure the sharpness of a single frame or region.

        Args:
            frame: 2D numpy array.

        Returns:
            Sharpness metric value. Higher is sharper.
        """
        if self.metric == 'laplacian':
            return laplacian_variance(frame)
        elif self.metric == 'tenengrad':
            return tenengrad(frame)
        elif self.metric == 'brenner':
            return brenner(frame)
        elif self.metric == 'fft':
            return fft_high_frequency(frame)
        else:
            raise ValueError(f"Unsupported sharpness metric: {self.metric}")

    def rank_images(self, regions: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """
        Rank frames by sharpness for each region and return the best frame indices.

        For Laplacian, Tenengrad, and Brenner: computes a per-pixel response
        once per full frame and aggregates per region, avoiding redundant
        computation for overlapping pixels.

        For FFT: falls back to per-region evaluation (slow, intended only
        for offline comparison).

        Args:
            regions: 5D array (N, n_y, n_x, region_size, region_size).
                    Used only for shape information.
            frames:  Aligned frames (N, H, W).

        Returns:
            Best frame indices as a 3D array (avg_frames, n_y, n_x).
        """
        N, n_y, n_x, R, _ = regions.shape
        stride = R // 2
        
        if self.is_color:
            frames = self._analysis_channel(frames)

        if self.metric == 'laplacian':
            per_pixel = np.empty_like(frames, dtype=np.float32)
            for i in range(N):
                per_pixel[i] = cv2.Laplacian(frames[i], cv2.CV_32F)
            aggregate = lambda patch: patch.var(axis=(1, 2))

        elif self.metric == 'tenengrad':
            per_pixel = np.empty_like(frames, dtype=np.float32)
            for i in range(N):
                sx = cv2.Sobel(frames[i], cv2.CV_32F, 1, 0, ksize=3)
                sy = cv2.Sobel(frames[i], cv2.CV_32F, 0, 1, ksize=3)
                per_pixel[i] = np.sqrt(sx ** 2 + sy ** 2)
            aggregate = lambda patch: patch.mean(axis=(1, 2))

        elif self.metric == 'brenner':
            per_pixel = np.empty_like(frames, dtype=np.float32)
            for i in range(N):
                f = frames[i].astype(np.float32)
                d = np.zeros_like(f)
                d[:, 2:] += (f[:, 2:] - f[:, :-2]) ** 2
                d[2:, :] += (f[2:, :] - f[:-2, :]) ** 2
                per_pixel[i] = d
            aggregate = lambda patch: patch.sum(axis=(1, 2))

        elif self.metric == 'fft':
            # Slow fallback: evaluate per region
            quality_matrix = np.empty((N, n_y, n_x), dtype=np.float32)
            for i in range(N):
                for j in range(n_y):
                    for k in range(n_x):
                        y0, x0 = j * stride, k * stride
                        patch = frames[i, y0:y0+R, x0:x0+R]
                        quality_matrix[i, j, k] = fft_high_frequency(patch)
            ranked_indices = np.argsort(quality_matrix, axis=0)[::-1]
            return ranked_indices[:self.frame_avg, :, :]

        else:
            raise ValueError(f"Unsupported sharpness metric: {self.metric}")

        quality_matrix = np.empty((N, n_y, n_x), dtype=np.float32)
        for j in range(n_y):
            for k in range(n_x):
                y0, x0 = j * stride, k * stride
                patch = per_pixel[:, y0:y0+R, x0:x0+R]
                quality_matrix[:, j, k] = aggregate(patch)

        ranked_indices = np.argsort(quality_matrix, axis=0)[::-1]
        return ranked_indices[:self.frame_avg, :, :]

    def stack_images(self, frames: np.ndarray, best_indices: np.ndarray) -> np.ndarray:
        """
        Assemble the final image by averaging the best frames per overlapping region.

        For mono data (N, H, W), stacks directly. For color data (N, H, W, 3),
        stacks each channel separately using the same best_indices, ensuring
        all channels are built from identical frame selections (avoids color
        artifacts at detail edges).

        Args:
            frames:       Aligned frames (N, H, W) or (N, H, W, 3).
            best_indices: Best frame indices (avg_frames, n_y, n_x).

        Returns:
            Stacked image as uint16, (H_crop, W_crop) or (H_crop, W_crop, 3).
        """
        if not self.is_color:
            return self._stack_single(frames, best_indices)

        channels = [self._stack_single(frames[..., c], best_indices)
                    for c in range(3)]
        return np.stack(channels, axis=-1)


    def _stack_single(self, frames: np.ndarray, best_indices: np.ndarray) -> np.ndarray:
        """
        Stack a single-channel frame stack (N, H, W) using overlapping tiles
        with Hanning-weighted blending.

        Uses stride = region_size // 2 (50% overlap). The Hanning mask
        weights each region's contribution, peaking in the centre and
        falling to zero at the edges. Overlapping regions compensate each
        other's edge falloff, producing seamless transitions.

        The output is normalised by the accumulated mask weights to ensure
        correct brightness regardless of feathering strength.
        """
        R = self.region_size
        stride = R // 2
        n_y = best_indices.shape[1]
        n_x = best_indices.shape[2]

        H_crop = (n_y - 1) * stride + R
        W_crop = (n_x - 1) * stride + R

        output  = np.zeros((H_crop, W_crop), dtype=np.float32)
        weights = np.zeros((H_crop, W_crop), dtype=np.float32)

        flat     = np.ones((R, R))
        mask_1d  = np.hanning(R)
        gaussian = np.outer(mask_1d, mask_1d)
        mask     = (1 - self.feathering) * flat + self.feathering * gaussian

        for j in range(n_y):
            for k in range(n_x):
                y0 = j * stride
                x0 = k * stride
                best_frames = frames[best_indices[:, j, k], y0:y0+R, x0:x0+R]
                region = best_frames.mean(axis=0)

                output[y0:y0+R, x0:x0+R]  += region * mask
                weights[y0:y0+R, x0:x0+R] += mask

        weights = np.where(weights == 0, 1e-10, weights)
        return (output / weights).astype(np.uint16)

    def process(self) -> np.ndarray:
        """
        Run the full Lucky Imaging pipeline.

        Executes alignment, overlapping region splitting, quality ranking,
        and stacking in sequence.

        Returns:
            Stacked image as a 2D uint16 array.
        """
        aligned = self.align()
        regions = self.region_splitting(aligned)
        quality = self.rank_images(regions, aligned)
        return self.stack_images(aligned, quality)