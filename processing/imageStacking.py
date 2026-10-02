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
        self.is_color = (images.ndim == 4)
        
    def _analysis_channel(self, frames):
        """Green channel for color data, identity for mono"""
        return frames[...,1] if self.is_color else frames

    @staticmethod
    def _locate_object(frame: np.ndarray):
        """
        Locate the brightest extended object in a frame.

        The frame is smoothed to suppress hot pixels and noise, thresholded
        at background + 5 sigma (robust median/MAD estimate), and the
        connected component with the highest integrated flux is selected.

        Args:
            frame: 2D numpy array.

        Returns:
            (centroid_y, centroid_x, height, width) of the object, or None
            if no object stands out from the background.
        """
        smooth = ndi.gaussian_filter(frame.astype(np.float32), sigma=2)
        bg = np.median(smooth)
        noise = 1.4826 * np.median(np.abs(smooth - bg))
        mask = smooth > bg + 5 * max(noise, 1e-6)

        labels, n = ndi.label(mask)
        if n == 0:
            return None
        flux = ndi.sum(smooth - bg, labels, index=np.arange(1, n + 1))
        label = int(np.argmax(flux)) + 1

        obj = labels == label
        cy, cx = ndi.center_of_mass(np.where(obj, smooth - bg, 0))
        sl = ndi.find_objects(obj.astype(np.int32))[0]
        return cy, cx, sl[0].stop - sl[0].start, sl[1].stop - sl[1].start

    @staticmethod
    def _roi_origin(center: float, size: int, limit: int) -> int:
        """Top-left coordinate of a ROI of given size centred on center, clamped to the frame."""
        return int(np.clip(round(center) - size // 2, 0, limit - size))

    def align(self) -> np.ndarray:
        """
        Align all frames to the sharpest frame on the target object.

        The sharpest frame is selected as reference. Alignment is done in
        two stages so that moving targets (e.g. satellites) that drift
        through the field despite tracking are registered correctly:

        1. Coarse: the object centroid is located in every frame.
        2. Fine: sub-pixel phase cross-correlation on a ROI around the
           object (not a fixed image patch), so the shift is driven by the
           object and not by static sensor noise or hot pixels.

        If no object is detected, falls back to the central 50% patch.

        Returns:
            Aligned frames as a 3D array (N, H, W).
        """
        analysis = self._analysis_channel(self.images)
        sharpness = [self.__measure_quality(frame) for frame in analysis]
        ref_idx = np.argmax(sharpness)

        H, W = analysis[0].shape
        ref_obj = self._locate_object(analysis[ref_idx])

        if ref_obj is None:
            ref_cy, ref_cx = H / 2, W / 2
            roi_h, roi_w = H // 2, W // 2
        else:
            ref_cy, ref_cx, obj_h, obj_w = ref_obj
            # object plus margin for residual motion, at least 64 px
            roi_h = min(H, max(64, 2 * obj_h))
            roi_w = min(W, max(64, 2 * obj_w))

        ry = self._roi_origin(ref_cy, roi_h, H)
        rx = self._roi_origin(ref_cx, roi_w, W)
        window = np.outer(np.hanning(roi_h), np.hanning(roi_w))
        ref_roi = analysis[ref_idx][ry:ry+roi_h, rx:rx+roi_w] * window

        for i in range(len(self.images)):
            if i == ref_idx:
                continue

            obj = self._locate_object(analysis[i]) if ref_obj is not None else None
            cy, cx = (obj[0], obj[1]) if obj is not None else (ref_cy, ref_cx)
            fy = self._roi_origin(cy, roi_h, H)
            fx = self._roi_origin(cx, roi_w, W)

            roi = analysis[i][fy:fy+roi_h, fx:fx+roi_w] * window
            residual, _, _ = phase_cross_correlation(ref_roi, roi,
                                                     upsample_factor=10,
                                                     normalization=None)
            offset = (ry - fy + residual[0], rx - fx + residual[1])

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
        analysis = self._analysis_channel(aligned)
        regions = self.region_splitting(analysis)
        quality = self.rank_images(regions, analysis)
        return self.stack_images(aligned, quality)