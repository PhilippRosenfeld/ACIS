import numpy as np
import scipy.ndimage as ndi
from skimage.registration import phase_cross_correlation
from utils.metrics import laplacian_variance, tenengrad
import cv2


class ImageStacking:
    """
    Implements a regional Lucky Imaging pipeline.

    Frames are aligned to a common reference, divided into fixed-size regions,
    and the sharpest frames per region are selected and averaged. Optional
    Hanning-window feathering suppresses seam artifacts at region boundaries.
    """
    def __init__(self, 
                 images: np.ndarray, 
                 region_size: int = 128, 
                 avg_frames: int = 3, 
                 feathering: float = 1, 
                 metric = 'laplacian'):
        """
        Initialize the ImageStacking processor.
        Args:
            images:        Captured frames as a 3D array (N, H, W).
            region_size:   Size of square regions for quality ranking
                           (default: 128 pixels).
            avg_frames:    Number of top frames to average per region
                           (default: 3).
            feathering:    Blend factor for feathering mask to suppress
                           seams (0 = none, 1 = full Gaussian, default: 1).
            metric:        Sharpness metric to use ('laplacian' or 'tenengrad'). Defaults to 'laplacian'.
        """
            
        self.images = images
        self.region_size = region_size
        self.frame_avg = avg_frames
        self.feathering = feathering #0 means no feathering, 1 means full feathering, values in between are a blend of the two
        self.metric = metric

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
        sharpness = [self.__measure_quality(frame) for frame in self.images]
        ref_idx = np.argmax(sharpness)
        
        H, W = self.images[0].shape
        y0, y1 = H // 4, 3 * H // 4
        x0, x1 = W // 4, 3 * W // 4
        ref_patch = self.images[ref_idx][y0:y1, x0:x1]
        
        for i in range(len(self.images)):
            if i == ref_idx:
                continue
            frame_patch = self.images[i][y0:y1, x0:x1]
            offset, _, _ = phase_cross_correlation(ref_patch, frame_patch)
            self.images[i] = ndi.shift(self.images[i], shift=offset, order=1) #uses order=1 to use linear, not cubic interpolation for performance reasons
        
        return self.images
    
    def region_splitting(self, frames: np.ndarray) -> np.ndarray:
        """
        Divide frames into non-overlapping square regions.

        The image is cropped to the largest dimensions evenly divisible by
        region_size. Remaining border pixels are discarded.

        Args:
            frames: Aligned frames (N, H, W).

        Returns:
            Regions as a 5D array (N, n_y, n_x, region_size, region_size),
            where n_y and n_x are the number of regions along each axis.
        """
        N, H, W = frames.shape
        
        H_crop = (H // self.region_size) * self.region_size
        W_crop = (W // self.region_size) * self.region_size
        frames_cropped = frames[:, :H_crop, :W_crop]
        
        n_y = H_crop // self.region_size
        n_x = W_crop // self.region_size
        
        regions = frames_cropped.reshape(N, n_y, self.region_size, n_x, self.region_size)
        regions = regions.transpose(0, 1, 3, 2, 4)
        
        return regions
    
    def __measure_quality(self, frame: np.ndarray) -> float:
        """
        Measure the sharpness of a single frame or region.

        Args:
            frame: 2D numpy array (region_size, region_size) or full frame.

        Returns:
            Sharpness metric value. Higher is sharper.
        """
        if self.metric == 'laplacian':
            return laplacian_variance(frame)
        elif self.metric == 'tenengrad':
            return tenengrad(frame)
        else:
            raise ValueError(f"Unsupported sharpness metric: {self.metric}")
        
    def rank_images(self, regions: np.ndarray) -> np.ndarray:
        """
        Rank frames by sharpness for each region and return the best frame indices.

        Vectorized implementation: computes the Laplacian once per full frame,
        then computes the variance per region. The indices of the top avg_frames
        frames are returned.

        Args:
            regions: 5D array (N, n_y, n_x, region_size, region_size).

        Returns:
            Best frame indices as a 3D array (avg_frames, n_y, n_x).
            Entry [f, j, k] is the frame index of the f-th best frame
            for region (j, k).
        """
        
        N, n_y, n_x, R, _ = regions.shape

        frames_flat = regions.transpose(0, 1, 3, 2, 4).reshape(N, n_y * R, n_x * R)

        laplacian = np.empty_like(frames_flat, dtype=np.float64)
        for i in range(N):
            laplacian[i] = cv2.Laplacian(frames_flat[i], cv2.CV_64F)

        lap_regions = laplacian.reshape(N, n_y, R, n_x, R).transpose(0, 1, 3, 2, 4)

        quality_matrix = lap_regions.var(axis=(3, 4))

        ranked_indices = np.argsort(quality_matrix, axis=0)[::-1]
        return ranked_indices[:self.frame_avg, :, :]

    def stack_images(self, frames: np.ndarray, best_indices: np.ndarray) -> np.ndarray:
        """
        Assemble the final image by averaging the best frames per region.

        Each region is filled with the mean of its top avg_frames frames.
        A blending mask controlled by feathering_strength weights each region's
        contribution, suppressing seam artifacts at boundaries.

        The output is normalised by the accumulated mask weights to ensure
        correct brightness regardless of feathering strength.

        Args:
            frames:       Aligned frames (N, H, W).
            best_indices: Best frame indices (avg_frames, n_y, n_x)
                          as returned by rank_images.

        Returns:
            Stacked image as a 2D uint16 array (H_crop, W_crop).
        """
        H_crop = best_indices.shape[1] * self.region_size
        W_crop = best_indices.shape[2] * self.region_size
        output  = np.zeros((H_crop, W_crop), dtype=np.float32)
        weights = np.zeros((H_crop, W_crop), dtype=np.float32)

        # Mask for feathering: blend between flat and Gaussian to avoid seams
        flat     = np.ones((self.region_size, self.region_size))
        mask_1d  = np.hanning(self.region_size)
        gaussian = np.outer(mask_1d, mask_1d)
        mask     = (1 - self.feathering) * flat + self.feathering * gaussian

        for j in range(best_indices.shape[1]):
            for k in range(best_indices.shape[2]):
                best_frames = frames[
                    best_indices[:, j, k],
                    j * self.region_size:(j + 1) * self.region_size,
                    k * self.region_size:(k + 1) * self.region_size
                ]
                region = best_frames.mean(axis=0)

                y0, y1 = j * self.region_size, (j + 1) * self.region_size
                x0, x1 = k * self.region_size, (k + 1) * self.region_size

                output[y0:y1, x0:x1]  += region * mask
                weights[y0:y1, x0:x1] += mask

        weights = np.where(weights == 0, 1e-10, weights)
        return (output / weights).astype(np.uint16)
    
    
    def process(self) -> np.ndarray:
        """
        Run the full Lucky Imaging pipeline.

        Executes alignment, region splitting, quality ranking, and stacking
        in sequence. Returns the final stacked image.

        Returns:
            Stacked image as a 2D uint16 array.
        """
        aligned = self.align()
        regions = self.region_splitting(aligned)
        quality = self.rank_images(regions)
        return self.stack_images(aligned, quality)