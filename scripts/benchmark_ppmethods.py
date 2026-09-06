"""
benchmark_postprocessing.py — Apply each post-processing method to
multiple reference images of different sizes and quantify their
effect, for use in a comparison table (denoising, sharpening,
stretching).

Metrics computed per (image, method) pair:
    - Background noise (std) in a signal-free region
    - Detail contrast (std) in a signal region (e.g. the planetary disk)
    - SNR improvement relative to the raw stacked input
    - Runtime (ms), averaged over several repeats
    - Saturated pixel count (for stretching methods)
"""

import time
import csv
import os
import numpy as np
from astropy.io import fits
from processing.postprocessing import PostProcessing


# ---------------------------------------------------------------
# Config — adjust to your data
# ---------------------------------------------------------------

REFERENCE_IMAGES = {
    'large':  r'E:\Desktop\Studium\TUW\BA\img\performance_31.7\captured_postcc20260731_022833.fits',   # 1920x1088
    'medium': r'E:\Desktop\Studium\TUW\BA\img\performance_31.7\captured_postcc20260731_023111.fits',   # 992x992
    'small':  r'E:\Desktop\Studium\TUW\BA\img\performance_31.7\captured_postcc20260731_023234.fits',   # 480x480
}

OUTPUT_CSV = 'pp_method_analysis.csv'
N_REPEATS = 20  # for stable runtime averaging

# Background region as FRACTIONS of image size (top-left corner),
# rather than fixed pixel coordinates, so it scales automatically
# across differently sized images. Adjust if your background isn't
# in the top-left corner.
BACKGROUND_FRACTION = (0.05, 0.20, 0.05, 0.20)  # (y0, y1, x0, x1) as fraction of H, W

SIGNAL_REGION_SIZE_FRACTION = 0.2  # signal patch = 20% of the shorter image dimension



def load_reference_image(path):
    with fits.open(path) as hdul:
        data = hdul[0].data
        img = np.moveaxis(data, 0, -1) if data.ndim == 3 else data
    return img


def to_gray(img):
    """Reduce to 2D for region statistics, using the green channel if
    color (matches the pipeline's own analysis-channel convention)."""
    return img[..., 1] if img.ndim == 3 else img


def get_background_region(shape):
    h, w = shape[0], shape[1]
    y0f, y1f, x0f, x1f = BACKGROUND_FRACTION
    return (int(y0f * h), int(y1f * h), int(x0f * w), int(x1f * w))


def find_signal_region(gray, margin_px=10):
    """
    Locate the signal region using the object's actual radial extent
    (same method as the focus-sweep object detection), rather than a
    fixed fraction of image size. This keeps the region confined to
    the object's interior, avoiding contamination from the
    object-background edge.
    """
    import cv2
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (15, 15), 0)
    cy, cx = np.unravel_index(np.argmax(blurred), blurred.shape)

    bg = np.median(blurred)
    bg_std = np.std(blurred)
    h, w = gray.shape
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)

    max_r = min(cy, cx, h - cy, w - cx)
    r_flat, img_flat = r.ravel(), blurred.ravel()
    valid = r_flat < max_r
    sums = np.bincount(r_flat[valid], weights=img_flat[valid], minlength=max_r)
    counts = np.bincount(r_flat[valid], minlength=max_r)
    counts[counts == 0] = 1
    radial_mean = sums / counts

    threshold = bg + 3 * bg_std
    above = np.where(radial_mean > threshold)[0]
    outer_radius = int(above.max()) if len(above) > 0 else 30

    # Use ~60% of the object's radius as the signal patch, safely
    # inside the disk rather than at its edge
    half = max(int(outer_radius * 0.6), 15)
    y0, y1 = max(0, cy - half), min(h, cy + half)
    x0, x1 = max(0, cx - half), min(w, cx + half)
    return (y0, y1, x0, x1)


def region_stats(img, region):
    y0, y1, x0, x1 = region
    patch = to_gray(img)[y0:y1, x0:x1].astype(np.float64)
    return {
        'mean': patch.mean(),
        'std': patch.std(),
        'min': patch.min(),
        'max': patch.max(),
    }


def count_saturated(img, max_val=65535, threshold=0.999):
    return int(np.sum(to_gray(img) >= max_val * threshold))


# ---------------------------------------------------------------
# Methods to benchmark
# ---------------------------------------------------------------

def build_methods(pp, cfg):
    return {
        'Raw (no PP)': lambda img: img,
        'Bilateral filter': lambda img: pp.apply_denoising(img, method='bilateral'),
        'NLM filter': lambda img: pp.apply_denoising(img, method='nlm'),
        'Unsharp masking': lambda img: pp.apply_unsharp_masking(
            img, strength=cfg['unsharp_masking']['strength'],
            blur_radius=cfg['unsharp_masking']['blur_radius']),
        'Laplacian pyramid': lambda img: pp.apply_laplacian_pyramid_sharpening(
            img, levels=cfg['laplacian_pyramid']['levels'],
            weights=cfg['laplacian_pyramid']['weights']),
        'Linear stretch': lambda img: pp.apply_lin_stretch(
            img, low_pct=cfg['histogram_stretching']['low_pct'],
            high_pct=cfg['histogram_stretching']['high_pct']),
        'Asinh stretch': lambda img: pp.apply_asinh_stretch(
            img, beta=cfg['histogram_stretching']['beta']),
        'Full pipeline (BLF+LPS+asinh)': lambda img: pp.process(img),
    }


# ---------------------------------------------------------------
# Per-image benchmark
# ---------------------------------------------------------------

def benchmark_image(image_label, path, cfg):
    img = load_reference_image(path)
    print(f"\n=== {image_label}: {path} ===")
    print(f"Shape: {img.shape}, dtype: {img.dtype}")

    gray = to_gray(img)
    background_region = get_background_region(gray.shape)
    signal_region = find_signal_region(gray)
    print(f"Background region: {background_region}")
    print(f"Signal region: {signal_region}")

    raw_bg = region_stats(img, background_region)
    raw_signal = region_stats(img, signal_region)
    print(f"Raw stats — background std: {raw_bg['std']:.2f}, "
          f"signal std: {raw_signal['std']:.2f}")

    pp = PostProcessing(cfg=cfg)
    methods = build_methods(pp, cfg)

    rows = []
    for name, fn in methods.items():
        times = []
        for _ in range(N_REPEATS):
            t0 = time.perf_counter()
            result = fn(img)
            times.append((time.perf_counter() - t0) * 1000)
        mean_time = np.mean(times)
        std_time = np.std(times)

        bg = region_stats(result, background_region)
        signal = region_stats(result, signal_region)
        saturated = count_saturated(result)

        row = {
            'image': image_label,
            'image_shape': f"{img.shape[0]}x{img.shape[1]}",
            'method': name,
            'runtime_ms_mean': round(mean_time, 2),
            'runtime_ms_std': round(std_time, 2),
            'background_std': round(bg['std'], 2),
            'signal_std': round(signal['std'], 2),
            'detail_contrast_ratio': round(signal['std'] / raw_signal['std'], 3),
            'noise_ratio': round(bg['std'] / raw_bg['std'], 3),
            'saturated_pixels': saturated,
        }
        rows.append(row)

        print(f"  {name:<32} runtime={mean_time:7.2f}ms  "
              f"bg_std={bg['std']:7.2f}  signal_std={signal['std']:8.2f}  "
              f"saturated={saturated}")

    return rows


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main():
    cfg = {
        'denoising': {'enabled': True, 'method': 'bilateral',
                     'bilateral_d': 5, 'bilateral_sigma_color': 0.05,
                     'bilateral_sigma_space': 5,
                     'nlm_h': 3, 'nlm_template_window': 7, 'nlm_search_window': 21},
        'unsharp_masking': {'enabled': False, 'strength': 0.5, 'blur_radius': 7},
        'laplacian_pyramid': {'enabled': True, 'levels': 4,
                              'weights': [0.8, 1.5, 2.0, 1.2]},
        'histogram_stretching': {'enabled': True, 'method': 'asinh',
                                 'low_pct': 2.0, 'high_pct': 99.9, 'beta': 10},
    }

    all_rows = []
    for label, path in REFERENCE_IMAGES.items():
        if not os.path.exists(path):
            print(f"WARNING: {path} not found, skipping '{label}'")
            continue
        all_rows.extend(benchmark_image(label, path, cfg))

    if not all_rows:
        raise RuntimeError("No images processed — check REFERENCE_IMAGES paths.")

    # ---------- CSV export ----------
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nResults written to {OUTPUT_CSV}")

    # ---------- LaTeX table export ----------
    export_latex_table(all_rows)


def export_latex_table(rows, path='pp_analysis_table.tex'):
    images = sorted(set(r['image'] for r in rows), key=lambda x: [r['image'] for r in rows].index(x))

    with open(path, 'w') as f:
        f.write(r"\begin{table}[H]" + "\n")
        f.write(r"    \centering" + "\n")
        f.write(r"    \caption{Comparison of post-processing methods "
                r"across images of different sizes.}" + "\n")
        f.write(r"    \label{tab:pp_method_analysis}" + "\n")
        f.write(r"    \small" + "\n")
        f.write(r"    \begin{tabular}{llrrrrr}" + "\n")
        f.write(r"        \toprule" + "\n")
        f.write(r"        Image & Method & Runtime (ms) & Background std & "
                r"Signal std & Detail ratio & Saturated px \\" + "\n")
        f.write(r"        \midrule" + "\n")

        for image_label in images:
            image_rows = [r for r in rows if r['image'] == image_label]
            shape = image_rows[0]['image_shape']
            f.write(f"        \\multicolumn{{7}}{{l}}{{\\textit{{{image_label} "
                    f"({shape})}}}} \\\\\n")
            for row in image_rows:
                f.write(f"        & {row['method']} & "
                        f"{row['runtime_ms_mean']:.2f} & "
                        f"{row['background_std']:.2f} & "
                        f"{row['signal_std']:.2f} & "
                        f"{row['detail_contrast_ratio']:.3f} & "
                        f"{row['saturated_pixels']} \\\\\n")
            f.write(r"        \midrule" + "\n")

        f.write(r"        \bottomrule" + "\n")
        f.write(r"    \end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")

    print(f"LaTeX table written to {path}")


if __name__ == '__main__':
    main()