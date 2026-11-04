"""
Re-evaluate sharpness metrics on cropped ROIs of a focus sweep.
"""

import glob
import re
import os
import numpy as np
import cv2
from astropy.io import fits
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------
# Okabe & Ito colorblind-safe palette
# ---------------------------------------------------------------
OKABE_ITO = {
    'orange':      '#E69F00',
    'sky_blue':    '#56B4E9',
    'green':       '#009E73',
    'yellow':      '#F0E442',
    'blue':        '#0072B2',
    'vermillion':  '#D55E00',
    'purple':      '#CC79A7',
    'black':       '#000000',
}

METRIC_COLORS = {
    'laplacian': OKABE_ITO['vermillion'],
    'tenengrad': OKABE_ITO['blue'],
    'brenner':   OKABE_ITO['green'],
    'fft':       OKABE_ITO['orange'],
}

CROP_SIZE_COLORS = {
    2000: OKABE_ITO['blue'],
    1000: OKABE_ITO['vermillion'],
    500:  OKABE_ITO['green'],
}


# ---------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------

def laplacian_variance(img):
    lap = cv2.Laplacian(img.astype(np.float32), cv2.CV_32F)
    return float(lap.var())

def tenengrad(img):
    gx = cv2.Sobel(img.astype(np.float64), cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(img.astype(np.float64), cv2.CV_64F, 0, 1)
    return float((gx**2 + gy**2).sum())

def brenner(img):
    f = img.astype(np.float32)
    d = np.zeros_like(f)
    d[:, 2:] += (f[:, 2:] - f[:, :-2])**2
    d[2:, :] += (f[2:, :] - f[:-2, :])**2
    return float(d.sum())

def fft_high_freq_fraction(img, cutoff_fraction=0.7):
    """
    Returns the INVERTED high-frequency fraction (1 - fraction), so
    that, consistent with the other three metrics, higher values
    indicate better focus (peak at the optimum rather than a minimum).
    """
    img = img.astype(np.float64)
    F = np.fft.fftshift(np.fft.fft2(img))
    power = np.abs(F)**2
    h, w = img.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_max = np.sqrt(cy**2 + cx**2)
    high_mask = r > (cutoff_fraction * r_max)
    fraction = float(power[high_mask].sum() / power.sum())
    return 1.0 - fraction

METRICS = {
    'laplacian': laplacian_variance,
    'tenengrad': tenengrad,
    'brenner':   brenner,
    'fft':       fft_high_freq_fraction,
}

METRIC_LABELS = {
    'laplacian': 'Variance of Laplacian',
    'tenengrad': 'Tenengrad',
    'brenner':   'Brenner Gradient',
    'fft':       'FFT (inverted high-freq. fraction)',
}


# ---------------------------------------------------------------
# Robust object extent via radial profile
# ---------------------------------------------------------------

def find_center(img, blur_ksize=15):
    blurred = cv2.GaussianBlur(img.astype(np.float32), (blur_ksize, blur_ksize), 0)
    cy, cx = np.unravel_index(np.argmax(blurred), blurred.shape)
    return int(cy), int(cx)


def get_object_outer_radius(img, center, sigma_threshold=3, blur_ksize=15):
    blurred = cv2.GaussianBlur(img.astype(np.float32), (blur_ksize, blur_ksize), 0)
    bg = np.median(blurred)
    bg_std = np.std(blurred)

    h, w = img.shape
    cy, cx = center
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)

    max_r = min(cy, cx, h - cy, w - cx)
    if max_r <= 0:
        return 0

    r_flat = r.ravel()
    img_flat = blurred.ravel()
    valid = r_flat < max_r
    r_valid = r_flat[valid]
    img_valid = img_flat[valid]

    sums = np.bincount(r_valid, weights=img_valid, minlength=max_r)
    counts = np.bincount(r_valid, minlength=max_r)
    counts[counts == 0] = 1
    radial_mean = sums / counts

    threshold = bg + sigma_threshold * bg_std
    above = np.where(radial_mean > threshold)[0]
    return int(above.max()) if len(above) > 0 else 0


def object_fits_in_crop(radius, crop_size, margin_px=20):
    return (radius + margin_px) <= (crop_size / 2)


def crop_center(img, center, size):
    cy, cx = center
    half = size // 2
    y0, y1 = max(0, cy - half), cy + half
    x0, x1 = max(0, cx - half), cx + half
    return img[y0:y1, x0:x1]


# ---------------------------------------------------------------
# Sweep loading
# ---------------------------------------------------------------

def load_sweep(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")

    sweep = {}
    for f in files:
        with fits.open(f) as hdul:
            data = hdul[0].data
            hdr = hdul[0].header
            pos = hdr.get('FOCUSPOS')
            if pos is None:
                m = re.search(r'pos(\d+)', f)
                if not m:
                    print(f"WARNING: no FOCUSPOS found for {f}, skipping")
                    continue
                pos = int(m.group(1))
            sweep.setdefault(pos, []).append(data)
    return sweep


def determine_safe_center_and_check(sweep, crop_sizes):
    max_radius = -1
    center = None
    per_frame_radius = {}

    for pos, frames in sweep.items():
        c = find_center(frames[0])
        r = get_object_outer_radius(frames[0], c)
        per_frame_radius[pos] = (c, r)
        if r > max_radius:
            max_radius = r
            center = c

    print(f"Largest object radius in sweep: {max_radius}px (used to fix crop center: {center})")

    fits_check = {size: object_fits_in_crop(max_radius, size) for size in crop_sizes}
    return center, fits_check, per_frame_radius


# ---------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------

def evaluate_sweep(pattern, crop_sizes=(2000, 1000, 500)):
    sweep = load_sweep(pattern)
    positions = sorted(sweep.keys())

    center, fits_check, per_frame_radius = determine_safe_center_and_check(sweep, crop_sizes)
    for size, ok in fits_check.items():
        status = "OK" if ok else "WARNING: may clip worst-case frame"
        print(f"  Crop {size}x{size}: {status}")

    rows = []
    for pos in positions:
        frames = sweep[pos]
        _, obj_radius = per_frame_radius[pos]

        for size in crop_sizes:
            metric_vals = {name: [] for name in METRICS}

            for frame in frames:
                if size >= min(frame.shape):
                    crop = frame
                else:
                    crop = crop_center(frame, center, size)

                for name, func in METRICS.items():
                    metric_vals[name].append(func(crop))

            clipped = not object_fits_in_crop(obj_radius, size)

            row = {
                'focus_pos': pos, 'crop_size': size,
                'object_radius_px': obj_radius,
                'clipped': clipped, 'n_frames': len(frames),
            }
            for name in METRICS:
                row[f'{name}_mean'] = np.mean(metric_vals[name])
                row[f'{name}_std'] = np.std(metric_vals[name])
            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Plotting — no titles (added manually in LaTeX)
# ---------------------------------------------------------------

def plot_comparison(df, metric_name, save_path=None):
    """Per-metric plot across crop sizes. No title — added in LaTeX."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for size in sorted(df['crop_size'].unique()):
        sub = df[df['crop_size'] == size].sort_values('focus_pos')
        vals = sub[f'{metric_name}_mean'].values
        vals_norm = (vals - vals.min()) / (vals.max() - vals.min() + 1e-12)
        color = CROP_SIZE_COLORS.get(size, OKABE_ITO['black'])
        ax.plot(sub['focus_pos'], vals_norm, marker='o', color=color,
                label=f'{size}x{size}')

        clipped = sub[sub['clipped']]
        if len(clipped) > 0:
            vals_c = (clipped[f'{metric_name}_mean'].values - vals.min()) / (vals.max() - vals.min() + 1e-12)
            ax.scatter(clipped['focus_pos'], vals_c, color=OKABE_ITO['vermillion'],
                       marker='x', s=100, zorder=5)

    ax.set_xlabel('Focuser position (µm)')
    ax.set_ylabel(f'{METRIC_LABELS[metric_name]} (normalized)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def plot_all_metrics(df, crop_size=2000, save_path=None):
    """All four metrics overlaid, normalized. No title — added in LaTeX."""
    sub = df[df['crop_size'] == crop_size].sort_values('focus_pos')

    fig, ax = plt.subplots(figsize=(9, 5))

    for metric in METRICS:
        vals = sub[f'{metric}_mean'].values
        vals_norm = (vals - vals.min()) / (vals.max() - vals.min() + 1e-12)
        ax.plot(sub['focus_pos'], vals_norm, marker='o',
                color=METRIC_COLORS[metric], label=METRIC_LABELS[metric])

    ax.set_xlabel('Focuser position (µm)')
    ax.set_ylabel('Sharpness metric (normalized)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


# ---------------------------------------------------------------
# LaTeX table export
# ---------------------------------------------------------------

def export_latex_table(df, path='graphics/metric_table.tex'):
    with open(path, 'w') as f:
        f.write(r"\begin{table}[H]" + "\n")
        f.write(r"    \centering" + "\n")
        f.write(r"    \caption{Sharpness metric values across the focus sweep.}" + "\n")
        f.write(r"    \label{tab:metric_crop_comparison}" + "\n")
        f.write(r"    \begin{tabular}{r|cccc}" + "\n")
        f.write(r"        \toprule" + "\n")
        f.write(r"        Focus pos. & Laplacian & Tenengrad & Brenner & FFT \\" + "\n")
        f.write(r"        \midrule" + "\n")

        for size in sorted(df['crop_size'].unique()):
            f.write(r"        \multicolumn{5}{l}{\textit{Crop "
                    + f"${size}\\times{size}$" + r"}} \\" + "\n")
            sub = df[df['crop_size'] == size].sort_values('focus_pos')
            for _, row in sub.iterrows():
                f.write(f"        {int(row['focus_pos'])} & "
                        f"{row['laplacian_mean']:.3e} & "
                        f"{row['tenengrad_mean']:.3e} & "
                        f"{row['brenner_mean']:.3e} & "
                        f"{row['fft_mean']:.4f} \\\\\n")
            f.write(r"        \midrule" + "\n")

        f.write(r"        \bottomrule" + "\n")
        f.write(r"    \end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")

    print(f"LaTeX table written to {path}")


if __name__ == '__main__':
    PATTERN = 'E:/Desktop/Studium/TUW/BA/img/metric_test_31.7/pos*_frame*.fits'  # anpassen

    os.makedirs('graphics', exist_ok=True)

    df = pd.read_csv('metric_crop_comparison.csv')
    # df = evaluate_sweep(PATTERN, crop_sizes=(2000, 1000, 500))
    # df.to_csv('metric_crop_comparison.csv', index=False)

    print("\n=== Summary ===")
    print(df[['focus_pos', 'crop_size', 'object_radius_px', 'clipped']].to_string(index=False))

    for metric in METRICS:
        plot_comparison(df, metric, save_path=f'graphics/{metric}_crop_comparison.pdf')

    for size in df['crop_size'].unique():
        plot_all_metrics(df, crop_size=size, save_path=f'graphics/all_metrics_{size}.pdf')

    export_latex_table(df)

    n_clipped = df['clipped'].sum()
    if n_clipped > 0:
        print(f"\nWARNING: {n_clipped} rows flagged as potentially clipped.")
    else:
        print("\nNo clipping detected for any crop size.")