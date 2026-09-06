"""
benchmark_postprocessing.py — Measure execution time of each
post-processing method on a fixed reference image.

Uses timeit for stable averaged measurements, independent of camera
or telescope hardware.
"""

import timeit
import numpy as np
from astropy.io import fits
from processing.postprocessing import PostProcessing

# --- Load a fixed representative stacked image ---
REFERENCE_FITS = r'D:\Measurements\Philipp\ACIS_test\captured_20260725_023037.fits'
N_REPEATS = 20

with fits.open(REFERENCE_FITS) as hdul:
    data = hdul[0].data
    # (3,H,W) -> (H,W,3) falls color
    img = np.moveaxis(data, 0, -1) if data.ndim == 3 else data

cfg = {
    'denoising': {'enabled': True, 'method': 'bilateral',
                 'bilateral_d': 5, 'bilateral_sigma_color': 0.05, 'bilateral_sigma_space': 5,
                 'nlm_h': 3, 'nlm_template_window': 7, 'nlm_search_window': 21},
    'unsharp_masking': {'enabled': True, 'strength': 0.5, 'blur_radius': 7},
    'laplacian_pyramid': {'enabled': True, 'levels': 4, 'weights': [0.8, 1.5, 2.0, 1.2]},
    'histogram_stretching': {'enabled': True, 'method': 'asinh', 'low_pct': 2.0, 'high_pct': 99.9, 'beta': 10},
}
pp = PostProcessing(cfg=cfg)

benchmarks = {
    'Bilateral filter':      lambda: pp.apply_denoising(img, method='bilateral'),
    'NLM filter':            lambda: pp.apply_denoising(img, method='nlm'),
    'Unsharp masking':       lambda: pp.apply_unsharp_masking(img, strength=0.5, blur_radius=7),
    'Laplacian pyramid':     lambda: pp.apply_laplacian_pyramid_sharpening(img, levels=4, weights=[0.8,1.5,2.0,1.2]),
    'Linear stretch':        lambda: pp.apply_lin_stretch(img, low_pct=2.0, high_pct=99.9),
    'Asinh stretch':         lambda: pp.apply_asinh_stretch(img, beta=10),
    'Full pipeline (BLF+LPS+asinh)': lambda: pp.process(img),
}

print(f"Image shape: {img.shape}, dtype: {img.dtype}")
print(f"Averaging over {N_REPEATS} repeats\n")
print(f"{'Method':<35} {'Mean (ms)':>12} {'Std (ms)':>12}")
print("-" * 60)

results = {}
for name, func in benchmarks.items():
    times = timeit.repeat(func, repeat=N_REPEATS, number=1)
    times_ms = np.array(times) * 1000
    results[name] = (times_ms.mean(), times_ms.std())
    print(f"{name:<35} {times_ms.mean():>12.2f} {times_ms.std():>12.2f}")

# CSV export für die Thesis-Tabelle
import csv
with open('graphics/pp_benchmark.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['method', 'mean_ms', 'std_ms'])
    for name, (mean, std) in results.items():
        writer.writerow([name, f'{mean:.2f}', f'{std:.2f}'])