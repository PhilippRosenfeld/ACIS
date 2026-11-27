"""
Compare image stacking across different frame counts from one saved raw sequence
(raw_*.npy + raw_*.json written by main.py with save_raw: true).

Subsets of N frames are drawn from the same sequence and stacked with the normal
ImageStacking pipeline, so seeing, airmass and focus are identical for every N.
Each stack is written as FITS and PNG, and the stacking runtime is recorded.
The sharpness / noise / runtime analysis is done separately by framecount_evaluate.py,
which reads the stacks produced here.

For each N the best 1 %, 3 % and 10 % of frames per region are stacked (at least 5
frames; configurable via --avg-fractions / --min-avg). Below ~500 frames all fractions
collapse to the 5-frame minimum, so those stacks are identical.

Usage (from the project folder, with the project venv):
    python scripts/framecount_comparison.py "E:\\Desktop\\Studium\\TUW\\BA\\FrameComp\\raw_20261113_203051.npy"
    python scripts/framecount_comparison.py <raw.npy> --counts 10 50 200 1000 3000 --repeats 3

Outputs (in framecomp_<name>/):
    stack_N<n>_avg<k>_r<rep>.fits   stacked result (FITS)
    images/stack_*.png              same stack as 16-bit PNG
    images/crop_N<n>_avg<k>.png     planet crop, identical scaling for all stacks
    comparison.png                  grid of all crops (rows = fraction, cols = N)
    results.csv                     n, rep, fraction, avg_frames, runtime
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root (script lives in scripts/)
from processing.debayer import debayer_sequence  # noqa: E402
from processing.imageStacking import ImageStacking  # noqa: E402


def pick_indices(total, n, mode, rng):
    if n >= total:
        return np.arange(total)
    if mode == 'first':
        return np.arange(n)
    if mode == 'spread':
        return np.unique(np.linspace(0, total - 1, n).round().astype(int))
    return np.sort(rng.choice(total, n, replace=False))  # random


def planet_bbox(result, margin=25):
    """Bounding box of the brightest object, for display cropping only (not a metric)."""
    g = (result[..., 1] if result.ndim == 3 else result).astype(np.float32)
    sm = ndi.gaussian_filter(g, 3)
    edge = np.concatenate([sm[:20].ravel(), sm[-20:].ravel(), sm[:, :20].ravel(), sm[:, -20:].ravel()])
    bg = np.median(edge)
    mask = sm > bg + 0.3 * (np.percentile(sm, 99.9) - bg)
    lab, nl = ndi.label(mask)
    if nl == 0:
        return 0, g.shape[0], 0, g.shape[1]
    sizes = ndi.sum(mask, lab, range(1, nl + 1))
    ys, xs = np.where(lab == 1 + int(np.argmax(sizes)))
    return (max(ys.min() - margin, 0), min(ys.max() + margin, g.shape[0]),
            max(xs.min() - margin, 0), min(xs.max() + margin, g.shape[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('raw', help='path to raw_*.npy')
    ap.add_argument('--counts', type=int, nargs='+', default=[10, 50, 200, 1000, 3000])
    ap.add_argument('--repeats', type=int, default=1,
                    help='repeats with a different random subset per N (random mode only)')
    ap.add_argument('--mode', choices=['random', 'first', 'spread'], default='random')
    ap.add_argument('--region-size', type=int, default=64)
    ap.add_argument('--avg-fractions', type=float, nargs='+', default=[0.01, 0.03, 0.10],
                    help='fractions of best frames per region, each is tested (0.01 = best 1 %%)')
    ap.add_argument('--min-avg', type=int, default=5, help='minimum number of averaged frames per region')
    ap.add_argument('--avg-frames', type=int, default=None,
                    help='optional: fixed count instead of fractions (overrides --avg-fractions/--min-avg)')
    ap.add_argument('--feathering', type=float, default=1.0)
    ap.add_argument('--metric', default='brenner', help='ranking metric used inside the stacker')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None, help='output folder (default: framecomp_<name> next to the npy)')
    a = ap.parse_args()

    raw_path = Path(a.raw)
    meta = json.loads(raw_path.with_suffix('.json').read_text())
    raw = np.load(raw_path, mmap_mode='r')
    total = raw.shape[0]
    out = Path(a.out) if a.out else raw_path.parent / f'framecomp_{raw_path.stem}'
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / 'images'
    img_dir.mkdir(exist_ok=True)
    print(f'{total} frames, {raw.shape[1]}x{raw.shape[2]}, exposure {meta["exposure_s"]} s, gain {meta["gain"]}')

    rng = np.random.default_rng(a.seed)
    if a.avg_frames is not None:
        variants = [('fix', None)]
    else:
        variants = [(f'{f * 100:g}%', f) for f in a.avg_fractions]
    labels = [v[0] for v in variants]
    rows, previews = [], {}
    for n in a.counts:
        if n > total:
            print(f'N={n} skipped (only {total} frames available)')
            continue
        reps = a.repeats if (a.mode == 'random' and n < total) else 1
        for r in range(reps):
            idx = pick_indices(total, n, a.mode, rng)
            frames = np.asarray(raw[idx])
            if meta['is_color']:
                frames = debayer_sequence(frames, meta['bayer_pattern'])
            cache = {}  # same averaged-frame count -> same result, do not recompute
            for label, frac in variants:
                avg = a.avg_frames if frac is None else max(a.min_avg, int(round(n * frac)))
                avg = min(avg, n)
                if avg not in cache:
                    t0 = time.perf_counter()
                    res = ImageStacking(images=frames, region_size=a.region_size, avg_frames=avg,
                                        feathering=a.feathering, metric=a.metric).process()
                    dt = time.perf_counter() - t0
                    cache[avg] = (res, dt)
                    data = np.moveaxis(res, -1, 0) if res.ndim == 3 else res
                    fname = f'stack_N{n}_avg{avg}_r{r}.fits'
                    fits.PrimaryHDU(data).writeto(out / fname, overwrite=True)
                    png16 = res[..., ::-1] if res.ndim == 3 else res  # RGB -> BGR for OpenCV
                    cv2.imwrite(str(img_dir / fname.replace('.fits', '.png')), np.ascontiguousarray(png16))
                res, dt = cache[avg]
                rows.append(dict(n=n, rep=r, fraction=label, avg_frames=avg, time_s=round(dt, 2)))
                print(f'N={n:5d}  rep={r}  {label:>4}  avg_frames={avg:4d}  runtime={dt:6.2f}s')
                if r == 0:
                    previews[(label, n)] = res
            del frames

    # merge into results.csv so separate runs (e.g. N=3000 alone, then the rest) accumulate.
    # key = (n, fraction, rep); a re-run of the same combination replaces its old row.
    fields = ['n', 'rep', 'fraction', 'avg_frames', 'time_s']
    merged = {}
    res_csv = out / 'results.csv'
    if res_csv.exists():
        with open(res_csv, newline='') as f:
            for r in csv.DictReader(f):
                merged[(int(r['n']), r['fraction'], int(r['rep']))] = {k: r[k] for k in fields}
    for r in rows:
        merged[(r['n'], r['fraction'], r['rep'])] = r
    with open(res_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key in sorted(merged, key=lambda k: (int(k[0]), str(k[1]), int(k[2]))):
            w.writerow(merged[key])

    # visual comparison: identical crop and scaling for every stack
    ns = sorted({k[1] for k in previews})
    y0, y1, x0, x1 = planet_bbox(previews[(labels[0], ns[-1])])
    vmax = max(float(np.percentile(p[y0:y1, x0:x1], 99.8)) for p in previews.values())
    for (label, n), res_ in previews.items():
        crop = np.clip(res_[y0:y1, x0:x1].astype(np.float32) / vmax, 0, 1)
        crop8 = (crop * 255).astype(np.uint8)
        crop8 = np.ascontiguousarray(crop8[..., ::-1]) if crop8.ndim == 3 else crop8
        avg_ = next(r_['avg_frames'] for r_ in rows if r_['n'] == n and r_['fraction'] == label)
        cv2.imwrite(str(img_dir / f'crop_N{n}_avg{avg_}.png'), crop8)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(labels), len(ns), figsize=(3.2 * len(ns), 3.5 * len(labels)), squeeze=False)
    for i, label in enumerate(labels):
        for j, n in enumerate(ns):
            ax = axs[i][j]
            ax.axis('off')
            if (label, n) not in previews:
                continue
            ax.imshow(np.clip(previews[(label, n)][y0:y1, x0:x1].astype(np.float32) / vmax, 0, 1))
            avg = next(r_['avg_frames'] for r_ in rows if r_['n'] == n and r_['fraction'] == label)
            ax.set_title(f'N = {n}, best {label} (= {avg})', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'comparison.png', dpi=200)
    print('Results written to', out)


if __name__ == '__main__':
    main()
