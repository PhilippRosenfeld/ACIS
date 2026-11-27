"""
Evaluate the stacks produced by framecount_comparison.py (no re-stacking).

Computes the three quantities needed for the frame-count comparison:
  sharpness   Image sharpness from one of the pipeline's own focus metrics (--metric,
              default 'brenner'; also 'tenengrad', 'laplacian', 'fft'). Measured on a
              fixed window around the planet and normalised by level**2 (brightness
              independent). Larger = sharper. Note: Brenner/Tenengrad/Laplacian also
              respond to noise; for a bright target this contribution is negligible,
              but read the sharpness together with the noise column.
  noise       Background pixel noise (ADU) far outside the planet: robust spread (MAD)
              of the high-pass filtered image, corrected to white-noise sigma. Gradients
              and halo do not enter, and there is no integer stepping as with the MAD of
              the raw values.
  runtime     Stacking time (s), taken from results.csv (ImageStacking.process()).

Diagnostic columns kept in evaluation.csv (not plotted): level (core brightness minus
background; should be similar for all stacks) and snr (level / noise).

Usage (from the project folder, with the project venv):
    python scripts/framecount_evaluate.py "E:\\Desktop\\Studium\\TUW\\BA\\FrameComp\\framecomp_raw_20261113_203051"

Reads stack_N*_avg*_r*.fits and, if present, results.csv (for the frame-selection labels
and the runtime). Writes evaluation.csv, evaluation_summary.csv, evaluation_summary.tex
and evaluation.png.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root (script lives in scripts/)
from utils.metrics import brenner, tenengrad, laplacian_variance, fft_high_frequency  # noqa: E402

METRICS = {'brenner': brenner, 'tenengrad': tenengrad, 'laplacian': laplacian_variance, 'fft': fft_high_frequency}
SHARP_FN = brenner  # set in main() from --metric

# Okabe & Ito colour-blind-safe palette (same as the other thesis figures)
OKABE_ITO = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#F0E442', '#000000']

PAT = re.compile(r'stack_N(\d+)_avg(\d+)_r(\d+)\.fits$')


def load_green(path):
    with fits.open(path) as h:
        d = np.asarray(h[0].data, dtype=np.float32)
    return d[1] if d.ndim == 3 else d


def planet_mask(g, frac=0.2):
    """Mask of the brightest connected object (frac * peak above background)."""
    sm = ndi.gaussian_filter(g, 3)
    edge = np.concatenate([sm[:20].ravel(), sm[-20:].ravel(), sm[:, :20].ravel(), sm[:, -20:].ravel()])
    bg = np.median(edge)
    peak = np.percentile(sm, 99.9)
    mask = sm > bg + frac * (peak - bg)
    lab, nl = ndi.label(mask)
    if nl == 0:
        raise RuntimeError('No planet found.')
    sizes = ndi.sum(mask, lab, range(1, nl + 1))
    return ndi.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))


def stack_center(g):
    cy, cx = ndi.center_of_mass(planet_mask(g))
    return cy, cx


def common_geometry(files):
    """Aligned mean of all stacks -> reference centre and area-equivalent radius."""
    centers = [stack_center(load_green(f)) for f in files]
    cy0 = float(np.median([c[0] for c in centers]))
    cx0 = float(np.median([c[1] for c in centers]))
    radius = float(np.sqrt(planet_mask(load_green(files[0])).sum() / np.pi))
    # refine radius from the aligned mean (more robust than a single stack)
    acc = None
    for f, (cy, cx) in zip(files, centers):
        g = ndi.shift(load_green(f), (cy0 - cy, cx0 - cx), order=1, mode='nearest')
        acc = g if acc is None else acc + g
    radius = float(np.sqrt(planet_mask(acc / len(files)).sum() / np.pi))
    return cy0, cx0, radius


def highpass_correction(sigma=3.0):
    """Factor: std of (n - G*n) relative to sigma for white noise."""
    delta = np.zeros((41, 41), np.float64)
    delta[20, 20] = 1.0
    k = ndi.gaussian_filter(delta, sigma)
    return float(np.sqrt(1 - 2 * k[20, 20] + (k ** 2).sum()))


HP_CORR = highpass_correction(3.0)


def evaluate_stack(g, geom):
    cy0, cx0, R = geom
    H, W = g.shape
    yy, xx = np.indices(g.shape)
    cy, cx = stack_center(g)                      # this stack's planet centre
    d = np.hypot(yy - cy, xx - cx)
    far = d > 2.5 * R
    if far.sum() < 5000:
        far = d > 2.0 * R
    bg = float(np.median(g[far]))
    # background noise: high-pass, robust spread, corrected to white-noise sigma
    hp = g - ndi.gaussian_filter(g, 3.0)
    vals = hp[far]
    noise = 1.4826 * float(np.median(np.abs(vals - np.median(vals)))) / HP_CORR
    # core brightness (diagnostic)
    level = float(np.mean(g[d < 0.5 * R]) - bg)
    # sharpness with the chosen pipeline metric, on a fixed window around the planet.
    # Same window size for every stack -> comparable. Normalised by level**2 (brightness independent).
    hs = int(1.3 * R)
    y0, y1 = max(int(cy) - hs, 0), min(int(cy) + hs, H)
    x0, x1 = max(int(cx) - hs, 0), min(int(cx) + hs, W)
    crop = (g[y0:y1, x0:x1] - bg).astype(np.float64)
    sv = float(SHARP_FN(crop))
    # fft already returns a 0..1 value; the others scale with brightness**2, hence the normalisation
    sharpness = sv if SHARP_FN is fft_high_frequency else (sv / (level ** 2) if level > 0 else np.nan)
    return dict(sharpness=sharpness, noise=noise, level=level,
                snr=level / noise if noise > 0 else np.nan, center_y=cy, center_x=cx, bg=bg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='output folder of framecount_comparison.py (framecomp_...)')
    ap.add_argument('--metric', default='brenner', choices=['brenner', 'tenengrad', 'laplacian', 'fft'],
                    help='sharpness metric (default: brenner, as used by the pipeline)')
    a = ap.parse_args()

    global SHARP_FN
    SHARP_FN = METRICS[a.metric]
    folder = Path(a.folder)
    files = sorted(f for f in folder.glob('stack_N*_avg*_r*.fits') if PAT.search(f.name))
    if not files:
        raise SystemExit(f'No stack_N*_avg*_r*.fits in {folder}')
    print(f'{len(files)} stacks found')
    geom = common_geometry(files)
    print(f'Reference: centre=({geom[1]:.1f}, {geom[0]:.1f}) px, area-equivalent radius ~ {geom[2]:.0f} px')

    # frame-selection labels and runtime from results.csv, if present
    labels, times = {}, {}
    rc = folder / 'results.csv'
    if rc.exists():
        with open(rc, newline='') as f:
            for r in csv.DictReader(f):
                key = (int(r['n']), int(r['avg_frames']), int(r['rep']))
                labels.setdefault(key, []).append(r['fraction'])
                times[key] = float(r['time_s'])

    results = []
    for f in files:
        n, avg, rep = map(int, PAT.search(f.name).groups())
        m = evaluate_stack(load_green(f), geom)
        # fall back to the fraction derived from avg/N when results.csv has no row for this stack
        # (e.g. a stack produced before results.csv accumulated across runs)
        for lab in labels.get((n, avg, rep), [f'{avg / n * 100:g}%']):
            results.append(dict(n=n, rep=rep, fraction=lab, avg_frames=avg,
                                time_s=times.get((n, avg, rep), ''),
                                **{k: float(v) for k, v in m.items()}))
        print(f.name, {k: round(m[k], 4) for k in ('sharpness', 'noise', 'level')})

    results.sort(key=lambda r: (r['n'], r['fraction'], r['rep']))
    with open(folder / 'evaluation.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    # summary: mean and std over the repeats
    keys = ['sharpness', 'noise', 'snr', 'level']
    ns = sorted({r['n'] for r in results})
    labs = sorted({r['fraction'] for r in results},
                  key=lambda s: float(s.rstrip('%')) if s.rstrip('%').replace('.', '').isdigit() else 1e9)
    summ = []
    for n in ns:
        for lab in labs:
            grp = [r for r in results if r['n'] == n and r['fraction'] == lab]
            if not grp:
                continue
            d = dict(n=n, fraction=lab, avg_frames=grp[0]['avg_frames'], repeats=len(grp))
            for k in keys:
                v = np.array([g_[k] for g_ in grp], float)
                d[k + '_mean'] = float(np.nanmean(v))
                d[k + '_std'] = float(np.nanstd(v)) if len(v) > 1 else 0.0
            tv = [float(g_['time_s']) for g_ in grp if str(g_['time_s']) not in ('', 'None')]
            d['time_s_mean'] = float(np.mean(tv)) if tv else float('nan')
            summ.append(d)
    with open(folder / 'evaluation_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)

    # thesis table: sharpness, noise, runtime only
    with open(folder / 'evaluation_summary.tex', 'w', encoding='utf-8') as f:
        f.write('\\begin{tabular}{rrrrr}\n\\toprule\n')
        f.write(f'$N$ & Frames/region & Sharpness ({a.metric}) & Noise (ADU) & Runtime (s) \\\\\n\\midrule\n')
        for d in summ:
            f.write(f"{d['n']} & {d['avg_frames']} & {d['sharpness_mean']:.3g} & "
                    f"{d['noise_mean']:.2f} & {d['time_s_mean']:.1f} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    panels = [('sharpness', f'Sharpness ({a.metric})', 'Sharpness (higher = sharper)'),
              ('noise', 'Background noise', 'Noise $\\sigma$ (ADU)'),
              ('time_s', 'Stacking runtime', 'Runtime (s)')]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, (key, title, ylab) in zip(axs, panels):
        for ci, lab in enumerate(labs):
            col = OKABE_ITO[ci % len(OKABE_ITO)]
            xs, ms = [], []
            for n in ns:
                ys = [float(r[key]) for r in results if r['n'] == n and r['fraction'] == lab
                      and str(r[key]) not in ('', 'None')]
                if not ys:
                    continue
                ax.plot([n] * len(ys), ys, 'o', color=col, alpha=.55, markersize=5)
                xs.append(n); ms.append(np.nanmean(ys))
            ax.plot(xs, ms, '-', color=col, label=f'best {lab}')
        ax.set_xscale('log')
        ax.set_xlabel('Number of frames $N$')
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.3, which='both')
    axs[0].legend(fontsize=8, title='Frame selection', frameon=False)
    fig.tight_layout()
    fig.savefig(folder / 'evaluation.png', dpi=200)
    print('Results written to', folder)


if __name__ == '__main__':
    main()
