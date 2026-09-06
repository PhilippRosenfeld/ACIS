"""
simulate_direction_test.py — Offline empirical comparison of direction
test strategies using previously collected focus sweep data.

Compares three approaches for choosing the search direction in
AutoFocus._direction_test():
    (A) Brenner only (current baseline)
    (B) FFT only
    (C) Combined: Brenner if it shows a significant difference between
        neighbors, otherwise fall back to FFT

For each strategy, this simulates direction decisions at many
(start_position, step_size) combinations drawn from real sweep data,
and reports how often each strategy points toward vs. away from the
known optimum -- without requiring any telescope time.

Since real sweep positions are discrete and irregularly available
between the coarse (250-step) and fine (50-step) grids, metric values
at arbitrary query positions are obtained via interpolation over the
measured sweep, with independent Gaussian noise added per query to
emulate frame-to-frame seeing variation. Noise magnitude is estimated
from the repeated-frame standard deviation already present in the CSV
(the *_std columns from metricEval.py / test_metrics.py output).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------
# Okabe & Ito colorblind-safe palette
# ---------------------------------------------------------------
OKABE_ITO = {
    'orange':     '#E69F00',
    'sky_blue':   '#56B4E9',
    'green':      '#009E73',
    'vermillion': '#D55E00',
    'blue':       '#0072B2',
    'black':      '#000000',
}

STRATEGY_COLORS = {
    'brenner_only': OKABE_ITO['green'],
    'fft_only':     OKABE_ITO['orange'],
    'combined':     OKABE_ITO['blue'],
}


# ---------------------------------------------------------------
# Data loading and interpolation model
# ---------------------------------------------------------------

class MetricModel:
    def __init__(self, positions, means, stds):
        order = np.argsort(positions)
        self.positions = np.asarray(positions)[order]
        self.means = np.asarray(means)[order]
        stds = np.asarray(stds)[order]

        # Use RELATIVE noise (coefficient of variation) instead of
        # absolute std, so metrics on vastly different scales (Brenner
        # ~1e10-1e12 vs. FFT ~0-1) are simulated with comparable
        # relative measurement uncertainty.
        with np.errstate(divide='ignore', invalid='ignore'):
            cv = np.where(self.means > 0, stds / self.means, np.nan)
        median_cv = np.nanmedian(cv[np.isfinite(cv) & (cv > 0)]) if np.any(np.isfinite(cv)) else 0.05
        self.cv = np.where(np.isfinite(cv) & (cv > 0), cv, median_cv)

    def query(self, position, rng, n_frames=1):
        mean_val = np.interp(position, self.positions, self.means)
        cv_val = np.interp(position, self.positions, self.cv)
        if n_frames <= 0:
            n_frames = 1
        rel_noise_std = cv_val / np.sqrt(n_frames)
        noise = rng.normal(0, abs(mean_val) * rel_noise_std)
        return mean_val + noise  # no artificial positivity clamp needed for CV-based noise

    @property
    def peak_position(self):
        return self.positions[np.argmax(self.means)]
    
def plot_accuracy_heatmap_2d(df, save_path=None):
    from matplotlib.colors import LinearSegmentedColormap
    okabe_ito_diverging = LinearSegmentedColormap.from_list(
        'okabe_ito_diverging',
        [OKABE_ITO['vermillion'], '#FFFFFF', OKABE_ITO['blue']]
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)

    for ax, strat in zip(axes, STRATEGIES):
        sub = df[df['strategy'] == strat]
        pivot = sub.pivot_table(index='step_size', columns='distance',
                                values='accuracy', aggfunc='mean')
        # Diverging around chance level (0.5): below = poor (vermillion),
        # above = good (blue), matching the Okabe & Ito palette used
        # throughout the rest of the analysis.
        im = ax.imshow(pivot.values, aspect='auto', cmap=okabe_ito_diverging,
                       vmin=0, vmax=1, origin='lower')
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel('Distance from optimum')
        if ax is axes[0]:
            ax.set_ylabel('Step size')
        ax.set_title(strat.replace('_', ' '), fontsize=10)

    fig.colorbar(im, ax=axes, label='Direction accuracy', shrink=0.8)
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def load_metric_models(csv_path, crop_size=None):
    """
    Load a metricEval.py-style aggregated CSV (focus_pos, crop_size,
    <metric>_mean, <metric>_std columns), or a raw test_metrics.py-style
    per-frame CSV (position/focus_pos, sweep, frame, laplacian,
    tenengrad, brenner, fft_high_frequency), and build a MetricModel
    per metric.

    NOTE: fft_high_frequency has its MINIMUM at focus (opposite of the
    other three metrics, which peak at focus). It is inverted here via
    1 - fraction (not simple negation) so that "higher = sharper" holds
    consistently across all metrics, while keeping values positive --
    negation would push noisy samples below zero and collide with the
    positivity clamp in MetricModel.query().
    """
    df = pd.read_csv(csv_path)

    if 'position' in df.columns and 'focus_pos' not in df.columns:
        df = df.rename(columns={'position': 'focus_pos'})

    if 'crop_size' in df.columns:
        size = crop_size or sorted(df['crop_size'].unique())[-1]
        df = df[df['crop_size'] == size].sort_values('focus_pos')
        print(f"Loaded {csv_path}, crop_size={size}, {len(df)} positions")

        if 'fft_mean' in df.columns:
            df = df.copy()
            df['fft_mean'] = 1.0 - df['fft_mean']

    else:
        agg = df.groupby('focus_pos').agg(
            laplacian_mean=('laplacian', 'mean'), laplacian_std=('laplacian', 'std'),
            tenengrad_mean=('tenengrad', 'mean'), tenengrad_std=('tenengrad', 'std'),
            brenner_mean=('brenner', 'mean'), brenner_std=('brenner', 'std'),
            fft_raw_mean=('fft_high_frequency', 'mean'),
            fft_std=('fft_high_frequency', 'std'),
        ).reset_index().sort_values('focus_pos')

        agg['fft_mean'] = 1.0 - agg['fft_raw_mean']

        df = agg
        print(f"Loaded {csv_path}, {len(df)} positions (aggregated, FFT inverted)")

    models = {}
    for metric in ['laplacian', 'tenengrad', 'brenner', 'fft']:
        mean_col, std_col = f'{metric}_mean', f'{metric}_std'
        if mean_col not in df.columns:
            continue
        models[metric] = MetricModel(
            df['focus_pos'].values, df[mean_col].values,
            df[std_col].fillna(0).values if std_col in df.columns else np.zeros(len(df))
        )
    return models


# ---------------------------------------------------------------
# Direction test strategies
# ---------------------------------------------------------------

def true_direction(position, step_size, optimum):
    """
    Ground truth: which direction actually points toward the optimum,
    based on the known peak position of the sweep. Returns 0 if the
    step would overshoot the optimum in both directions (ambiguous /
    already effectively converged) -- excluded from accuracy scoring.
    """
    dist_center = abs(position - optimum)
    dist_up = abs((position + step_size) - optimum)
    dist_down = abs((position - step_size) - optimum)
    if dist_up < dist_center and dist_up < dist_down:
        return 1
    elif dist_down < dist_center and dist_down < dist_up:
        return -1
    return 0


def strategy_brenner_only(models, position, step_size, rng, n_frames):
    b = models['brenner']
    center = b.query(position, rng, n_frames)
    up = b.query(position + step_size, rng, n_frames)
    down = b.query(position - step_size, rng, n_frames)
    if up > center and up > down:
        return 1
    elif down > center and down > up:
        return -1
    return 0


def strategy_fft_only(models, position, step_size, rng, n_frames):
    f = models['fft']
    center = f.query(position, rng, n_frames)
    up = f.query(position + step_size, rng, n_frames)
    down = f.query(position - step_size, rng, n_frames)
    if up > center and up > down:
        return 1
    elif down > center and down > up:
        return -1
    return 0


def strategy_combined(models, position, step_size, rng, n_frames,
                      significance_threshold=0.05):
    """
    Option A: use Brenner if it shows a significant relative difference
    between the up/down neighbors; otherwise fall back to FFT's
    up/down comparison for the coarse direction.
    """
    b = models['brenner']
    b_center = b.query(position, rng, n_frames)
    b_up = b.query(position + step_size, rng, n_frames)
    b_down = b.query(position - step_size, rng, n_frames)

    b_diff = abs(b_up - b_down) / max(b_up, b_down, 1e-12)

    if b_diff > significance_threshold:
        if b_up > b_center and b_up > b_down:
            return 1
        elif b_down > b_center and b_down > b_up:
            return -1

    f = models['fft']
    f_up = f.query(position + step_size, rng, n_frames)
    f_down = f.query(position - step_size, rng, n_frames)
    return 1 if f_up > f_down else -1


STRATEGIES = {
    'brenner_only': strategy_brenner_only,
    'fft_only':     strategy_fft_only,
    'combined':     strategy_combined,
}


# ---------------------------------------------------------------
# Monte Carlo evaluation
# ---------------------------------------------------------------

def evaluate_strategies(models, step_sizes=(500, 250, 125, 62),
                        n_frames=3, n_trials=200, seed=42):
    """
    For each strategy and each (distance-from-optimum bucket, step
    size), runs n_trials noisy simulated direction tests and records
    whether the chosen direction matched the ground truth.

    Returns a long-format DataFrame: strategy, step_size, distance,
    accuracy, n_evaluated (rows where ground truth was unambiguous).
    """
    optimum = models['brenner'].peak_position
    print(f"Using empirical optimum (Brenner peak): {optimum}")

    pos_min = models['brenner'].positions.min()
    pos_max = models['brenner'].positions.max()

    # Distance buckets relative to the optimum, within the measured range
    max_dist = min(optimum - pos_min, pos_max - optimum)
    distances = np.linspace(50, max_dist, 12).astype(int)

    rng = np.random.default_rng(seed)
    rows = []

    for step_size in step_sizes:
        for dist in distances:
            for sign in (1, -1):
                start_pos = optimum + sign * dist
                if not (pos_min <= start_pos <= pos_max):
                    continue

                gt = true_direction(start_pos, step_size, optimum)
                if gt == 0:
                    continue  # ambiguous ground truth, skip

                for strat_name, strat_fn in STRATEGIES.items():
                    correct = 0
                    for _ in range(n_trials):
                        pred = strat_fn(models, start_pos, step_size, rng, n_frames)
                        if pred == gt:
                            correct += 1
                    rows.append({
                        'strategy': strat_name,
                        'step_size': step_size,
                        'distance': dist,
                        'start_pos': start_pos,
                        'accuracy': correct / n_trials,
                    })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Plotting — no titles, added manually in LaTeX
# ---------------------------------------------------------------

def plot_accuracy_vs_distance(df, step_size, save_path=None):
    sub = df[df['step_size'] == step_size]
    agg = sub.groupby(['strategy', 'distance'])['accuracy'].mean().reset_index()

    fig, ax = plt.subplots(figsize=(9, 5))
    for strat in STRATEGIES:
        s = agg[agg['strategy'] == strat].sort_values('distance')
        ax.plot(s['distance'], s['accuracy'], marker='o',
                color=STRATEGY_COLORS[strat], label=strat.replace('_', ' '))

    ax.axhline(0.5, color=OKABE_ITO['black'], linestyle='--', linewidth=0.8,
              label='chance level')
    ax.set_xlabel('Distance from optimum (focuser steps)')
    ax.set_ylabel('Direction accuracy')
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def plot_accuracy_heatmap_summary(df, save_path=None):
    """Mean accuracy per strategy across all tested conditions."""
    summary = df.groupby('strategy')['accuracy'].agg(['mean', 'std']).reset_index()
    print("\n=== Overall accuracy summary ===")
    print(summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 5))
    x = np.arange(len(summary))
    colors = [STRATEGY_COLORS[s] for s in summary['strategy']]
    ax.bar(x, summary['mean'], yerr=summary['std'], color=colors,
          capsize=4, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace('_', '\n') for s in summary['strategy']])
    ax.set_ylabel('Mean direction accuracy')
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color=OKABE_ITO['black'], linestyle='--', linewidth=0.8)
    ax.grid(True, alpha=0.3, axis='y')

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig

def plot_cv_and_winner(models, df, save_path=None):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 10))

    # Top: CV comparison
    for metric, color in [('brenner', STRATEGY_COLORS['brenner_only']),
                          ('fft', STRATEGY_COLORS['fft_only'])]:
        m = models[metric]
        ax1.plot(m.positions, m.cv * 100, marker='o',
                 color=color, label=metric.capitalize())
    ax1.set_xlabel('Focuser position')
    ax1.set_ylabel('Frame-to-frame CV (%)')
    ax1.set_yscale('log')
    ax1.legend()
    ax1.grid(True, alpha=0.3, which='both')

    # Bottom: winner map
    brenner = df[df['strategy'] == 'brenner_only'].set_index(['step_size', 'distance'])['accuracy']
    fft = df[df['strategy'] == 'fft_only'].set_index(['step_size', 'distance'])['accuracy']
    diff = (brenner - fft).reset_index()
    diff.columns = ['step_size', 'distance', 'diff']
    pivot = diff.pivot_table(index='step_size', columns='distance', values='diff')

    vmax = max(abs(pivot.values.min()), abs(pivot.values.max()))

    from matplotlib.colors import LinearSegmentedColormap
    okabe_ito_diverging = LinearSegmentedColormap.from_list(
        'okabe_ito_diverging',
        [OKABE_ITO['vermillion'], '#FFFFFF', OKABE_ITO['blue']]
    )

    valid_mask = ~pivot.isna()

    im = ax2.imshow(pivot.values, aspect='auto', cmap=okabe_ito_diverging,
                    vmin=-vmax, vmax=vmax, origin='lower')
    ax2.set_xticks(range(len(pivot.columns)))
    ax2.set_xticklabels(pivot.columns, rotation=45, ha='right', fontsize=8)
    ax2.set_yticks(range(len(pivot.index)))
    ax2.set_yticklabels(pivot.index)
    ax2.set_xlabel('Distance from optimum')
    ax2.set_ylabel('Step size')

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            if not valid_mask.values[i, j]:
                continue

            ax2.add_patch(plt.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                fill=False, edgecolor=OKABE_ITO['black'],
                linewidth=0.1
            ))

            val = pivot.values[i, j]
            if abs(val) > 2e-4:
                if abs(val) < 5e-3:
                    text_color = 'white' if abs(val) > vmax * 0.6 else 'black'
                    ax2.text(j, i, f'>0', ha='center', va='center',
                            fontsize=7, color=text_color)
                else:
                    text_color = 'white' if abs(val) > vmax * 0.6 else 'black'
                    ax2.text(j, i, f'{val:+.2f}', ha='center', va='center',
                            fontsize=7, color=text_color)


    cbar = fig.colorbar(im, ax=ax2)
    cbar.set_label('Brenner $-$ FFT accuracy')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig

# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

if __name__ == '__main__':
    import os
    os.makedirs('graphics', exist_ok=True)

    CSV_PATH = "E:/Desktop/Studium/TUW/BA/img/metric_test_31.7/metrics_20260731_014643.csv"   # or your raw sweep CSV
    CROP_SIZE = None                          # match your AF's effective ROI, or None

    models = load_metric_models(CSV_PATH, crop_size=CROP_SIZE)
    models = load_metric_models(CSV_PATH, crop_size=CROP_SIZE)
    print("Brenner CV sample:", models['brenner'].cv[:5])
    print("FFT CV sample:", models['fft'].cv[:5])
    missing = [m for m in ('brenner', 'fft') if m not in models]
    if missing:
        raise RuntimeError(f"Required metric(s) missing from CSV: {missing}")

    df = evaluate_strategies(models,
                             step_sizes=(500, 250, 125, 62),
                             n_frames=3, n_trials=200)
    df.to_csv('direction_test_simulation.csv', index=False)

    for step in sorted(df['step_size'].unique()):
        plot_accuracy_vs_distance(
            df, step, save_path=f'graphics/direction_accuracy_step{step}.pdf')

    #plot_accuracy_heatmap_summary(df, save_path='graphics/direction_accuracy_summary.pdf')
    #plot_accuracy_heatmap_2d(df, save_path='graphics/direction_accuracy_summary.pdf')
    plot_cv_and_winner(models, df, save_path='graphics/direction_accuracy_summary.pdf')

    print("\nDone. See direction_test_simulation.csv and graphics/*.pdf")