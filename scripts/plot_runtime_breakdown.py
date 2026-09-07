"""
plot_runtime_breakdown.py — Pie chart of pipeline stage runtime for a
single representative capture run, using the Okabe & Ito colorblind-
safe palette for consistency with the other thesis figures.

Distinguishes time-critical telescope runtime (everything from start
through frame capture, where the telescope/camera must be actively
controlled) from post-processing runtime (stacking onward, which can
run offline without the telescope).
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('graphics', exist_ok=True)

OKABE_ITO = {
    'orange':      '#E69F00',
    'sky_blue':    '#56B4E9',
    'green':       '#009E73',
    'yellow':      '#F0E442',
    'blue':        '#0072B2',
    'vermillion':  '#D55E00',
    'purple':      '#CC79A7',
    'gray':        '#999999',
}

stages = ['1st exposure', 'Autofocus', '2nd exposure',
          'Capture', 'Stacking', 'Other']
durations = [1.02, 16.06, 2.25, 6.02, 14.93, 1.38] #300 [0.77, 29.25, 0.47, 5.48, 29.58, 0.31, 1.19] #old[1.02, 16.06, 2.25, 6.02, 14.93, 1.38]
colors = [OKABE_ITO['purple'], OKABE_ITO['blue'], OKABE_ITO['orange'],
          OKABE_ITO['green'], OKABE_ITO['vermillion'], OKABE_ITO['gray']]

# Everything through Capture requires the telescope/camera to be
# actively controlled in real time; Stacking and later stages can run
# offline afterward.
N_TIME_CRITICAL_STAGES = 4  # 1st exposure, Autofocus, 2nd exposure, Capture

total = sum(durations)
time_critical = sum(durations[:N_TIME_CRITICAL_STAGES])
post = total - time_critical
start_angle = 90

fig, ax = plt.subplots(figsize=(7, 4.2))

wedges, _ = ax.pie(
    durations,
    colors=colors,
    startangle=start_angle,
    counterclock=False,
    wedgeprops=dict(edgecolor='white', linewidth=1.5),
)

# Start marker (12 o'clock)
angle_rad = np.deg2rad(start_angle)
r_inner, r_outer = 1.0, 1.12
x0, y0 = r_inner * np.cos(angle_rad), r_inner * np.sin(angle_rad)
x1, y1 = r_outer * np.cos(angle_rad), r_outer * np.sin(angle_rad)
ax.plot([x0, x1], [y0, y1], color='black', linewidth=1.5,
        solid_capstyle='round', zorder=5)
ax.text(0, r_outer + 0.05, 'Start', ha='center', va='bottom',
        fontsize=9, color='black')

# Boundary marker at the end of the time-critical portion (end of Capture),
# i.e. where post-processing begins
boundary_angle_deg = start_angle - (time_critical / total) * 360
boundary_rad = np.deg2rad(boundary_angle_deg)
bx0, by0 = r_inner * np.cos(boundary_rad), r_inner * np.sin(boundary_rad)
bx1, by1 = r_outer * np.cos(boundary_rad), r_outer * np.sin(boundary_rad)
ax.plot([bx0, bx1], [by0, by1], color='black', linewidth=1.5,
        solid_capstyle='round', zorder=5)
label_r = r_outer + 0.05
lx, ly = label_r * np.cos(boundary_rad), label_r * np.sin(boundary_rad)
ha = 'left' if lx >= 0 else 'right'
ax.text(lx, ly, 'End of live\ncapture', ha=ha, va='center',
        fontsize=9, color='black')

labels = [f'{s}: {d:.2f} s ({d/total*100:.1f} %)'
          for s, d in zip(stages, durations)]
legend = ax.legend(
    wedges, labels, loc='center left', bbox_to_anchor=(1.0, 0.5),
    frameon=False, fontsize=10,
    title=(f'Time-critical: {time_critical:.2f} s\n'
           f'Non-critical: {post:.2f} s\n'
           f'Total runtime: {total:.2f} s'),
    title_fontsize=11,
)
legend.get_title().set_ha('left')
legend._legend_box.align = 'left'

ax.axis('equal')
ax.margins(y=0)

fig.subplots_adjust(top=0.98, bottom=0.02)

fig.tight_layout()
fig.savefig(r'E:\Desktop\Studium\TUW\BA\img/runtime_breakdown.pdf',
            bbox_inches='tight', pad_inches=0.05)
fig.savefig(r'E:\Desktop\Studium\TUW\BA\img/runtime_breakdown.png',
            bbox_inches='tight', dpi=150, pad_inches=0.05)
print(r'Saved E:\Desktop\Studium\TUW\BA\img/runtime_breakdown.{pdf,png}')