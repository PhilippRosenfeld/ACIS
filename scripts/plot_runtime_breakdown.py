"""
plot_runtime_breakdown.py — Pie chart of pipeline stage runtime for a
single representative capture run, using the Okabe & Ito colorblind-
safe palette for consistency with the other thesis figures.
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
durations = [1.02, 16.06, 2.25, 6.02, 14.93, 1.38]
colors = [OKABE_ITO['purple'], OKABE_ITO['blue'], OKABE_ITO['orange'],
          OKABE_ITO['green'], OKABE_ITO['vermillion'], OKABE_ITO['gray']]
 
total = sum(durations)
start_angle = 90
 
fig, ax = plt.subplots(figsize=(7, 4.2))
 
wedges, _ = ax.pie(
    durations,
    colors=colors,
    startangle=start_angle,
    counterclock=False,
    wedgeprops=dict(edgecolor='white', linewidth=1.5),
)
 
angle_rad = np.deg2rad(start_angle)
r_inner, r_outer = 1.0, 1.12
x0, y0 = r_inner * np.cos(angle_rad), r_inner * np.sin(angle_rad)
x1, y1 = r_outer * np.cos(angle_rad), r_outer * np.sin(angle_rad)
ax.plot([x0, x1], [y0, y1], color='black', linewidth=1.5,
        solid_capstyle='round', zorder=5)
ax.text(0, r_outer + 0.05, 'Start', ha='center', va='bottom',
        fontsize=9, color='black')
 
labels = [f'{s}: {d:.2f} s ({d/total*100:.1f} %)'
          for s, d in zip(stages, durations)]
legend = ax.legend(wedges, labels, loc='center left', bbox_to_anchor=(1.0, 0.5),
                   frameon=False, fontsize=10,
                   title=f'Total runtime: {total:.2f} s',
                   title_fontsize=11)
legend.get_title().set_ha('left')
legend._legend_box.align = 'left'
 
ax.axis('equal')
ax.margins(y=0)
 
fig.subplots_adjust(top=0.98, bottom=0.02)

fig.tight_layout()
fig.savefig('E:\Desktop\Studium\TUW\BA\img/runtime_breakdown.pdf', bbox_inches='tight', pad_inches=0.05)
fig.savefig('E:\Desktop\Studium\TUW\BA\img/runtime_breakdown.png', bbox_inches='tight', dpi=150,pad_inches=0.05)
print('Saved E:\Desktop\Studium\TUW\BA\img/runtime_breakdown.{pdf,png}')