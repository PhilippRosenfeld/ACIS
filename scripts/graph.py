import matplotlib.pyplot as plt
import numpy as np
from processing.colorCorrection import channel_weights, optics_transmission
from utils.atmosphere import airmass, atmospheric_transmission, k_aerosol, k_ozone, k_rayleigh, k_total
from processing.colorCorrection import SOLAR_PHOTONS, WL_NM, QE_R, QE_G, QE_B

wl = np.linspace(400, 700, 300)
# Okabe & Ito
colors = {90: '#0072B2',   # blue
          45: '#E69F00',   # orange
          25: '#009E73',   # bluish green
          15: '#D55E00'}   # vermillion

# Okabe & Ito, same mapping as in the optics + atmosphere figure
C_RAY, C_AER, C_OZ = '#56B4E9', '#D55E00', '#009E73'

#modeled atmospheric transmission for airmass X=1.0, 2.0, 3.0, 4.0, 5.0
"""
fig, ax = plt.subplots(figsize=(8, 5))
for alt, ls in [(90, '-'), (45, '--'), (25, '-.'), (15, ':')]:
    X = airmass(alt)
    T = atmospheric_transmission(wl, X)
    ax.plot(wl, T, ls, color=colors[alt], linewidth=2,
            label=f'{alt}° (X={X:.1f})')

ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Transmission')
ax.set_ylim(0, 1)
ax.legend()
ax.grid(True, alpha=0.3)
"""

#modeled airmass vs. object altitude
"""
alts = np.linspace(5, 90, 200)
X = [airmass(a) for a in alts]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(alts, X)
ax.axhline(y=2.4, color='red', linestyle='--', alpha=0.5, label='Saturn at 25°')
ax.set_xlabel('Object altitude (°)')
ax.set_ylabel('Airmass X')
ax.set_ylim(0, 10)
ax.legend()
ax.grid(True, alpha=0.3)
"""

#modeled color correction weights vs. object altitude
"""
alts = np.linspace(10, 90, 100)
w_R, w_B = [], []
for a in alts:
    X = airmass(a)
    r, _, b = channel_weights(X)
    w_R.append(r)
    w_B.append(b)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(alts, w_R, label='$w_R$', color='red')
ax.axhline(y=1.0, color='green', linestyle='-', alpha=0.5, label='$w_G = 1$')
ax.plot(alts, w_B, label='$w_B$', color='blue')
ax.set_xlabel('Object altitude (°)')
ax.set_ylabel('Correction weight')
ax.legend()
ax.grid(True, alpha=0.3)
"""

#modeled extinction coefficients vs. wavelength  line
"""


# --- modeled extinction coefficients vs. wavelength (lines) ---
fig, ax = plt.subplots(figsize=(8, 5))
wl = np.linspace(400, 700, 300)

ax.plot(wl, k_rayleigh(wl), label='Rayleigh scattering', color=C_RAY, linewidth=2)
ax.plot(wl, k_aerosol(wl),  label='Aerosol extinction',  color=C_AER, linewidth=2)
ax.plot(wl, k_ozone(wl),    label='Ozone absorption',    color=C_OZ,  linewidth=2)
ax.plot(wl, k_rayleigh(wl) + k_aerosol(wl) + k_ozone(wl),
        label='Total', color='black', linewidth=2.5)

ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Extinction coefficient (mag/airmass)')
ax.set_xlim(400, 700)
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
"""

#"""
# --- modeled extinction coefficients vs. wavelength (stacked) ---
wl = np.linspace(400, 700, 300)
kr, ka, ko = k_rayleigh(wl), k_aerosol(wl), k_ozone(wl)

fig, ax = plt.subplots(figsize=(8, 5))
ax.fill_between(wl, 0, kr, alpha=0.7, label='Rayleigh scattering', color=C_RAY)
ax.fill_between(wl, kr, kr + ka, alpha=0.7, label='Aerosol extinction', color=C_AER)
ax.fill_between(wl, kr + ka, kr + ka + ko, alpha=0.7, label='Ozone absorption', color=C_OZ)
ax.plot(wl, kr + ka + ko, color='black', linewidth=1.5, label='Total')

ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Extinction coefficient (mag/airmass)')
ax.set_xlim(400, 700)
ax.set_ylim(0)
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
#"""


#modeled color correction weights for different airmasses
"""
alts = np.linspace(10, 90, 200)

X = airmass(0.2)
T_atm = atmospheric_transmission(WL_UM*1000, X,
                                     station_height_km=0.2,
                                     A0=0.1, alpha=1.3)
T_opt = optics_transmission(WL_UM)


w_R_sensor = 0.982
w_B_sensor = 1.676

w_R_full, w_B_full = [], []
for a in alts:
    X = airmass(a)
    T = atmospheric_transmission(WL_NM, X)
    base = SOLAR_PHOTONS * T * T_opt
    S_R = np.trapezoid(base * QE_R, WL_NM)
    S_G = np.trapezoid(base * QE_G, WL_NM)
    S_B = np.trapezoid(base * QE_B, WL_NM)
    w_R_full.append(S_G / S_R)
    w_B_full.append(S_G / S_B)

w_R_full = np.array(w_R_full)
w_B_full = np.array(w_B_full)

fig, ax = plt.subplots(figsize=(10, 6))

# Blue weight: sensor baseline + atmospheric contribution
ax.fill_between(alts, 1.0, w_B_sensor, alpha=0.2, color='#4C72B0',
                label='$w_B$ sensor contribution')
ax.fill_between(alts, w_B_sensor, w_B_full, alpha=0.4, color='#4C72B0',
                label='$w_B$ atmospheric contribution')
ax.plot(alts, w_B_full, color='#4C72B0', linewidth=2)

# Green reference
ax.axhline(y=1.0, color='#55A868', linewidth=2, label='$w_G = 1$')

# Red weight: sensor baseline + atmospheric contribution
ax.fill_between(alts, 1.0, w_R_sensor, alpha=0.2, color='#C44E52',
                label='$w_R$ sensor contribution')
ax.fill_between(alts, w_R_sensor, w_R_full, alpha=0.4, color='#C44E52',
                label='$w_R$ atmospheric contribution')
ax.plot(alts, w_R_full, color='#C44E52', linewidth=2)

ax.set_xlabel('Object altitude (°)')
ax.set_ylabel('Correction weight')
ax.legend(loc='upper right', fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlim(10, 90)

fig.tight_layout()
"""


#Signal loss per channel
"""
wl = WL_NM
X = airmass(25)

T_opt = optics_transmission(wl)
loss_optics = -2.5 * np.log10(T_opt)
loss_atm = k_total(wl) * X

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

for ax, QE, color, name in zip(axes,
                                [QE_R, QE_G, QE_B],
                                ['#D55E00', '#009E73', '#0072B2'],
                                ['Red channel', 'Green channel', 'Blue channel']):
    
    loss_sensor = -2.5 * np.log10(np.clip(QE, 1e-10, 1))
    

    ax.fill_between(wl, 0, loss_sensor,
                    alpha=0.7, color=color, label='Sensor QE')
    
    ax.plot(wl, loss_sensor,
            color='black', linewidth=1.5)
    
    ax.set_xlabel('Wavelength (nm)')
    ax.set_title(name)
    ax.set_xlim(400, 700)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='upper right')

axes[0].set_ylabel('Signal loss (magnitudes)')
fig.suptitle('Sensor Signal loss decomposition', fontsize=12)
fig.tight_layout()
"""


#Optics + atmosphere transmission stacked line
"""
wl = np.linspace(400, 700, 300)
X = airmass(25)

# Atmosphärische Komponenten (mag/airmass × X = mag Verlust)
lr = k_rayleigh(wl) * X
la = k_aerosol(wl) * X
lo = k_ozone(wl) * X

# Optik-Verlust (mag)
lopt = -2.5 * np.log10(optics_transmission(wl))

fig, ax = plt.subplots(figsize=(10, 6))

ax.fill_between(wl, 0, lr,
                alpha=0.7, color='#56B4E9', label='Rayleigh scattering')
ax.fill_between(wl, lr, lr + la,
                alpha=0.7, color='#D55E00', label='Aerosol extinction')
ax.fill_between(wl, lr + la, lr + la + lo,
                alpha=0.7, color='#009E73', label='Ozone absorption')
ax.fill_between(wl, lr + la + lo, lr + la + lo + lopt,
                alpha=0.7, color='#CC79A7', label='Optic transmission characteristics')

ax.plot(wl, lr + la + lo + lopt, color='black', linewidth=1.5)

ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Signal loss (magnitudes)')
ax.set_xlim(400, 700)
ax.set_ylim(0)
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

fig.tight_layout()
"""





fig.savefig('E:\Desktop\Studium\TUW\BA\img\img_ba', bbox_inches='tight')