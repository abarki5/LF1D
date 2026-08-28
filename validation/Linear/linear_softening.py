from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lf1d.analytical import (
    dmax_linear,
    czm_linear_force,
    lf_czm_linear_reference,
    damage_profile,
    sigma_from_dmax,
)

# -----------------------------------------------------------------------------
# Matplotlib configuration
# -----------------------------------------------------------------------------
plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman'],
    'font.size': 25,
    'axes.labelsize': 25,
    'axes.titlesize': 25,
    'legend.fontsize': 25,
    'xtick.labelsize': 25,
    'ytick.labelsize': 25,
})


def set_axes_style(ax):
    ax.grid(True, linewidth=0.75)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)


# -----------------------------------------------------------------------------
# Material and numerical parameters
# -----------------------------------------------------------------------------
E = 10000.0
Gc = 1.0
sigc = 50.0
L = 1.0
A = 1.0

ell = 0.1
DeltaU = 1e-3
Umax = 0.041
x_center = 0.5

Uc = sigc * L / E
wc = 2.0 * Gc / sigc

print(r'LF-CZM linear law')
print(r'sigma_c = ', sigc)
print(r'U_c     = ', Uc)
print(r'w_c     = ', wc)
print(r'ell     = ', ell)


# -----------------------------------------------------------------------------
# Read numerical results
# -----------------------------------------------------------------------------
VALIDATION_DIR = Path(__file__).resolve().parent
RESULTS_DIR = VALIDATION_DIR / "LF"
FIGURES_DIR = VALIDATION_DIR / "Fig_CZM"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

results_file = RESULTS_DIR / "CZM.data"
out_LF = pd.read_csv(results_file, sep=r'\s+')


# -----------------------------------------------------------------------------
# Analytical curves
# -----------------------------------------------------------------------------
U_values = np.linspace(0.0, Umax, int(Umax / DeltaU) + 1)
F_CZM = czm_linear_force(U_values, E, sigc, Gc, L, A)
F_LF, Ed_LF, dmax_ref = lf_czm_linear_reference(U_values, E, sigc, Gc, L, A)
sigma_ref = sigma_from_dmax(sigc, dmax_ref)


# -----------------------------------------------------------------------------
# Force-displacement curve
# -----------------------------------------------------------------------------
plt.figure(figsize=(10, 7))
plt.plot(out_LF.Ux, out_LF.Fx / A, label=r'LF-CZM', linestyle='-', linewidth=2, color='green')
plt.plot(U_values, F_LF / A, label=r'Analytic LF-CZM', linestyle=':', linewidth=2, color='red')
plt.plot(U_values, F_CZM / A, label=r'Analytic CZM', linestyle='--', linewidth=2, color='black')
plt.xlabel(r'$U$~[mm]')
plt.ylabel(r'$\sigma$~[MPa]')
plt.xlim(None, 0.05)
plt.ylim(None, 60)
plt.legend()
set_axes_style(plt.gca())
plt.savefig(FIGURES_DIR / "FvsU.png", dpi=600, bbox_inches="tight")


# -----------------------------------------------------------------------------
# Dissipated energy-displacement curve
# -----------------------------------------------------------------------------
plt.figure(figsize=(10, 7))
plt.plot(out_LF.Ux, out_LF.FractureEnergy, label=r'LF-CZM', linestyle='-', linewidth=2, color='green')
plt.plot(U_values, Ed_LF, label=r'Analytic LF-CZM', linestyle=':', linewidth=2, color='red')
plt.xlabel(r'$U$~[mm]')
plt.ylabel(r'$\mathcal{E}_d$~[mJ/mm$^2$]')
plt.xlim(None, 0.05)
plt.ylim(None, 1.2)
plt.legend()
set_axes_style(plt.gca())
plt.savefig(FIGURES_DIR / "WcvsU.png", dpi=600, bbox_inches="tight")


# -----------------------------------------------------------------------------
# Normalized force-damage curve
# -----------------------------------------------------------------------------
plt.figure(figsize=(10, 7))
plt.plot(out_LF.dmax[5:], out_LF.Fx[5:] / sigc / A, label=r'LF-CZM', linestyle='-', linewidth=2, color='green')
plt.plot(dmax_ref, sigma_ref / sigc, label=r'Analytic LF-CZM', linestyle=':', linewidth=2, color='red')
plt.xlabel(r'$d_{\max}$')
plt.ylabel(r'$\sigma/\sigma_c$')
plt.xlim(None, 1.2)
plt.ylim(None, 1.2)
plt.legend()
set_axes_style(plt.gca())
plt.savefig(FIGURES_DIR / "ScvsDmax.png", dpi=600, bbox_inches="tight")


# -----------------------------------------------------------------------------
# Maximum damage-displacement curve
# -----------------------------------------------------------------------------
plt.figure(figsize=(10, 7))
plt.plot(out_LF.Ux, out_LF.dmax, label=r'LF-CZM', linestyle='-', linewidth=2, color='green')
plt.plot(U_values, dmax_ref, label=r'Analytic LF-CZM', linestyle=':', linewidth=2, color='red')
plt.xlabel(r'$U$~[mm]')
plt.ylabel(r'$d_{\max}$')
plt.xlim(None, 0.05)
plt.ylim(None, 1.2)
plt.legend()
set_axes_style(plt.gca())
plt.savefig(FIGURES_DIR / "dmaxvsU.png", dpi=600, bbox_inches="tight")


# -----------------------------------------------------------------------------
# Damage profiles
# -----------------------------------------------------------------------------
profile_files = [
    RESULTS_DIR / "D_CZM_1.csv",
    RESULTS_DIR / "D_CZM_2.csv",
    RESULTS_DIR / "D_CZM_3.csv",
    RESULTS_DIR / "D_CZM_4.csv",
    RESULTS_DIR / "D_CZM_5.csv",
]
profiles = [pd.read_csv(filename) for filename in profile_files]

U_values_profiles = np.array([0.006, 0.01, 0.02, 0.03, 0.04])
dmax_profiles = dmax_linear(U_values_profiles, Uc, wc)

for U, dmax in zip(U_values_profiles, dmax_profiles):
    print(f'U = {U:.4f}  dmax = {dmax:.4f}')

x_values = np.linspace(0.0, L, 5001)

plt.rcParams.update({'legend.fontsize': 24})
plt.figure(figsize=(10, 7))

for i, profile in enumerate(profiles):
    label = r'LF-CZM' if i == 0 else None
    plt.plot(profile['arc_length'], profile['Damage'], label=label, linestyle='-', linewidth=2, color='green')

plt.plot([], [], label=r'Analytic LF-CZM', linestyle=':', linewidth=2, color='red')
for dmax in dmax_profiles:
    plt.plot(x_values, damage_profile(x_values, ell, x_center, dmax), linestyle=':', linewidth=2, color='red')

plt.xlabel(r'$x$~[mm]')
plt.ylabel(r'$d$')
plt.xlim(0, L)
plt.ylim(None, 1.2)
plt.legend()
set_axes_style(plt.gca())
plt.savefig(FIGURES_DIR / "DvsX.png", dpi=600, bbox_inches="tight")
