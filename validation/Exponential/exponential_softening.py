from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from lf1d.postprocessing import read_validation_results
from lf1d.material import LFCZM_Material
from lf1d.analytical import (
    czm_exponential_reference,
    lf_czm_softening_reference,
    damage_profile,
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
Umax = 0.12
x_center = 0.5
U_values_profiles = np.array([0.006, 0.02, 0.04, 0.08, 0.12])

Uc = sigc * L / E
material = LFCZM_Material(E=E, Gc=Gc, sigc=sigc, l=ell, czm_type="Exponential_softening")

print(r'LF-CZM exponential law')
print(r'sigma_c = ', sigc)
print(r'U_c     = ', Uc)
print(r'ell     = ', ell)
print(r'xi      = ', material.xi)
print(r'p       = ', material.pp)


# -----------------------------------------------------------------------------
# Read numerical results
# -----------------------------------------------------------------------------
VALIDATION_DIR = Path(__file__).resolve().parent
FIGURES_DIR = VALIDATION_DIR / "Fig_CZM"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

out_LF, profiles = read_validation_results(VALIDATION_DIR, "Exponential_softening", Umax, U_values_profiles)


# -----------------------------------------------------------------------------
# Analytical curves
# -----------------------------------------------------------------------------
U_CZM, F_CZM = czm_exponential_reference(E, sigc, Gc, L, A, Umax)
U_values, F_LF, Ed_LF, dmax_ref = lf_czm_softening_reference(material, L, Umax, A)


# -----------------------------------------------------------------------------
# Force-displacement curve
# -----------------------------------------------------------------------------
plt.figure(figsize=(10, 7))
plt.plot(out_LF.Ux, out_LF.Fx / A, label=r'LF-CZM', linestyle='-', linewidth=2, color='green')
plt.plot(U_values, F_LF / A, label=r'Analytic LF-CZM', linestyle=':', linewidth=2, color='red')
plt.plot(U_CZM, F_CZM / A, label=r'Analytic CZM', linestyle='--', linewidth=2, color='black')
plt.xlabel(r'$U$~[mm]')
plt.ylabel(r'$\sigma$~[MPa]')
plt.xlim(None, Umax)
plt.ylim(None, 60)
plt.legend()
set_axes_style(plt.gca())
plt.savefig(FIGURES_DIR / "FvsU.png", dpi=600, bbox_inches="tight")
plt.close()


# -----------------------------------------------------------------------------
# Dissipated energy-displacement curve
# -----------------------------------------------------------------------------
plt.figure(figsize=(10, 7))
plt.plot(out_LF.Ux, out_LF.FractureEnergy, label=r'LF-CZM', linestyle='-', linewidth=2, color='green')
plt.plot(U_values, Ed_LF, label=r'Analytic LF-CZM', linestyle=':', linewidth=2, color='red')
plt.xlabel(r'$U$~[mm]')
plt.ylabel(r'$\mathcal{E}_d$~[mJ/mm$^2$]')
plt.xlim(None, Umax)
plt.ylim(None, 1.2)
plt.legend()
set_axes_style(plt.gca())
plt.savefig(FIGURES_DIR / "WcvsU.png", dpi=600, bbox_inches="tight")
plt.close()



# -----------------------------------------------------------------------------
# Maximum damage-displacement curve
# -----------------------------------------------------------------------------
plt.figure(figsize=(10, 7))
plt.plot(out_LF.Ux, out_LF.dmax, label=r'LF-CZM', linestyle='-', linewidth=2, color='green')
plt.plot(U_values, dmax_ref, label=r'Analytic LF-CZM', linestyle=':', linewidth=2, color='red')
plt.xlabel(r'$U$~[mm]')
plt.ylabel(r'$d_{\max}$')
plt.xlim(None, Umax)
plt.ylim(None, 1.2)
plt.legend()
set_axes_style(plt.gca())
plt.savefig(FIGURES_DIR / "dmaxvsU.png", dpi=600, bbox_inches="tight")
plt.close()


# -----------------------------------------------------------------------------
# Damage profiles
# -----------------------------------------------------------------------------
dmax_profiles = np.interp(U_values_profiles, U_values, dmax_ref)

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
plt.close()
