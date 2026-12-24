from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from lf_czm import parameters, lf_czm, error_L2, plot_fit

E = 1.0
Gc = 1.0
sigma_c = 1.0
ell = 0.1

wc = 5.1361*Gc/sigma_c
k0 = -1.3546*sigma_c**2/Gc
p = 2.0


def sigma_czm(w):
    return sigma_c*np.maximum((1 + (3*w/wc)**3)*np.exp(-6.93*w/wc) - w/wc*28*np.exp(-6.93), 0)


def J(xi):
    d = np.linspace(0, 0.99999, 2000)
    try:
        w_lf, sigma_lf = lf_czm(d, xi, p, k0, wc, E, Gc, sigma_c, ell)
    except ValueError:
        return np.inf
    # The exact endpoint is (wc, 0) for finite critical opening.
    if w_lf[-1] < 0.99*wc:
        return np.inf
    return error_L2(np.append(w_lf, wc), np.append(sigma_lf, 0), sigma_czm, wc, sigma_c, 2000)


res = minimize_scalar(J, bounds=(0.05, 0.95), method='bounded', options={'xatol': 1e-4})
xi = 0.5  # Retained value
print(f'xi optimal = {res.x:.6f}, Jmin = {res.fun:.6e}')
print(f'xi retained = {xi}, J = {J(xi):.6e}')
print('c, a1, a2, a3, a4 =', parameters(xi, p, k0, wc, E, Gc, sigma_c, ell))

xi_grid = np.linspace(0.3, 0.6, 2000)
plt.figure(figsize=(10, 7))
plt.rcParams.update({'font.size': 20})
plt.plot(xi_grid, [J(x) for x in xi_grid], color='black', linewidth=2)
plt.axvline(xi, linestyle='--', color='green', label=r'$\xi=0.5$')
plt.axvline(res.x, linestyle=':', color='blue', label=fr'$\xi_{{\min}}={res.x:.3f}$')
plt.xlabel(r'$\xi$')
plt.ylabel(r'$J(\xi)$')
plt.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
plt.grid(True)
plt.legend()
plt.gca().spines[['top', 'right']].set_visible(False)
plt.tight_layout()
folder = Path(__file__).parent / 'Fig_fit'
folder.mkdir(exist_ok=True)
plt.savefig(folder / 'erreur_L2_Cornelissen_xi.png', dpi=600)
plt.show()
plt.close()

d = np.linspace(0, 0.99999, 1000)
w = np.linspace(0, 1.5*wc, 1000)
w_lf, sigma_lf = lf_czm(d, xi, p, k0, wc, E, Gc, sigma_c, ell)
plot_fit(w_lf, sigma_lf, w, sigma_czm(w), xi, p, 'Cornelissen', 'CZM_Cornelissen_LF.png', 6*Gc/sigma_c, sigma_c)
