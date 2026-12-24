from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hyp2f1


def parameters(xi, p, k0, wc, E, Gc, sigma_c, ell):
    c = (xi + 2) / 3
    a1 = 2 * Gc * E * xi / (c * ell * sigma_c**2)
    a2 = 1 / xi - 1
    a3 = -xi / (1 - xi) * (4 * k0 * xi * Gc / (c * sigma_c**2) + p) if xi != 1 else 0
    a4 = 0
    if p == 2 and a2 * a3 != 0:
        a4 = (xi * (E * wc / (ell * sigma_c * a1))**2 - 1 - a2 - a2 * a3) / (a2 * a3)
    return c, a1, a2, a3, a4


def lf_czm(d, xi, p, k0, wc, E, Gc, sigma_c, ell):
    c, a1, a2, a3, a4 = parameters(xi, p, k0, wc, E, Gc, sigma_c, ell)
    P = 1 + a2*d + a2*a3*d**2 + a2*a3*a4*d**3
    if np.any(P <= 0):
        raise ValueError('P(d) must be positive')

    sigma = sigma_c * np.sqrt((xi + (1 - xi)*d) * (1 - d**2)**p / (xi*P))

    # Integral of t(d) = d P(d)/(1-d^2)^p
    if p == 2:
        I1 = 1/(2*(1 - d**2)) - 0.5
        I2 = d/(2*(1 - d**2)) - 0.5*np.arctanh(d)
        I3 = I1 + 0.5*np.log(1 - d**2)
        I4 = -d**3/(1 - d**2) + 3*d/(2*(1 - d**2)) - 1.5*np.arctanh(d)
        I = I1 + a2*I2 + a2*a3*I3 + a2*a3*a4*I4
    else:
        I = np.zeros_like(d)
        for k, b in enumerate([1, a2, a2*a3, a2*a3*a4]):
            if b != 0:
                a = k/2 + 1
                I += b * d**(2*a)/(2*a) * hyp2f1(a, p, a + 1, d**2)

    w = 2*sigma*ell*a1/E * I
    return w, sigma


def error_L2(w_lf, sigma_lf, sigma_czm, wmax, sigma_c, N):
    # The parametric response must cover the integration interval.
    if not (np.all(np.isfinite(w_lf)) and np.all(np.isfinite(sigma_lf))):
        return np.inf
    if np.any(w_lf < -1e-12):
        return np.inf
    w, indices = np.unique(w_lf, return_index=True)
    if w[-1] < wmax:
        return np.inf
    w_grid = np.linspace(0, wmax, N)
    delta = (np.interp(w_grid, w, sigma_lf[indices]) - sigma_czm(w_grid))/sigma_c
    return np.trapezoid(delta**2, w_grid)/wmax


def plot_fit(w_lf, sigma_lf, w, sigma, xi, p, law, filename, xmax, sigma_c):
    plt.figure(figsize=(10, 7))
    plt.rcParams.update({'font.size': 20})
    plt.plot(w_lf, sigma_lf, linewidth=2, color='green',
             label=fr'LF-CZM : $(\xi,p)$=({xi:.2g}, {p:.1f})')
    plt.plot(w, sigma, ':', linewidth=2, color='red', label=f'CZM {law}')
    plt.xlabel(r'$\mathrm{w}$')
    plt.ylabel(r'$\sigma$')
    plt.xlim(0, xmax)
    plt.ylim(0, 1.2*sigma_c)
    plt.grid(True)
    plt.legend()
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    folder = Path(__file__).parent / 'Fig_fit'
    folder.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(folder / filename, dpi=600)
    plt.show()
    plt.close()
