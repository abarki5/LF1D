import numpy as np
from scipy.optimize import minimize
from lf_czm import parameters, lf_czm, error_L2, plot_fit

E = 1.0
Gc = 1.0
sigma_c = 1.0
ell = 0.1

wc = np.inf
k0 = -2*sigma_c**2/Gc
wmax = 10*Gc/sigma_c


def sigma_czm(w):
    return sigma_c*(1 + sigma_c*w/Gc)**(-2)


def J(x):
    xi, p = x
    if not (0.05 < xi < 0.95 and 2.01 < p < 10):
        return 1e12
    d = np.linspace(0, 0.99999, 2500)
    try:
        w_lf, sigma_lf = lf_czm(d, xi, p, k0, wc, E, Gc, sigma_c, ell)
    except ValueError:
        return 1e12
    return error_L2(w_lf, sigma_lf, sigma_czm, wmax, sigma_c, 2500)


res = minimize(J, x0=[0.5, 4.5], method='Nelder-Mead',
               options={'xatol': 1e-4, 'fatol': 1e-8, 'maxiter': 300})
xi, p = 0.9, 4.0  # Retained values
print(f'xi optimal = {res.x[0]:.6f}, p optimal = {res.x[1]:.6f}, Jmin = {res.fun:.6e}')
print(f'xi retained = {xi}, p retained = {p}, J = {J([xi, p]):.6e}')
print('c, a1, a2, a3, a4 =', parameters(xi, p, k0, wc, E, Gc, sigma_c, ell))

d = np.linspace(0, 0.99999, 1000)
w = np.linspace(0, wmax, 1000)
w_lf, sigma_lf = lf_czm(d, xi, p, k0, wc, E, Gc, sigma_c, ell)
plot_fit(w_lf, sigma_lf, w, sigma_czm(w), xi, p, 'hyperbolic', 'CZM_hyperbolique_LF.png', wmax, sigma_c)
