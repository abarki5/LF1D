import numpy as np
from lf_czm import parameters, lf_czm, plot_fit

E = 1.0
Gc = 1.0
sigma_c = 1.0
ell = 0.1

wc = 2*Gc/sigma_c
k0 = -sigma_c**2/(2*Gc)
xi = 1.0
p = 2.0

d = np.linspace(0, 0.99999, 1000)
w = np.linspace(0, 1.5*wc, 1000)
sigma = sigma_c*np.maximum(1 - w/wc, 0)
w_lf, sigma_lf = lf_czm(d, xi, p, k0, wc, E, Gc, sigma_c, ell)

print('c, a1, a2, a3, a4 =', parameters(xi, p, k0, wc, E, Gc, sigma_c, ell))
print('Maximum error =', np.max(np.abs(sigma_lf - sigma_c*(1 - w_lf/wc))))

plot_fit(w_lf, sigma_lf, w, sigma, xi, p, 'linear', 'CZM_lineaire_LF.png', 1.5*wc, sigma_c)
