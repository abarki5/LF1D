"""
=====================================================================
   Lip-field damage model - LF-CZM model
       >> Analytical reference solutions
=====================================================================

@code contributors:
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)

@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.12.0
"""

import numpy as np


def dmax_linear(U, Uc, wc):
    """Maximum damage for the analytical LF-CZM linear solution."""
    U = np.asarray(U, dtype=float)
    dmax = np.zeros_like(U)

    softening = (U > Uc) & (U < wc)
    fully_broken = U >= wc

    dmax[softening] = np.sqrt((U[softening] - Uc) / (wc - Uc))
    dmax[fully_broken] = 1.0
    return dmax


def czm_linear_force(U, E, sigc, Gc, L, A=1.0):
    """Analytical CZM force-displacement response for the linear cohesive law."""
    U = np.asarray(U, dtype=float)
    Uc = sigc * L / E
    wc = 2.0 * Gc / sigc

    force = np.zeros_like(U)
    elastic = U <= Uc
    softening = (U > Uc) & (U < wc)

    force[elastic] = A * E * U[elastic] / L
    force[softening] = A * sigc * (U[softening] - wc) / (Uc - wc)
    return force


def lf_czm_linear_reference(U, E, sigc, Gc, L, A=1.0):
    """Analytical LF-CZM reference for the linear softening law."""
    U = np.asarray(U, dtype=float)
    Uc = sigc * L / E
    wc = 2.0 * Gc / sigc

    dmax = dmax_linear(U, Uc, wc)
    force = np.where(dmax <= 0.0, A * E * U / L, A * sigc * (1.0 - dmax**2))
    dissipated_energy = A * Gc * dmax**2
    return force, dissipated_energy, dmax


def damage_profile(x, ell, x_center, dmax):
    """Triangular analytical LF-CZM damage profile."""
    x = np.asarray(x, dtype=float)
    damage = dmax - np.abs(x - x_center) / ell
    return np.maximum(damage, 0.0)


def sigma_from_dmax(sigc, dmax):
    """Analytical stress-damage relation for the linear LF-CZM law."""
    dmax = np.asarray(dmax, dtype=float)
    return sigc * (1.0 - dmax**2)


def lf_czm_softening_reference(material, L, Umax, A=1.0, n_points=20000):
    """Analytical LF-CZM response parametrized by the maximum damage.

    Closed-form opening integrals for the four parameter sets in the article.
    The damage profile is fully contained in the bar; the response has no snap-back.
    """
    E, Gc, sigc, ell = material.E, material.Gc, material.sigc, material.l
    xi, c, p = material.xi, material.c, material.pp
    a1, a2, a3, a4 = material.a1, material.a2, material.a3, material.a4

    d = np.linspace(0., 1.-1.e-7, n_points)
    t = 1.-d**2
    P = 1. + a2*d + a2*a3*d**2 + a2*a3*a4*d**3
    sigma = sigc*np.sqrt((xi+(1.-xi)*d)*t**p/(xi*P))

    # Opening integral: a1 * int_0^d z*P(z)/(1-z^2)^p dz.
    I1 = (t**(1.-p)-1.)/(2.*(p-1.))
    if p == 2.:
        I2 = d/(2.*t)-0.5*np.arctanh(d)
        I3 = I1+0.5*np.log(t)
        I4 = d+d/(2.*t)-1.5*np.arctanh(d)
    elif p == 2.5:
        I2 = d**3/(3.*t**1.5)
        I3 = I1 - t**(-0.5) + 1.
        I4 = 0.
    elif p == 4.:
        I2 = (-3.*d**5 + 8.*d**3 + 3.*d)/(48.*t**3) - np.arctanh(d)/16.
        I3 = I1 - 0.25*(t**(-2.) - 1.)
        I4 = 0.
    else:
        raise ValueError(f"Unsupported LF-CZM exponent p={p}")
    I = a1*(I1+a2*I2+a2*a3*I3+a2*a3*a4*I4)

    w = 2.*ell*sigma/E*I
    U = L*sigma/E+w
    F = A*sigma
    Ed = A*Gc/c*(xi*d**2+2./3.*(1.-xi)*d**3)

    # Elastic branch before localization.
    U_el = np.linspace(0., L*sigc/E, 300, endpoint=False)
    U = np.r_[U_el, U]
    F = np.r_[A*E*U_el/L, F]
    Ed = np.r_[np.zeros_like(U_el), Ed]
    d = np.r_[np.zeros_like(U_el), d]

    # Finite complete-fracture opening (linear and Cornelissen laws).
    if p == 2.:
        wc = sigc*ell*a1/E*np.sqrt((1.+a2+a2*a3+a2*a3*a4)/xi)
        U = np.r_[U, wc, max(wc, Umax)]
        F = np.r_[F, 0., 0.]
        Ed = np.r_[Ed, A*Gc, A*Gc]
        d = np.r_[d, 1., 1.]

    # Include the requested final displacement.
    F_end, Ed_end, d_end = [np.interp(Umax,U,v) for v in (F,Ed,d)]
    keep = U < Umax
    return np.r_[U[keep],Umax], np.r_[F[keep],F_end], np.r_[Ed[keep],Ed_end], np.r_[d[keep],d_end]


def czm_cornelissen_reference(E, sigc, Gc, L, A, Umax, n_points=10000):
    """Analytical CZM reference for the Cornelissen cohesive law.

    Elastic phase:
        sigma = E U / L, 0 <= U <= Uc.

    Softening phase, parametrized by r = w/wc:
        sigma(r) = sigc * [(1 + eta1**3*r**3)*exp(-eta2*r)
                   - r*(1 + eta1**3)*exp(-eta2)],
        U(r) = L*sigma(r)/E + wc*r,
        F(r) = A*sigma(r).
    """
    eta1 = 3.0
    eta2 = 6.93
    wc = 5.1361 * Gc / sigc
    Uc = sigc * L / E

    U_el = np.linspace(0.0, Uc, 300)
    F_el = A * E * U_el / L

    r = np.linspace(0.0, 1.0, n_points)
    sigma = sigc * ((1.0 + eta1**3 * r**3) * np.exp(-eta2 * r)
                    - r * (1.0 + eta1**3) * np.exp(-eta2))
    U_post = L * sigma / E + wc * r
    F_post = A * sigma

    U = np.concatenate([U_el, U_post])
    F = np.concatenate([F_el, F_post])

    if U[-1] < Umax:
        U = np.concatenate([U, np.array([Umax])])
        F = np.concatenate([F, np.array([0.0])])

    mask = U <= Umax
    return U[mask], F[mask]


def czm_exponential_reference(E, sigc, Gc, L, A, Umax, sigma_min=1e-6, n_points=10000):
    """Analytical CZM reference for the exponential cohesive law.

    Elastic phase:
        sigma = E U / L, 0 <= U <= Uc.

    Softening phase, parametrized by sigma:
        w(sigma) = -Gc/sigc * log(sigma/sigc),
        U(sigma) = L*sigma/E + w(sigma),
        F(sigma) = A*sigma.
    """
    Uc = sigc * L / E

    U_el = np.linspace(0.0, Uc, 300)
    F_el = A * E * U_el / L

    sigma_post = np.linspace(sigc, sigma_min, n_points)
    w_post = -Gc / sigc * np.log(sigma_post / sigc)
    U_post = L * sigma_post / E + w_post
    F_post = A * sigma_post

    U = np.concatenate([U_el, U_post])
    F = np.concatenate([F_el, F_post])
    mask = U <= Umax
    return U[mask], F[mask]


def czm_hyperbolic_reference(E, sigc, Gc, L, A, Umax, sigma_min=1e-6, n_points=10000):
    """Analytical CZM reference for the hyperbolic cohesive law.

    Elastic phase:
        sigma = E U / L, 0 <= U <= Uc.

    Softening phase, parametrized by sigma:
        w(sigma) = Gc/sigc * (sqrt(sigc/sigma) - 1),
        U(sigma) = L*sigma/E + w(sigma),
        F(sigma) = A*sigma.
    """
    Uc = sigc * L / E

    U_el = np.linspace(0.0, Uc, 300)
    F_el = A * E * U_el / L

    sigma_post = np.linspace(sigc, sigma_min, n_points)
    w_post = Gc / sigc * (np.sqrt(sigc / sigma_post) - 1.0)
    U_post = L * sigma_post / E + w_post
    F_post = A * sigma_post

    U = np.concatenate([U_el, U_post])
    F = np.concatenate([F_el, F_post])
    mask = U <= Umax
    return U[mask], F[mask]
