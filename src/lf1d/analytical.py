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
    dissipated_energy = Gc * dmax**2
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