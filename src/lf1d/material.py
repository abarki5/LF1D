"""
=====================================================================
   Lip-field damage model - LF-CZM model
       >> Material module:
           o 1D constitutive relations
           o LF-CZM constitutive function
=====================================================================

@code contributors:
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)

@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.12.0
"""

from dataclasses import dataclass, field

import ufl


@dataclass
class LFCZM_Material:
    """Cohesive-zone Lip-field material model for the 1D formulation."""

    E: float
    Gc: float
    sigc: float
    l: float
    czm_type: str = "Linear_softening"
    kappa: float = 1e-8

    xi: float = field(init=False)
    c: float = field(init=False)
    pp: float = field(init=False)
    a1: float = field(init=False)
    a2: float = field(init=False)
    a3: float = field(init=False)
    a4: float = field(init=False)
    l_ch: float = field(init=False)
    l_max: float = field(init=False)

    def __post_init__(self):
        self.E = float(self.E)
        self.Gc = float(self.Gc)
        self.sigc = float(self.sigc)
        self.l = float(self.l)
        self.kappa = float(self.kappa)

        self.l_ch = self.E * self.Gc / self.sigc**2
        self.l_max = self._compute_l_max()
        self._check_practical_convexity()

        self.xi, self.c, self.pp, self.a1, self.a2, self.a3, self.a4 = self._compute_lf_parameters()


    def _compute_l_max(self):
        """Return the practical convexity upper bound for the Lip-field length."""
        factors = {"Linear_softening": 1.08,
                   "Cornelissen_softening": 0.44,
                   "Exponential_softening": 0.69,
                   "Hyperbolic_softening": 0.54}
        if self.czm_type not in factors:
            raise ValueError(f"Unsupported CZM type: {self.czm_type}")

        return factors[self.czm_type] * self.l_ch

    def _check_practical_convexity(self):
        """Validate the practical convexity condition for the Lip-field length."""
        if self.l >= self.l_max:
            raise ValueError(f"The value of l={self.l:.6e} must be less than {self.l_max:.6e}. Computation stopped.")

    def epsilon(self, u):
        """Return the 1D strain."""
        return ufl.grad(u)[0]

    def sigma_0(self, u):
        """Return the undamaged 1D stress."""
        return self.E * self.epsilon(u)

    def alpha(self, d):
        """Return the geometric crack function."""
        return self.xi * d + (1.0 - self.xi) * d**2

    def g(self, d):
        """Return the CZM degradation function."""
        frac1 = (1.0 - d**2) ** self.pp
        p_d = 1.0 + self.a2 * d + (self.a2 * self.a3) * d**2 + (self.a2 * self.a3 * self.a4) * d**3
        q_d = self.a1 * d * p_d
        frac2 = frac1 + q_d
        return (frac1 / frac2) * (1.0 - self.kappa) + self.kappa

    def sigma(self, u, d):
        """Return the damaged 1D stress."""
        return self.g(d) * self.sigma_0(u)

    def psi0(self, u):
        """Return the undamaged elastic energy density."""
        return 0.5 * self.E * self.epsilon(u) ** 2

    def _compute_lf_parameters(self):
        """Compute and return the Lip-field CZM parameters."""
        if self.czm_type == "Linear_softening":
            wc = 2.0 * self.Gc / self.sigc
            k0 = -(self.sigc**2) / (2.0 * self.Gc)
            xi = 1.0
            pp = 2.0

        elif self.czm_type == "Exponential_softening":
            wc = None
            k0 = -(self.sigc**2) / self.Gc
            xi = 19.0 / 20.0
            pp = 5.0 / 2.0

        elif self.czm_type == "Hyperbolic_softening":
            wc = None
            k0 = -2.0 * self.sigc**2 / self.Gc
            xi = 9.0 / 10.0
            pp = 4.0

        elif self.czm_type == "Cornelissen_softening":
            wc = 5.1361 * self.Gc / self.sigc
            k0 = -1.3546 * self.sigc**2 / self.Gc
            xi = 0.5
            pp = 2.0

        else:
            raise ValueError(f"Unsupported CZM type: {self.czm_type}")

        c = (xi + 2.0) / 3.0
        a1 = 2.0 * xi * self.E * self.Gc / (self.sigc**2 * c * self.l)
        a2 = 1.0 / xi - 1.0

        if xi != 1.0:
            a3 = -xi / (1.0 - xi) * (4.0 * k0 * xi * self.Gc / (c * self.sigc**2) + pp)
        else:
            a3 = 0.0

        if pp == 2.0 and xi != 1.0 and a2 != 0.0 and a3 != 0.0:
            a4 = (xi * (self.E * wc / (self.l * self.sigc * a1)) ** 2 - (1.0 + a2 + a2 * a3)) / (a2 * a3)
        else:
            a4 = 0.0

        return xi, c, pp, a1, a2, a3, a4
