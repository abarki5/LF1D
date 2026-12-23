"""
=====================================================================
   Lip-field damage model - LF-CZM model
       >> Problem and solver module:
           o CasADi/IPOPT non-local 1D damage problem
=====================================================================
@code contributors:
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)

@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.12.0
"""
import numpy as np
import ufl
from dolfinx import fem
from .lip import pi_lower, pi_upper, free_dofs, max_lipschitz_jump, lip_constraints

import casadi as ca

# CasADi / IPOPT solver for the 1D Lip-field damage problem
def create_mass_weights(Vdam, dx):
    """Assemble the integration weights of the scalar DG0 space."""
    v = ufl.TestFunction(Vdam)
    return fem.assemble_vector(fem.form(v*dx)).array.copy()


class DamageNonlocalCasadi1D:
    """CasADi/IPOPT solver for the 1D Lip-field damage problem.

    The class centralises the 1D Lipschitz envelopes, sparse linear
    Lipschitz constraints, CasADi objective construction and IPOPT solve.
    """

    def __init__(self, *, Vdam, dx, material, h, logger):
        if Vdam.mesh.comm.size != 1:
            raise ValueError("The CasADi/IPOPT solver is sequential.")

        self.mass_weights = create_mass_weights(Vdam, dx)
        self.material = material
        self.l = material.l
        self.h = float(h)
        self.logger = logger

    @property
    def h_over_l(self):
        return self.h / self.l

    def pi_lower(self, d_array):
        return pi_lower(d_array, self.h_over_l)

    def pi_upper(self, d_array):
        return pi_upper(d_array, self.h_over_l)

    def build_lipschitz_constraints(self, d_reduce, d_full, idx, both_sides=True):
        """Use the common Lip inequalities with IPOPT's <= 0 convention."""
        idx = np.asarray(idx, dtype=int)
        d_full = np.asarray(d_full, dtype=float)
        # Preserve the original IPOPT ordering of the constraints.
        edges, seen = [], set()
        for i in idx:
            neighbours = (i+1, i-1) if both_sides else (i+1,)
            for j in neighbours:
                edge = tuple(sorted((i, j)))
                if 0 <= j < len(d_full) and edge not in seen:
                    edges.append((i, j))
                    seen.add(edge)
        (offsets, cols, values), b = lip_constraints(d_full, idx, edges, self.h_over_l)
        if len(b) == 0:
            return ca.MX.zeros(0, 1)

        rows = np.repeat(np.arange(len(b)), np.diff(offsets))
        sparsity = ca.Sparsity.triplet(len(b), len(idx), rows.tolist(), cols.tolist())
        row_ccs, col_ccs = sparsity.get_triplet()
        coefficients = dict(zip(zip(rows, cols), values))
        A = ca.DM(sparsity, [coefficients[r, c] for r, c in zip(row_ccs, col_ccs)])
        return -(A @ d_reduce + ca.DM(b))

    def _build_objective(self, d, psi0, mass_weights):
        material = self.material
        elastic_energy = material.g(d)*psi0
        dissipated_energy = material.Gc/material.c/material.l*material.alpha(d)
        return ca.dot(elastic_energy + dissipated_energy, ca.DM(mass_weights))

    def _ipopt_options(self, *, max_iter):
        return {
            "ipopt": {
                "tol": 1e-12,
                "acceptable_iter": 0,
                "constr_viol_tol": 1e-12,
                "bound_relax_factor": 0.0,
                "jac_d_constant": "yes",
                "hessian_approximation": "exact", # "limited-memory", "exact"
                "warm_start_init_point": "no",
                "mu_strategy": "adaptive",
                "nlp_scaling_method": "gradient-based",
                "linear_solver": "ma57", # mumps, ma86, ma57,
                "print_level": 0,
                "sb": "yes",
                "check_derivatives_for_naninf": "no",
                "max_iter": int(max_iter),
            },
            "print_time": False,
        }

    def _solve_problem(self, *, idx, d_full, psi0_full, lbx, ubx, x0, max_iter):
        idx = np.asarray(idx, dtype=int)
        nvar = int(len(idx))
        if nvar == 0:
            return np.array([], dtype=float)

        x_ca = ca.MX.sym("d", nvar)
        psi0_ca = ca.MX.sym("psiP", nvar)
        energy_ca = self._build_objective(x_ca, psi0_ca, self.mass_weights[idx])
        g_ca = self.build_lipschitz_constraints(x_ca, d_full, idx, both_sides=True)

        nlp_ca = {"x": x_ca, "f": energy_ca, "g": g_ca, "p": psi0_ca}
        solver_ca = ca.nlpsol("solver", "ipopt", nlp_ca, self._ipopt_options(max_iter=max_iter))

        ng_ca = int(g_ca.size1())
        lbg_ca = -ca.inf * ca.DM.ones(ng_ca)
        ubg_ca = ca.DM.zeros(ng_ca)

        sol = solver_ca(x0=ca.DM(np.asarray(x0, dtype=float)), lbx=ca.DM(np.asarray(lbx, dtype=float)), ubx=ca.DM(np.asarray(ubx, dtype=float)), lbg=lbg_ca, ubg=ubg_ca, p=ca.DM(np.asarray(psi0_full, dtype=float)[idx]))

        stats = solver_ca.stats()
        if not stats["success"]:
            raise RuntimeError(f"IPOPT did not converge: {stats['return_status']}")
        result = np.asarray(sol["x"]).ravel()
        if not np.all(np.isfinite(result)):
            raise RuntimeError("IPOPT returned a non-finite damage field.")
        return result

    def solve_reduced(self, *, d_local, psi0, envelope_atol=None):
        """Solve only the free part identified by the Lipschitz envelopes."""
        d_local = np.asarray(d_local, dtype=float)
        psi0 = np.asarray(psi0, dtype=float)

        pi_lower_value = self.pi_lower(d_local)
        pi_upper_value = self.pi_upper(d_local)

        diff_idx = free_dofs(pi_lower_value, pi_upper_value, self.h_over_l, envelope_atol)

        if len(diff_idx) == 0:
            self.logger.info("The solution of local damage problem is equal to the non local one.")
            return d_local.copy(), diff_idx

        self.logger.info("[Solving non-local damage equation...]")
        self.logger.info(f"Number of free variables in the damage problem: {len(diff_idx)}")

        x0 = 0.5 * (pi_lower_value[diff_idx] + pi_upper_value[diff_idx])
        d_reduced = self._solve_problem(idx=diff_idx, d_full=d_local, psi0_full=psi0, lbx=pi_lower_value[diff_idx], ubx=pi_upper_value[diff_idx], x0=x0, max_iter=5000)

        d_new = d_local.copy()
        d_new[diff_idx] = d_reduced
        self.logger.info("Non local damage problem solved with CasADi-IPOPT.")
        return d_new, diff_idx

    def solve_global(self, *, d_current, d_min, d_max, psi0):
        """Solve the full 1D constrained damage problem with CasADi/IPOPT."""
        d_current = np.asarray(d_current, dtype=float)
        idx = np.arange(len(d_current), dtype=int)

        self.logger.info("Not use the reduction of the LF problem.")
        self.logger.info("[Solving damage equation...]")
        self.logger.info(f"CasADi solver built (no cache) size={len(idx)}")

        d_new = self._solve_problem(idx=idx, d_full=d_current, psi0_full=psi0,lbx=np.asarray(d_min, dtype=float), ubx=np.asarray(d_max, dtype=float), x0=d_current, max_iter=2000)

        self.logger.info("Damage problem solved with CasADi-IPOPT.")
        return d_new

    def max_lipschitz_jump(self, d_array):
        return max_lipschitz_jump(d_array)
