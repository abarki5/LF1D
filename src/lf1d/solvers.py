"""
=====================================================================
   Lip-field damage model - LF-CZM model
       >> Problem and solver module:
           o PETSc/SNES displacement problem
           o PETSc/SNES local damage problem
           o CasADi/IPOPT non-local 1D damage problem
=====================================================================
@code contributors:
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)

@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.9.0
"""
import numpy as np
import ufl
from dolfinx import fem, la
from petsc4py import PETSc

try:
    import casadi as ca
    HAVE_CASADI = True
except ImportError:
    ca = None
    HAVE_CASADI = False

# PETSc / SNES solver
class SNESProblem:
    def __init__(self, F, u, bcs, J=None):
        V = u.function_space
        du = ufl.TrialFunction(V)
        self.L = fem.form(F)
        if J is None:
            self.a = fem.form(ufl.derivative(F, u, du))
        else:
            self.a = fem.form(J)
        self.bcs = bcs
        self._F, self._J = None, None
        self.u = u

    def F(self, snes, x, F):
        """Assemble residual vector."""
        x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        x.copy(self.u.x.petsc_vec)
        self.u.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        with F.localForm() as f_local:
            f_local.set(0.0)
        fem.petsc.assemble_vector(F, self.L)
        fem.petsc.apply_lifting(F, [self.a], bcs=[self.bcs], x0=[x], alpha=-1.0)
        F.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        fem.petsc.set_bc(F, self.bcs, x, -1.0)

    def J(self, snes, x, J, P):
        """Assemble Jacobian matrix."""
        J.zeroEntries()
        fem.petsc.assemble_matrix(J, self.a, bcs=self.bcs)
        J.assemble()

def configure_snes_solver(solver, options, disp_config=False):
    """
    Configure a PETSc SNES solver with the specified options.

    Parameters:
        - solver: Instance of PETSc.SNES to configure.
        - options: Dictionary containing the options to set up the solver.
    """
    opts = PETSc.Options()
    for key, value in options.items():
        opts[key] = value
    solver.setFromOptions()
    if disp_config:
        print(solver.view())
    return solver


class DisplacementSNES:
    """FEniCSx/PETSc SNES solver for the displacement problem."""

    def __init__(self, *, total_energy, u, Vdisp, dx, bcs, options, disp_config=False):
        self.u = u

        du = ufl.TrialFunction(Vdisp)
        v = ufl.TestFunction(Vdisp)

        residual = ufl.derivative(total_energy * dx, u, v)
        jacobian = ufl.derivative(residual, u, du)

        self.problem = SNESProblem(residual, u, bcs, J=jacobian)
        self.residual_vector = la.create_petsc_vector(Vdisp.dofmap.index_map, Vdisp.dofmap.index_map_bs)
        self.jacobian_matrix = fem.petsc.create_matrix(self.problem.a)

        self.solver = configure_snes_solver(PETSc.SNES().create(), options, disp_config=disp_config)
        self.solver.setFunction(self.problem.F, self.residual_vector)
        self.solver.setJacobian(self.problem.J, self.jacobian_matrix)

    def solve(self):
        self.solver.solve(None, self.u.x.petsc_vec)
        self.u.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)


class DamageLocalSNES:
    """FEniCSx/PETSc SNES solver for the constrained local damage problem."""

    def __init__(self, *, total_energy, d, Vdam, dx, bcs, d_min, d_max, options, disp_config=False):
        self.d = d

        dd = ufl.TrialFunction(Vdam)
        q = ufl.TestFunction(Vdam)

        residual = ufl.derivative(total_energy * dx, d, q)
        jacobian = ufl.derivative(residual, d, dd)

        self.problem = SNESProblem(residual, d, bcs, J=jacobian)

        self.d_min = d_min
        self.d_max = d_max

        self.residual_vector = la.create_petsc_vector(Vdam.dofmap.index_map, Vdam.dofmap.index_map_bs)
        self.jacobian_matrix = fem.petsc.create_matrix(self.problem.a)

        self.solver = configure_snes_solver(PETSc.SNES().create(), options, disp_config=disp_config)
        self.solver.setFunction(self.problem.F, self.residual_vector)
        self.solver.setJacobian(self.problem.J, self.jacobian_matrix)
        self.solver.setVariableBounds(self.d_min.x.petsc_vec, self.d_max.x.petsc_vec)

    def solve(self, line_search="basic"):
        self.solver.getLineSearch().setType(line_search)
        self.solver.solve(None, self.d.x.petsc_vec)
        self.d.x.scatter_forward()
        self.d.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        return self.solver.getConvergedReason()

# CasADi / IPOPT solver for the 1D Lip-field damage problem
def create_mass_weights(V2, dx):
    """Assemble and return the DG0 integration weights."""
    one = fem.Function(V2)
    v = ufl.TestFunction(V2)
    one.x.array[:] = 1.0
    one.x.scatter_forward()
    m_ufl = ufl.inner(one, v) * dx
    return fem.assemble_vector(fem.form(m_ufl)).array

class DamageNonlocalCasadi1D:
    """CasADi/IPOPT solver for the 1D Lip-field damage problem.

    The class centralises the 1D Lipschitz envelopes, sparse linear
    Lipschitz constraints, CasADi objective construction and IPOPT solve.
    """

    def __init__(self, *, Vdam, dx, l, h, Gc, c, xi, pp, a1, a2, a3, a4, logger, kappa=1e-8):
        if not HAVE_CASADI:
            raise RuntimeError("CasADi is required for the Lip-field damage solver.")

        self.mass_weights = np.asarray(create_mass_weights(Vdam, dx), dtype=float)
        self.l = float(l)
        self.h = float(h)
        self.Gc = float(Gc)
        self.c = float(c)
        self.xi = float(xi)
        self.pp = float(pp)
        self.a1 = float(a1)
        self.a2 = float(a2)
        self.a3 = float(a3)
        self.a4 = float(a4)
        self.kappa = float(kappa)
        self.logger = logger

    @property
    def h_over_l(self):
        return self.h / self.l

    def pi_lower(self, d_array):
        """Compute the lower 1D Lipschitz envelope in O(N)."""
        d_array = np.asarray(d_array, dtype=float)
        N = len(d_array)
        if N == 0:
            return np.array([], dtype=float)

        out = np.empty(N, dtype=float)
        prev = float("inf")
        for i in range(N):
            prev = min(prev + self.h_over_l, d_array[i]) if i > 0 else d_array[i]
            out[i] = prev

        prev = float("inf")
        for i in range(N - 1, -1, -1):
            prev = min(prev + self.h_over_l, d_array[i]) if i < N - 1 else d_array[i]
            if prev < out[i]:
                out[i] = prev
        return out

    def pi_upper(self, d_array):
        """Compute the upper 1D Lipschitz envelope in O(N)."""
        d_array = np.asarray(d_array, dtype=float)
        N = len(d_array)
        if N == 0:
            return np.array([], dtype=float)

        out = np.empty(N, dtype=float)
        prev = float("-inf")
        for i in range(N):
            prev = max(prev - self.h_over_l, d_array[i]) if i > 0 else d_array[i]
            out[i] = prev

        prev = float("-inf")
        for i in range(N - 1, -1, -1):
            prev = max(prev - self.h_over_l, d_array[i]) if i < N - 1 else d_array[i]
            if prev > out[i]:
                out[i] = prev
        return out

    def build_lipschitz_constraints(self, d_reduce, d_full, idx, both_sides=True):
        """Build sparse linear constraints encoding |d[i+1]-d[i]| <= h/l."""
        idx = np.asarray(idx, dtype=int)
        d_full = np.asarray(d_full, dtype=float)
        global_to_local = {int(g): i for i, g in enumerate(idx)}

        N = int(len(d_full))
        nvar = int(len(idx))
        seen_pairs = set()
        rows, cols, vals, b = [], [], [], []

        def _add_row(coeffs, rhs):
            row = len(b)
            for col, value in coeffs:
                rows.append(row)
                cols.append(int(col))
                vals.append(float(value))
            b.append(float(rhs))

        for gi in idx:
            i_loc = global_to_local[int(gi)]
            neighbours = [int(gi) + 1]
            if both_sides:
                neighbours.append(int(gi) - 1)

            for gj in neighbours:
                if gj < 0 or gj >= N:
                    continue

                if gj in global_to_local:
                    key = (min(int(gi), int(gj)), max(int(gi), int(gj)))
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)

                    j_loc = global_to_local[int(gj)]
                    _add_row([(i_loc, +1.0), (j_loc, -1.0)], self.h_over_l)
                    _add_row([(j_loc, +1.0), (i_loc, -1.0)], self.h_over_l)
                else:
                    vj = float(d_full[gj])
                    _add_row([(i_loc, +1.0)], vj + self.h_over_l)
                    _add_row([(i_loc, -1.0)], self.h_over_l - vj)

        if len(b) == 0:
            return ca.MX.zeros(0, 1)

        spA = ca.Sparsity.triplet(len(b), nvar, rows, cols)
        r_ccs, c_ccs = spA.get_triplet()
        vmap = {(int(r), int(c)): float(v) for r, c, v in zip(rows, cols, vals)}
        vals_ordered = [vmap[(int(r), int(c))] for r, c in zip(r_ccs, c_ccs)]

        A = ca.DM(spA, vals_ordered)
        b_dm = ca.DM(b)
        if b_dm.size2() != 1:
            b_dm = ca.reshape(b_dm, b_dm.numel(), 1)

        return A @ d_reduce - b_dm

    def _build_objective(self, x_ca, psi0_ca, mass_weights):
        z_ca = x_ca
        M_ca = ca.DM(np.asarray(mass_weights, dtype=float))

        frac1 = (1 - z_ca**2) ** self.pp
        P_d = 1 + self.a2 * z_ca + self.a2 * self.a3 * z_ca**2 + self.a2 * self.a3 * self.a4 * z_ca**3
        Q_d = self.a1 * z_ca * P_d
        frac2 = frac1 + Q_d

        elastic_density = ((frac1 / frac2) * (1 - self.kappa) + self.kappa) * psi0_ca
        fracture_density = self.Gc / self.c / self.l * (self.xi * z_ca + (1 - self.xi) * z_ca**2)
    
        return ca.dot(elastic_density + fracture_density, M_ca)

    def _ipopt_options(self, *, max_iter):
        return {
            "ipopt": {
                "tol": 1e-8,
                "acceptable_tol": 1e-6,
                "acceptable_iter": 5,
                "constr_viol_tol": 1e-6,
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

        sol = solver_ca(x0=ca.DM(np.asarray(x0, dtype=float)),
                        lbx=ca.DM(np.asarray(lbx, dtype=float)),
                        ubx=ca.DM(np.asarray(ubx, dtype=float)),
                        lbg=lbg_ca,
                        ubg=ubg_ca,
                        p=ca.DM(np.asarray(psi0_full, dtype=float)[idx]))
        return np.array(sol["x"]).squeeze()

    def solve_reduced(self, *, d_local, psi0, envelope_atol=None):
        """Solve only the free part identified by the Lipschitz envelopes."""
        d_local = np.asarray(d_local, dtype=float)
        psi0 = np.asarray(psi0, dtype=float)

        pi_lower_value = self.pi_lower(d_local)
        pi_upper_value = self.pi_upper(d_local)

        if envelope_atol is None:
            envelope_atol = max(1e-12, 1e-3 * self.h_over_l)

        diff_idx = np.nonzero(~np.isclose(pi_lower_value, pi_upper_value, rtol=1e-8, atol=envelope_atol))[0]

        if len(diff_idx) == 0:
            self.logger.info("The solution of local damage problem is equal to the non local one.")
            return d_local.copy(), diff_idx

        self.logger.info("[Solving non-local damage equation...]")
        self.logger.info(f"Number of free variables in the damage problem: {len(diff_idx)}")

        x0 = 0.5 * (pi_lower_value[diff_idx] + pi_upper_value[diff_idx])
        d_reduced = self._solve_problem(idx=diff_idx,
                                        d_full=d_local,
                                        psi0_full=psi0,
                                        lbx=pi_lower_value[diff_idx],
                                        ubx=pi_upper_value[diff_idx],
                                        x0=x0,
                                        max_iter=5000)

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

        d_new = self._solve_problem(idx=idx,
                                    d_full=d_current,
                                    psi0_full=psi0,
                                    lbx=np.asarray(d_min, dtype=float),
                                    ubx=np.asarray(d_max, dtype=float),
                                    x0=d_current,
                                    max_iter=2000)        
        self.logger.info("Damage problem solved with CasADi-IPOPT.")
        return d_new

    def max_lipschitz_jump(self, d_array):
        d_array = np.asarray(d_array, dtype=float)
        if len(d_array) < 2:
            return 0.0
        return float(np.max(np.abs(np.diff(d_array))))