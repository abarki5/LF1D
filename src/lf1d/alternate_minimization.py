

"""
=====================================================================
   Lip-field damage model - LF-CZM model
       >> Alternate minimization algorithm
=====================================================================

@code contributors:
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)

@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.9.0
"""

import numpy as np
from dolfinx import fem

from .boundary_conditions import BCDam

def alternate_minimization(u, d, *, uold, dold, d_min, d_max, Vdam, uL, E, sigc, DeltaU, L, node_middle, expr_Psi0, Psi0_P, disp_solver, dam_solver, lip_solver, reduce_lf, logger, tol, max_iter):
    """Solve the coupled displacement/damage problem by alternate minimization."""

    iteration = 1
    error = float("inf")
    dam_max = 0.0
    err_u_linf = float("inf")
    err_d_linf = float("inf")

    logger.info(f"{'=' * 80}")
    logger.info(f"Starting alternating minimization with tol = {tol}, max_iter = {max_iter}")
    logger.info(f"{'=' * 80}")

    while iteration < max_iter:
        if error < tol:
            logger.info(f"{'-' * 80}")
            logger.info(f"Converged after {iteration} iterations with error {error:.6e}")
            break

        logger.info(f"{'-' * 80}")
        logger.info(f"----- Iteration: {iteration} -----")
        logger.info(f"{'-' * 80}")

        # ---- Displacement problem
        try:
            logger.info("[Solving displacement equation...]")
            disp_solver.solve()
        except RuntimeError as exc:
            logger.warning(f"Displacement solver did not converge at iteration {iteration}: {exc}")

        # ---- Elastic energy density for the damage problem
        Psi0_P.interpolate(expr_Psi0)

        # ---- Trigger localisation once, about one increment after critical displacement
        crit_u = float(sigc.value) / float(E.value) * float(L)
        if (np.isclose(float(uL.value), crit_u + float(DeltaU), rtol=0.0, atol=float(DeltaU) * 0.1) and dam_max < 0.1):
            dini = np.max(d.x.array) + 0.1 * np.max(d.x.array)
            bc_dmin = []
            bc_dmin = BCDam(Vdam, bc_dmin, dini=dini, coord_condition=node_middle)
            fem.set_bc(d_min.x.array, bc_dmin)
            fem.set_bc(d.x.array, bc_dmin)
            logger.info(f"Forced the damage localisation at middle of the bar with a initial value dini = {dini:.6e}")

        # ---- Damage problem
        if reduce_lf:
            try:
                logger.info("[Solving local damage equation...]")
                logger.info("Local damage solver with basic line search.")
                converged_reason = dam_solver.solve(line_search="basic")

                if converged_reason > 0:
                    logger.info("Local damage solver converged with basic line search.")
                else:
                    logger.warning("Local damage solver did not converge with basic line search.")
            except RuntimeError as exc:
                logger.warning(f"Local damage solver did not converge at iteration {iteration} with basic line search: {exc}")

            d_new, _ = lip_solver.solve_reduced(d_local=d.x.array.copy(), psi0=Psi0_P.x.array.copy())
        else:
            d_new = lip_solver.solve_global(d_current=d.x.array.copy(), d_min=d_min.x.array.copy(), d_max=d_max.x.array.copy(), psi0=Psi0_P.x.array.copy())
        d.x.array[:] = d_new

        # ---- Verify Lip-field constraint
        logger.info("[Verifying the Lip condition...]")
        logger.info(f"Max |d_i - d_(i+1)| = {lip_solver.max_lipschitz_jump(d.x.array):.4e} <= h/l = {lip_solver.h_over_l:.4e}")

        # ---- Convergence errors
        err_u_linf = np.max(np.abs(u.x.array - uold.x.array))
        err_d_linf = np.max(np.abs(d.x.array - dold.x.array))
        dam_max = np.max(d.x.array)
        error = max(err_u_linf, err_d_linf)

        logger.info(f"Iteration: {iteration}, Error Linf: {error:.6e}, dam_max: {dam_max:.6e}")

        if np.isnan(error) or np.isinf(error):
            raise RuntimeError(f"[Error] Computation failed: ERROR became NaN or inf at iteration {iteration}.")

        uold.x.array[:] = u.x.array
        dold.x.array[:] = d.x.array
        iteration += 1

    if iteration >= max_iter and error > tol:
        logger.warning(f"{'-' * 80}")
        logger.warning(f"Reached maximum iterations ({max_iter}) without convergence. Final error: {error:.6e}")

    return error, err_u_linf, err_d_linf, iteration