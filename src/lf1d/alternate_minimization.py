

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
@FeniCSx Version:   0.12.0
"""

import numpy as np
from petsc4py import PETSc


def alternate_minimization(u, d, *, uold, dold, d_min, d_max, Vdam, uL, E, sigc, DeltaU, L, centre, disp_solver, dam_solver, lip_solver, reduce_lf, logger, tol, max_iter, expr_Psi0, Psi0_P):
    """Solve the coupled displacement/damage problem by alternate minimization."""

    iteration = 1
    error = float("inf")
    dam_max = 0.0
    err_u_linf = float("inf")
    err_d_linf = float("inf")

    u_vec, d_vec = u.x.petsc_vec, d.x.petsc_vec
    uold_vec, dold_vec = uold.x.petsc_vec, dold.x.petsc_vec
    du_vec, dd_vec = u_vec.duplicate(), d_vec.duplicate()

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
        logger.info("[Solving displacement equation...]")
        disp_solver.solve()

        # ---- Elastic driving energy
        Psi0_P.interpolate(expr_Psi0)
        psi0 = Psi0_P.x.array.copy()

        # ---- Trigger localization with a Lip-admissible profile
        crit_u = float(sigc.value) / float(E.value) * float(L)
        if (np.isclose(float(uL.value), crit_u + float(DeltaU), rtol=0.0, atol=float(DeltaU)*0.1) and dam_max < 0.1):
            dini = 1.1*d_vec.max()[1]
            x = Vdam.tabulate_dof_coordinates()[:, 0]
            d_ini = np.maximum(0.0, dini - np.abs(x-centre)/lip_solver.l)
            d_min.x.array[:] = np.maximum(d_min.x.array, d_ini)
            d.x.array[:] = np.maximum(d.x.array, d_min.x.array)
            logger.info(f"Lip-admissible localization profile: d(a) = {dini:.6e}")

        d_min.x.scatter_forward()
        d.x.scatter_forward()

        # ---- Damage problem
        if reduce_lf:
            logger.info("[Solving local damage equation...]")
            dam_solver.solve()
            reason = dam_solver.solver.getConvergedReason()
            if reason <= 0:
                raise RuntimeError(f"Local damage solver did not converge: reason={reason}")
            logger.info("Local damage solver converged.")

            d_new, _ = lip_solver.solve_reduced(d_local=d.x.array.copy(), psi0=psi0)
        else:
            d_new = lip_solver.solve_global(d_current=d.x.array.copy(), d_min=d_min.x.array.copy(), d_max=d_max.x.array.copy(), psi0=psi0)
        d.x.array[:] = d_new
        d.x.scatter_forward()

        # ---- Verify Lip-field constraint
        logger.info("[Verifying the Lip condition...]")
        logger.info(f"Max |d_i - d_(i+1)| = {lip_solver.max_lipschitz_jump(d.x.array):.4e} <= h/l = {lip_solver.h_over_l:.4e}")

        # ---- Convergence errors
        du_vec.waxpy(-1.0, uold_vec, u_vec)
        dd_vec.waxpy(-1.0, dold_vec, d_vec)
        err_u_linf = du_vec.norm(PETSc.NormType.NORM_INFINITY)
        err_d_linf = dd_vec.norm(PETSc.NormType.NORM_INFINITY)
        dam_max = d_vec.max()[1]
        error = max(err_u_linf, err_d_linf)

        logger.info(f"Iteration: {iteration}, Error Linf: {error:.6e}, dam_max: {dam_max:.6e}")

        if np.isnan(error) or np.isinf(error):
            raise RuntimeError(f"[Error] Computation failed: ERROR became NaN or inf at iteration {iteration}.")

        u_vec.copy(uold_vec)
        d_vec.copy(dold_vec)
        iteration += 1

    if iteration >= max_iter and error > tol:
        logger.warning(f"{'-' * 80}")
        logger.warning(f"Reached maximum iterations ({max_iter}) without convergence. Final error: {error:.6e}")

    du_vec.destroy()
    dd_vec.destroy()
    return error, err_u_linf, err_d_linf, iteration
