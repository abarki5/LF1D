"""
=====================================================================
   Lip-field damage model -  LF-CZM model
       >> FeniCSx implementation code :
           o Quasi-static simulation
=====================================================================

@code contributors: 
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)
    
@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.9.0
"""
# ---- Import modules and python environment ----
import time
import numpy as np
import basix
import dolfinx.fem.petsc
import ufl

from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import mesh, fem

from lf1d import (LFCZM_Material,
                  BCDisp,
                  DisplacementSNES,
                  DamageLocalSNES,
                  DamageNonlocalCasadi1D,
                  alternate_minimization,
                  PostProcessor,
                  setup_logger)

# ---- Solver parameters
staggered_tol = 1e-8
staggered_maxiter = 2500

disp_rtol = 1e-10
disp_atol = 1e-12
disp_maxiter = 100

dam_rtol = 1e-10
dam_atol = 1e-12
dam_maxiter = 100

# ---- Material
material_properties = {"E": 10000, "Gc": 1, "sigc": 50}

# ---- Lip field 
"""
Lip field damage model :
    - CZM
CZM type:
    - Linear_softening
    - Exponential_softening
    - Hyperbolic_softening
    - Cornelissen_softening
"""
Model = "CZM"
CZM_Type = 'Linear_softening'

# Damage problem parameter
Reduce_LF = True

# ---- Mesh
L = 1.0
lc = 0.1
Ratio = 500

# ---- Loading
DeltaU = 1e-3
Umax = 0.041

# ---- Output
Format_file = "xdmf" # Results format: "xdmf" or "pvd"
Nout = 1             # Save ParaView output every Nout increments

# =====================================================================
# Simulation initialization
# =====================================================================
StartPgm = time.perf_counter()

output = PostProcessor(model=Model, czm_type=CZM_Type, base_file="1D_")
logger = setup_logger(output.res_folder)
output.backup_script(__file__)

logger.info("Starting the simulation with the following configuration:")
logger.info(f"Material properties: {material_properties}")
logger.info(f"Lip-field model: {Model}")

# =====================================================================
# Problem definition
# =====================================================================
"""
   >> Mesh 
"""
# Import mesh and extract relevant information
NEF = int(Ratio/float(lc)) # Number of elements
logger.info(f"Number of elements in the mesh: {NEF}")
msh = mesh.create_interval(MPI.COMM_SELF, NEF, [0.0, L])
n = ufl.FacetNormal(msh)
dx = ufl.Measure("dx", domain=msh)
IDLoad = 1 # ID for the load boundary condition
right_facet = mesh.locate_entities_boundary(msh, msh.topology.dim - 1, lambda x: np.isclose(x[0], L) ) # Right boundary condition
TagLoad = mesh.meshtags(msh, msh.topology.dim - 1, right_facet, IDLoad)
ds = ufl.Measure("ds", domain=msh, subdomain_data=TagLoad) 

"""
   >> Material parameters and Lip-field parameters
"""
# Define and calculate material parameters
E, Gc, sigc = [fem.Constant(msh, PETSc.ScalarType(material_properties[k])) for k in ["E", "Gc", "sigc"]]

l = fem.Constant(msh, PETSc.ScalarType(lc))
material = LFCZM_Material(E=float(E), Gc=float(Gc), sigc=float(sigc), l=float(l), czm_type=CZM_Type, kappa=1e-8)

xi, c, pp, a1, a2, a3, a4 = material.xi, material.c, material.pp, material.a1, material.a2, material.a3, material.a4
logger.info(
    f"Lip-field parameters: CZM_law = {material.czm_type}, "
    f"xi = {material.xi}, c = {material.c:.6e}, pp = {material.pp}, "
    f"a1 = {material.a1:.6e}, a2 = {material.a2:.6e}, "
    f"a3 = {material.a3:.6e}, a4 = {material.a4:.6e}, "
    f"l_ch = {material.l_ch:.6e}, l_max = {material.l_max:.6e}, "
    f"l = {material.l:.6e}"
)

# Uniform element size for the 1D interval mesh
size_element = L / NEF
h_over_l_const = size_element / float(l)
logger.info(f"Element size: h = {size_element:.6e}, h/l = {h_over_l_const:.6e}")

"""
   >> FEM FEniCSx
"""
# ---- Function spaces
# Displacement at nodes
FE_node = basix.ufl.element("Lagrange", msh.topology.cell_name(), degree=1)
Vdisp = fem.functionspace(msh, FE_node)

# Damage at integration points
FE_gauss = basix.ufl.element("DG", msh.topology.cell_name(), degree=0)
Vdam = fem.functionspace(msh, FE_gauss)

# Function space for stress and strain post-processing
V_gauss = fem.functionspace(msh, FE_gauss)


# ---- Primary fields
u = fem.Function(Vdisp, name="Displacement")
d = fem.Function(Vdam, name="Damage")

uold = fem.Function(Vdisp)
dold = fem.Function(Vdam)

# Cell-wise (DG0) elastic energy density used as input for the non-local CasADi step
Psi0_P = fem.Function(Vdam, name="Psi0_P")

# Log information about the degrees of freedom and field sizes
logger.info(f"Number of degrees of freedom in Vdisp: {Vdisp.dofmap.index_map.size_global}")
logger.info(f"Shape of u: {len(u.x.array)}")
logger.info(f"Number of degrees of freedom in Vdam (DG0 on msh): {Vdam.dofmap.index_map.size_global}")
logger.info(f"Shape of d (DG0): {len(d.x.array)}")

"""
   >> Boundary conditions and loading
"""
# --- Body force
b = fem.Constant(msh, PETSc.ScalarType(0.0))

# --- Imposed displacement
Ninc = int(Umax / DeltaU)
loads = np.linspace(0, Umax, Ninc + 1)
logger.info(f"Ninc = {Ninc}, DeltaU = {DeltaU:.3e}")

# --- Displacement boundary values
uF = fem.Constant(msh, PETSc.ScalarType(0.0))
uL = fem.Constant(msh, PETSc.ScalarType(0.0))

# --- Displacement boundary conditions
bc_u = []
node_left = lambda x: np.isclose(x[0], 0.0)
node_right = lambda x: np.isclose(x[0], L)

bc_u = BCDisp(Vdisp, bc_u, coord_condition=node_left, ux=uF)
bc_u = BCDisp(Vdisp, bc_u, coord_condition=node_right, ux=uL)

# --- Damage boundary conditions
bc_dam = []
bc_dmin = []
# node_middle is defined to locate the node at the center of the bar for damage localization
coords_dam = Vdam.tabulate_dof_coordinates()[:, 0]
idx_centre = np.argmin(np.abs(coords_dam - L / 2.0))
logger.info(f"Indice of the node at the center: {idx_centre}, coordinate: {coords_dam[idx_centre]:.6e}")
def node_middle(x):
    return np.isclose(x[0], coords_dam[idx_centre])


"""
   >> Variational formulation
"""
# ---- Energies
PsiP, PsiN = material.psi0(u), 0
elastic_energy = material.g(d) * PsiP + PsiN
dissipated_energy = Gc / c / l * material.alpha(d)
external_work = ufl.inner(b, u)
total_energy = elastic_energy + dissipated_energy

# Cell-wise interpolation of the undamaged elastic energy for the CasADi solver
expr_Psi0 = fem.Expression(PsiP, Vdam.element.interpolation_points())


# ---- Displacement problem
# Displacement solver parameters
DispSolver_parameters = {
    "snes_type": "ksponly",
    "snes_atol": disp_atol,
    "snes_rtol": disp_rtol,
    "snes_max_it": disp_maxiter,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "snes_monitor": None,
    "snes_converged_reason": None,
    "snes_error_if_not_converged": True,
}

DispSolver = DisplacementSNES(total_energy=total_energy,
                                u=u,
                                Vdisp=Vdisp,
                                dx=dx,
                                bcs=bc_u,
                                options=DispSolver_parameters)

# ---- Damage problems
# Damage bounds
d_min = fem.Function(Vdam, name="Lower bound")
d_min.x.array[:] = 0.0
d_max = fem.Function(Vdam, name="Upper bound")
d_max.x.array[:] = 1.0

# Damage solver parameters
DamSolver_parameters = {
    "snes_type": "vinewtonrsls",
    "snes_linesearch_type": "basic",
    "snes_atol": dam_atol,
    "snes_rtol": dam_rtol,
    "snes_max_it": dam_maxiter,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "snes_monitor": None,
    "snes_converged_reason": None,
    "snes_error_if_not_converged": False,
}

# Local damage problem
DamSolver = DamageLocalSNES(total_energy=total_energy,
                            d=d,
                            Vdam=Vdam,
                            dx=dx,
                            bcs=bc_dam,
                            d_min=d_min,
                            d_max=d_max,
                            options=DamSolver_parameters)


# Non-local Lip-field damage problem
lip_solver = DamageNonlocalCasadi1D(Vdam=Vdam,
                                    dx=dx,
                                    l=float(l),
                                    h=float(size_element),
                                    Gc=float(Gc),
                                    c=float(c),
                                    xi=float(xi),
                                    pp=float(pp),
                                    a1=float(a1),
                                    a2=float(a2),
                                    a3=float(a3),
                                    a4=float(a4),
                                    logger=logger)

# =====================================================================
# Simulation
# =====================================================================
"""
   >> Results initialization
"""
output.initialize_results_file(msh, Format_file)

"""
   >> Loading loop
"""
for (Incr, t) in enumerate(loads):
    logger.info(f"{'='*80}")
    logger.info(f'>> Increment {Incr + 1}/{len(loads)} | Applied Displacement: {t:.6e}')
    logger.info(f"{'='*80}")

    # Update Dirichlet boundary conditions
    uL.value = t
    
    # Update the irreversibility condition
    d_min.x.array[:] = d.x.array
        
    # Solve the alternate minimization
    try:
        start = time.perf_counter()
        ERROR, err_u_Linf, err_d_Linf, iter = alternate_minimization(u,
                                                                     d,
                                                                     uold=uold,
                                                                     dold=dold,
                                                                     d_min=d_min,
                                                                     d_max=d_max,
                                                                     Vdam=Vdam,
                                                                     uL=uL,
                                                                     E=E,
                                                                     sigc=sigc,
                                                                     DeltaU=DeltaU,
                                                                     L=L,
                                                                     node_middle=node_middle,
                                                                     expr_Psi0=expr_Psi0,
                                                                     Psi0_P=Psi0_P,
                                                                     disp_solver=DispSolver,
                                                                     dam_solver=DamSolver,
                                                                     lip_solver=lip_solver,
                                                                     reduce_lf=Reduce_LF,
                                                                     logger=logger,
                                                                     tol=staggered_tol,
                                                                     max_iter=staggered_maxiter)
        timestep = time.perf_counter() - start
        logger.info(f"{'='*80}")
        logger.info(f"Increment {Incr + 1}: Converged in {iter} iterations, walltime = {timestep:.6f}s")
    except RuntimeError as e:
        logger.error(f"{'='*80}")
        logger.error(f"[Critical Error] Simulation stopped at Increment {Incr + 1}: {e}")
        logger.error(f"{'='*80}")
        break  
    
    # Perform post-processing and data storage
    output.process_increment(Incr,
                             elastic_energy=elastic_energy,
                             dissipated_energy=dissipated_energy,
                             dx=dx,
                             d=d,
                             material=material,
                             u=u,
                             n=n,
                             ds=ds,
                             load_id=IDLoad,
                             uL=uL,
                             err_u_linf=err_u_Linf,
                             err_d_linf=err_d_Linf,
                             error=ERROR,
                             iteration=iter,
                             elapsed_s=timestep)

    # Save results to Paraview files at specified intervals
    if (Incr % Nout) == 0 or Incr == len(loads) - 1:
        output.write_paraview_results(Incr, u=u, d=d, material=material, V_gauss=V_gauss)

"""
   >> Finalization
"""
output.close()
logger.info("Paraview file closed.")

# Log total running time
RunningTime = time.perf_counter() - StartPgm
logger.info("Simulation completed")
logger.info(f"Running time (wall) [s]: {RunningTime:.2f}")

# Store the running time in a file
output.write_running_time(RunningTime)

