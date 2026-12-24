"""
=====================================================================
   Lip-field damage model - LF-CZM model
       >> Boundary conditions module:
           o Displacement boundary conditions
           o Damage boundary conditions
=====================================================================

@code contributors:
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)

@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.12.0
"""

from dolfinx import fem, mesh

def BCDisp(Vdisp, bc_u, ux=None, coord_condition=None):
    """
    Apply a 1D displacement boundary condition from a geometric selector.

    Args:
        Vdisp: FunctionSpace for displacement
        bc_u: List of boundary conditions (updated in-place)
        ux: Displacement value in x direction
        coord_condition: Function to select DOFs based on geometry (optional)

    Returns:
        Updated list of boundary conditions
    """
    fdim = Vdisp.mesh.topology.dim - 1

    if coord_condition is not None:  # Use coordinates
        if ux is not None:
            boundary_facets = mesh.locate_entities_boundary(Vdisp.mesh, fdim, coord_condition)
            dofs_x = fem.locate_dofs_topological(Vdisp, fdim, boundary_facets)
            bc_u.append(fem.dirichletbc(ux, dofs_x, Vdisp))  # x-component
    else:
        raise ValueError("A coord_condition must be provided.")

    return bc_u
    

def BCDam(Vdam, bc_dam, dini=None, coord_condition=None):
    """
    Apply a damage boundary condition from a geometric selector.

    Args:
        Vdam: FEniCSx scalar FunctionSpace for damage
        bc_dam: List to store the boundary conditions for damage
        dini: Initial damage value to apply on the boundary (optional)
        coord_condition: Function to select DOFs based on geometry (optional)

    Returns:
        Updated list of boundary conditions
    """
    if coord_condition is not None:  # Case 2: Use nodal positions
        dofs_d = fem.locate_dofs_geometrical(Vdam, coord_condition)
        dam_bc = fem.dirichletbc(dini, dofs_d, Vdam)
        bc_dam.append(dam_bc)
    else:
        raise ValueError("A coord_condition must be provided.")

    return bc_dam