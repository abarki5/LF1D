"""
=====================================================================
   Lip-field damage model - LF-CZM model
       >> Post-processing module:
           o Energy and reaction-force extraction
           o ParaView/XDMF result export
           o Simulation script backup
=====================================================================

@code contributors:
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)

@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.9.0
"""

import os
import shutil

import numpy as np
from dolfinx import fem, io
from mpi4py import MPI


class PostProcessor:
    """Manage result storage and field export for the 1D simulation."""

    def __init__(self, *, model, czm_type, base_file="1D_", results_root="./Results"):
        self.base_file = base_file
        self.current_datetime = __import__("datetime").datetime.now().strftime("%Y-%m-%d-%Hh%Mmin%Ssec")
        self.res_folder = os.path.join(results_root,f"LF1D_{model}_{czm_type}_{self.current_datetime}") + os.sep
        os.makedirs(self.res_folder, exist_ok=True)

        self.data = []
        self.paraview_file = None

    def backup_script(self, script_path):
        """Copy the executed simulation script into the results directory."""
        current_file_path = os.path.realpath(script_path)
        file_name, file_extension = os.path.splitext(current_file_path)
        new_file_name = f"{file_name}_{self.current_datetime}{file_extension}"

        shutil.copy(current_file_path, new_file_name)
        shutil.move(new_file_name, self.res_folder)

    def initialize_results_file(self, msh, format_file):
        """Initialize the ParaView/XDMF output file and write the mesh."""
        if format_file == "xdmf":
            res_file = f"{self.res_folder}{self.base_file}msh.xdmf"
            self.paraview_file = io.XDMFFile(MPI.COMM_WORLD, res_file, "w")
            self.paraview_file.write_mesh(msh)
        elif format_file == "pvd":
            res_file = f"{self.res_folder}{self.base_file}msh.pvd"
            self.paraview_file = io.VTKFile(MPI.COMM_WORLD, res_file, "a")
        else:
            raise ValueError(f"Unsupported output format: {format_file}")

    def process_increment(
        self,
        incr,
        *,
        elastic_energy,
        dissipated_energy,
        dx,
        d,
        material,
        u,
        n,
        ds,
        load_id,
        uL,
        err_u_linf,
        err_d_linf,
        error,
        iteration,
        elapsed_s,
    ):
        """Compute and save scalar results for one load increment."""
        local_energies = np.array([fem.assemble_scalar(fem.form(elastic_energy * dx)),
                                   fem.assemble_scalar(fem.form(dissipated_energy * dx))])
        global_energies = np.zeros(2)
        MPI.COMM_WORLD.Allreduce(local_energies, global_energies, op=MPI.SUM)
        elastic_energy_value, surface_energy_value = global_energies
        total_energy_value = global_energies.sum()

        temp_data = np.zeros(14)
        temp_data[0] = incr
        temp_data[1] = elastic_energy_value
        temp_data[2] = surface_energy_value
        temp_data[3] = total_energy_value

        d_vals = d.x.array.copy()
        local_min = np.array([np.min(d_vals)])
        global_min = np.zeros(1)
        MPI.COMM_WORLD.Allreduce(local_min, global_min, op=MPI.MIN)

        local_max = np.array([np.max(d_vals)])
        global_max = np.zeros(1)
        MPI.COMM_WORLD.Allreduce(local_max, global_max, op=MPI.MAX)

        temp_data[4] = global_min[0]
        temp_data[5] = global_max[0]

        stress = material.sigma_0(u)
        force = stress * n[0]
        local_values = np.array([fem.assemble_scalar(fem.form(u * ds(load_id))),
                                 fem.assemble_scalar(fem.form(force * ds(load_id)))])
        global_values = np.zeros(2)
        MPI.COMM_WORLD.Allreduce(local_values, global_values, op=MPI.SUM)
        _, force_x = global_values

        temp_data[7] = uL.value
        temp_data[8] = force_x
        temp_data[9] = err_u_linf
        temp_data[10] = err_d_linf
        temp_data[11] = error
        temp_data[12] = iteration
        temp_data[13] = float(elapsed_s)

        header = ("Increment \t ElasticEnergy \t FractureEnergy \t TotalEnergy \t "
                  "dmin \t dmax \t PotElastic \t Ux \t Fx \t error_u \t error_d \t "
                  "error_max \t number_iteration \t Timestep")

        if MPI.COMM_WORLD.rank == 0:
            self.data.append(temp_data)
            np.savetxt(os.path.join(self.res_folder, "1D.data"), self.data, delimiter="\t", header=header, comments="")

    def write_paraview_results(self, incr, *, u, d, material, V_gauss):
        """Write displacement, damage, stress and strain fields."""
        if self.paraview_file is None:
            raise RuntimeError("Results file must be initialized before writing fields.")

        u.name = "Displacement"
        d.name = "Damage"
        self.paraview_file.write_function(u, incr)
        self.paraview_file.write_function(d, incr)

        sig_exp = fem.Expression(material.sigma(u, d), V_gauss.element.interpolation_points())
        sig = fem.Function(V_gauss, name="Stress")
        sig.interpolate(sig_exp)
        self.paraview_file.write_function(sig, incr)

        eps_exp = fem.Expression(material.epsilon(u), V_gauss.element.interpolation_points())
        eps = fem.Function(V_gauss, name="Strain")
        eps.interpolate(eps_exp)
        self.paraview_file.write_function(eps, incr)

    def write_running_time(self, running_time):
        """Store the total wall-clock time of the simulation."""
        if MPI.COMM_WORLD.rank == 0:
            filename = os.path.join(self.res_folder, f"{self.base_file}RunningTime.dat")
            with open(filename, "w") as filout:
                filout.write(f"Running Time [s] = {running_time:.2f}")

    def close(self):
        """Close the result file if it has been initialized."""
        if self.paraview_file is not None:
            self.paraview_file.close()
            self.paraview_file = None