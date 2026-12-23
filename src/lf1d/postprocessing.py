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
@FeniCSx Version:   0.12.0
"""

import os
import shutil

import numpy as np
from dolfinx import fem, io
from mpi4py import MPI


class PostProcessor:
    """Manage result storage and field export for the 1D simulation."""

    def __init__(self, *, model, czm_type, base_file="1D_", results_root="./Results", comm=MPI.COMM_WORLD):
        self.comm = comm
        self.base_file = base_file
        stamp = __import__("datetime").datetime.now().strftime("%Y-%m-%d-%Hh%Mmin%Ssec") if comm.rank == 0 else None
        self.current_datetime = comm.bcast(stamp, root=0)
        self.res_folder = os.path.join(results_root,f"LF1D_{model}_{czm_type}_{self.current_datetime}") + os.sep
        if comm.rank == 0:
            os.makedirs(self.res_folder, exist_ok=True)
        comm.barrier()

        self.data = []
        self.paraview_file = None

    def backup_script(self, script_path):
        """Copy the executed simulation script into the results directory."""
        if self.comm.rank == 0:
            file_name, file_extension = os.path.splitext(os.path.basename(script_path))
            new_file_name = f"{file_name}_{self.current_datetime}{file_extension}"
            shutil.copy(script_path, os.path.join(self.res_folder, new_file_name))

    def initialize_results_file(self, msh, format_file):
        """Initialize the ParaView/XDMF output file and write the mesh."""
        if format_file == "xdmf":
            res_file = f"{self.res_folder}{self.base_file}msh.xdmf"
            self.paraview_file = io.XDMFFile(self.comm, res_file, "w")
            self.paraview_file.write_mesh(msh)
        elif format_file == "pvd":
            res_file = f"{self.res_folder}{self.base_file}msh.pvd"
            self.paraview_file = io.VTKFile(self.comm, res_file, "a")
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
        self.comm.Allreduce(local_energies, global_energies, op=MPI.SUM)
        elastic_energy_value, surface_energy_value = global_energies
        total_energy_value = global_energies.sum()

        temp_data = np.zeros(14)
        temp_data[0] = incr
        temp_data[1] = elastic_energy_value
        temp_data[2] = surface_energy_value
        temp_data[3] = total_energy_value

        temp_data[4] = d.x.petsc_vec.min()[1]
        temp_data[5] = d.x.petsc_vec.max()[1]

        # Reaction on the loaded boundary: use the effective (damaged) stress.
        force = material.sigma(u, d)*n[0]
        force_x = self.comm.allreduce(fem.assemble_scalar(fem.form(force*ds(load_id))), op=MPI.SUM)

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

        if self.comm.rank == 0:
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

        sig_exp = fem.Expression(material.sigma(u, d), V_gauss.element.interpolation_points)
        sig = fem.Function(V_gauss, name="Stress")
        sig.interpolate(sig_exp)
        self.paraview_file.write_function(sig, incr)

        eps_exp = fem.Expression(material.epsilon(u), V_gauss.element.interpolation_points)
        eps = fem.Function(V_gauss, name="Strain")
        eps.interpolate(eps_exp)
        self.paraview_file.write_function(eps, incr)

    def write_running_time(self, running_time):
        """Store the total wall-clock time of the simulation."""
        if self.comm.rank == 0:
            filename = os.path.join(self.res_folder, f"{self.base_file}RunningTime.dat")
            with open(filename, "w") as filout:
                filout.write(f"Running Time [s] = {running_time:.2f}")

    def close(self):
        """Close the result file if it has been initialized."""
        if self.paraview_file is not None:
            self.paraview_file.close()
            self.paraview_file = None

def read_validation_results(validation_dir, czm_type, Umax, U_profiles):
    """Read the latest completed XDMF simulation and save compact validation data."""
    from pathlib import Path
    import pandas as pd

    validation_dir = Path(validation_dir)
    results_dir = validation_dir / "LF"
    results_dir.mkdir(parents=True, exist_ok=True)
    runs = sorted((validation_dir.parents[1] / "Results").glob(f"LF1D_CZM_{czm_type}_*"))

    if runs:
        import h5py

        run = runs[-1]
        log = run / "simulation.log"
        if not log.exists() or "Simulation completed" not in log.read_text():
            raise RuntimeError(f"Simulation not completed: {run}")
        data = pd.read_csv(run / "1D.data", sep=r"\s+")
        if not np.isclose(data.Ux.iloc[-1], Umax):
            raise ValueError(f"Expected Umax = {Umax}, obtained {data.Ux.iloc[-1]} in {run}")

        profiles = []
        with h5py.File(run / "1D_msh.h5", "r") as f:
            x = f["Mesh/mesh/geometry"][:]
            cells = f["Mesh/mesh/topology"][:]
            x = x[cells, 0].mean(axis=1)
            order = np.argsort(x)
            for U in U_profiles:
                i = np.argmin(np.abs(data.Ux.to_numpy() - U))
                if not np.isclose(data.Ux.iloc[i], U):
                    raise ValueError(f"No saved loading state at U = {U}")
                step = str(int(data.Increment.iloc[i]))
                damage = f["Function/Damage"][step][:].ravel()
                profiles.append(pd.DataFrame({"arc_length": x[order], "Damage": damage[order]}))

        shutil.copyfile(run / "1D.data", results_dir / "CZM.data")
        for i, profile in enumerate(profiles, start=1):
            profile.to_csv(results_dir / f"D_CZM_{i}.csv", index=False)
        print(f"Results: {run.name}")
    else:
        data = pd.read_csv(results_dir / "CZM.data", sep=r"\s+")
        profiles = [pd.read_csv(results_dir / f"D_CZM_{i}.csv")
                    for i in range(1, len(U_profiles) + 1)]
        print(f"Results: {results_dir}")

    return data, profiles
