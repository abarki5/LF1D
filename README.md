# Lip-field cohesive-zone damage model in one dimension

One-dimensional implementation of a Lip-field cohesive-zone damage model (LF-CZM) using FEniCSx for the finite-element formulation and CasADi/IPOPT for the non-local damage problem.

The code solves a quasi-static 1D bar problem with alternate minimization between displacement and damage. The displacement and local damage problems use the FEniCSx `LinearProblem` and `NonlinearProblem` classes, respectively. The non-local damage problem uses CasADi/IPOPT. The material functions and Lip-field operators are implemented in dedicated modules.

## Features

- 1D quasi-static damage simulation
- LF-CZM formulation
- FEniCSx finite-element discretization
- FEniCSx `LinearProblem` displacement solver
- FEniCSx `NonlinearProblem` constrained local damage solver (PETSc/SNES)
- CasADi/IPOPT non-local Lip-field solver
- Reduced and full non-local damage formulations
- Linear, exponential, hyperbolic and Cornelissen softening laws
- Analytical reference solutions for all four softening laws
- XDMF/PVD output for ParaView
- Increment-wise logging and post-processing

## Repository structure

```text
LF1D/
├── fitting/
│   ├── lf_czm.py
│   ├── linear.py
│   ├── cornelissen.py
│   ├── exponential.py
│   ├── hyperbolic.py
│   ├── Fig_fit/
│   └── convexity/
├── examples/
│   ├── lf1d_linear.py
│   ├── lf1d_cornelissen.py
│   ├── lf1d_exponential.py
│   └── lf1d_hyperbolic.py
├── src/
│   └── lf1d/
│       ├── __init__.py
│       ├── alternate_minimization.py
│       ├── analytical.py
│       ├── boundary_conditions.py
│       ├── lip.py
│       ├── logger.py
│       ├── material.py
│       ├── postprocessing.py
│       └── solvers.py
├── validation/
│   ├── Linear/
│   ├── Cornelissen/
│   ├── Exponential/
│   └── Hyperbolic/
├── pyproject.toml
├── README.md
├── LICENSE
└── .gitignore
```

## Cohesive law identification and convexity

The `fitting/` directory contains the identification of the LF-CZM parameters,
the comparison with the target cohesive laws, the minimization of the squared
error and the analysis of convexity using the Bernstein basis. These scripts
are independent of the finite-element implementation and require only NumPy,
SciPy, SymPy and Matplotlib.

From the repository root:

```bash
python fitting/linear.py
python fitting/cornelissen.py
python fitting/exponential.py
python fitting/hyperbolic.py
python fitting/convexity/bernstein.py
```

## Installation

The project uses a standard `src/` layout and can be installed in editable mode.

Activate the Python environment containing FEniCSx, PETSc and CasADi, then run from the repository root:

```bash
python -m pip install -e .
```

For example, with Conda:

```bash
conda activate fenicsx-casadi-env
python -m pip install -e .
```

## Main dependencies

The implementation relies mainly on:

- Python
- FEniCSx 0.12.0
- UFL
- Basix
- PETSc / petsc4py
- mpi4py
- CasADi
- IPOPT
- NumPy
- pandas
- h5py (validation data extraction)
- Matplotlib

The example is sequential and uses `MPI.COMM_SELF`. The validation uses IPOPT with the MA57 linear solver; this requires an IPOPT build with MA57 available. The solver options are in `src/lf1d/solvers.py`.

## Running the example

After installing the package in editable mode, run:

```bash
python examples/lf1d_linear.py
python examples/lf1d_cornelissen.py
python examples/lf1d_exponential.py
python examples/lf1d_hyperbolic.py
```

The main example keeps the simulation parameters explicitly visible at the top of the file, including:

- solver tolerances
- material properties
- CZM softening law
- Lip-field reduction option
- mesh parameters
- loading parameters
- output format

## Example configuration

The default example uses:

```python
material_properties = {"E": 10000, "Gc": 1, "sigc": 50}

Model = "CZM"
CZM_Type = "Linear_softening"
Reduce_LF = True

L = 1.0
lc = 0.1
Ratio = 500

DeltaU = 1e-3
Umax = 0.041
```

Available CZM softening laws are:

```text
Linear_softening
Exponential_softening
Hyperbolic_softening
Cornelissen_softening
```

## Numerical workflow

For each loading increment, the code:

1. updates the imposed displacement;
2. updates the damage irreversibility bound;
3. solves the displacement problem with `LinearProblem`;
4. evaluates the undamaged elastic energy density in the DG0 space;
5. solves the local constrained damage problem with `NonlinearProblem` when reduction is enabled;
6. applies the non-local Lip-field correction with CasADi/IPOPT;
7. checks convergence of the alternate minimization;
8. writes post-processing data and ParaView output.

## Analytical validation

All four softening laws are compared against analytical LF-CZM and CZM reference solutions.

The analytical expressions are implemented in `src/lf1d/analytical.py`. Each validation folder contains the numerical data, five damage profiles, a post-processing script, and the generated figures. The post-processing scripts automatically extract data from the latest completed XDMF simulation of the corresponding law in `Results/`, or use the included data if no simulation is available.

To regenerate the validation figures, run from the repository root:

```bash
python validation/Linear/linear_softening.py
python validation/Cornelissen/cornelissen_softening.py
python validation/Exponential/exponential_softening.py
python validation/Hyperbolic/hyperbolic_softening.py
```

## Validation results

### Force-displacement response

![Force-displacement validation](validation/Linear/Fig_CZM/FvsU.png)

### Maximum damage evolution

![Maximum damage validation](validation/Linear/Fig_CZM/dmaxvsU.png)

### Dissipated energy

![Dissipated-energy validation](validation/Linear/Fig_CZM/WcvsU.png)

### Damage profiles

![Damage-profile validation](validation/Linear/Fig_CZM/DvsX.png)

The corresponding results for the other laws are available in [Cornelissen](validation/Cornelissen/), [Exponential](validation/Exponential/), and [Hyperbolic](validation/Hyperbolic/).

## Package API

The main objects are exposed directly through the `lf1d` package:

```python
from lf1d import (
    LFCZM_Material,
    BCDisp,
    DamageNonlocalCasadi1D,
    alternate_minimization,
    PostProcessor,
    setup_logger,
    dmax_linear,
    czm_linear_force,
    lf_czm_linear_reference,
    damage_profile,
    sigma_from_dmax,
    lf_czm_softening_reference,
)
```

## Output

Each simulation creates a dedicated results directory containing the simulation log, numerical results and ParaView files. Results are stored in `Results/`.

The output format can be selected in the example with:

```python
Format_file = "xdmf"  # "xdmf" or "pvd"
Nout = 1
```

## Contributors

- Abdelmalek BARKI — barki.malek97@gmail.com
- Jihed ZGHAL
- Nesrine AISSA
- Laurent GALLIMARD
- Isabelle BRUANT
- Luc DAVENNE

LEME-EA4416, Paris Nanterre University.

## Citation

If you use LF1D in your research, please cite the version of the software you
used and the companion article, *A cohesive lip-field model for fracture with
prescribed traction–separation laws* (submitted to *Comptes Rendus Mécanique*).

Use the [citation file](CITATION.cff) for the software citation.
LF1D is archived on [Zenodo](https://doi.org/10.5281/zenodo.24876862).

## License

LF1D is distributed under the [MIT License](LICENSE).
