# Analytical model for secondary neutron fluence in particle therapy

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22650366.svg)](https://doi.org/10.5281/zenodo.22650366)

Code and data for **Klassen et al. (2026)**, an analytical model of the spectral
energy fluence of secondary neutrons produced by proton and carbon-ion beams in a
water phantom, fitted to FLUKA Monte Carlo data.

The model gives the neutron spectral energy fluence
`E_n dPhi/dE_n (z, rho, E_n; E_0)` as a sum over four regimes — cascade, evaporation, epithermal and
thermal, each modelled as a spatial factor multiplied by an energy spectrum.

## Install

```bash
git clone https://github.com/00fabrizio/Klassen_et_al_2026.git
cd Klassen_et_al_2026
pip install -r requirements.txt
```

The cascade kernel table takes about 20 minutes

```bash
python -m toolbox.diffusion_integrals.precompute_cascade
```

The evaporation and slow-neutron tables are in the repository already. Run
everything from the repository root, with it on `PYTHONPATH`.

## Quick start

[`sample_usage.ipynb`](sample_usage.ipynb) evaluates the model on a grid you
choose and plots the result in energy and in space. The short version:

```python
import numpy as np, pandas as pd
from toolbox.production_range import build_xt_table
from model import Model

species, E0 = 'proton', 164.84
z, rho = np.linspace(0.5, 45.0, 90), np.linspace(0.0, 5.5, 56)
En = np.logspace(-13, 0, 250)                      # GeV
nz, nr, nE = z.size, rho.size, En.size

p = pd.read_csv(f'fitting_params/params_{species}.csv',
                index_col=0).loc['opt params'].astype(float)
m = Model(species=species,
          XT=build_xt_table(species, np.array([E0]), En),
          iEp=np.repeat(np.arange(1), nz * nr * nE),
          iEn=np.tile(np.arange(nE), nz * nr))
EP, Z, R, E = [a.ravel() for a in np.meshgrid([E0], z, rho, En, indexing='ij')]
phi = m.spectral_energy_fluence((Z, R, E, EP), *p).reshape(nz, nr, nE)
```

`E0` must be one of the energies with a precomputed depth-energy table under
`data/primary_range/`; the notebook lists them. Carbon uses
`spectral_energy_fluence_theta`, which takes the cascade lobe as a mean emission
angle rather than an exponent; the two entry points are otherwise identical and
take their 19 parameters in the same order as the CSV columns.

Energies are **GeV** inside the model and **MeV or MeV/u** in the parameter
files. `*_mc.npy` holds `E_n dPhi/dE_n`, not `dPhi/dE_n`.

## Layout

```
model.py                        the model: four regimes, prefactor, two entry points
fitting_params/                 fitted parameters, one CSV per species
fitting/                        fit configuration, fit, evaluation and bootstrap routines, results
sample_usage.ipynb              worked example

toolbox/
  spectral_funcs.py             energy spectra of the four regimes
  production_range.py           production range xt(E0, En)
  dataloader.py                 reader for the raw FLUKA .lis files
  build_npy_cache.py            data/ -> npy_data/
  diffusion_integrals/          kernel tables and their interpolators
  primary_range/                depth-energy solvers for both species
  metrics/                      fluence-to-kerma coefficients, volume-weighted absolute difference
  figures/                      generators for the manuscript figures and table

data/
  proton/, carbon/              raw FLUKA output, 50 primary energies each
  primary_range/                precomputed depth-energy tables per energy
  {proton,carbon}_range.csv     primary range vs energy
  {proton,carbon}_energies.txt  the simulated primary energies
```

`npy_data/` is a derived cache built from `data/` with
`python toolbox/build_npy_cache.py`. It is not tracked: each array exceeds
GitHub's file limit and it is reproducible bit for bit from the `.lis` files.

## Reproducing the manuscript

Every figure and the parameter table are generated from `fitting_params/`, so
they cannot drift from the fits:

```bash
FIGURES_DIR=figures python toolbox/figures/energy_spectra.py
FIGURES_DIR=figures python toolbox/figures/spectral_fluence_comp.py
FIGURES_DIR=figures python toolbox/figures/integrated_comp.py
FIGURES_DIR=figures python toolbox/figures/volume_weighted_difference.py
FIGURES_DIR=figures python toolbox/figures/conceptual_spatial.py
TABLES_DIR=tables  python toolbox/figures/params_table.py
```

These need `npy_data/`. `python -m toolbox.metrics.metric_b` computes the
volume-weighted absolute difference of total fluence and kerma between the model
and the MC data (Eq. 27 of the paper; `B` in the code) and writes
`toolbox/metrics/results/`, which Fig. 7 reads; rerun it after any change of
parameters or kernel tables.

## Fitting

`fitting/` refits the 19 parameters of one species against `npy_data/`. All
settings live in [`fitting/config.py`](fitting/config.py): training energies,
grid thinning, starting values, bounds, held parameters with the reason for
each, and optimiser settings.

```bash
python -m fitting.fit --species proton --start all --out fitting/results/proton_refit.csv
python -m fitting.fit --species carbon --start all --out fitting/results/carbon_refit.csv
python -m fitting.evaluate --species proton \
    --set adopted=fitting_params/params_proton.csv --maps
```

- **Data.** 10 of the 50 primary energies (indices 0, 5, 10, 16, 21, 27, 32,
  38, 43, 49); the other 40 are held out. Every second depth, radius (full
  0–5.5 cm) and neutron-energy bin: 805,000 points per species.
- **Stage 1.** Unweighted least squares on `E dPhi/dE`, all parameters except
  `Epk` (held at 4 MeV) fitted jointly with `scipy.optimize.least_squares`,
  `method='trf'`, 2-point Jacobian, `ftol = xtol = gtol = 1e-12`,
  `max_nfev = 20000` (this is what `curve_fit(..., method='trf')` runs). Two
  starts per species, the lowest cost wins.
- **Stage 2.** `(A3, gamma3)` refitted against the 1 eV bin ± 10 bins, which
  stage 1 barely constrains: `A3` in closed form for each `gamma3` on a 90-point
  geometric grid in [0.15, 20].
- **Output.** `<out>.csv` in the layout of `fitting_params/`, and `<out>.json`
  with costs, function evaluations, status, parameters on a bound, wall time,
  Python/NumPy/SciPy versions and the git hash.
- **Bootstrap.** `--energy-weights 2,0,1,...` gives each energy of the set an
  integer multiplicity, applied as a weight `sqrt(count)` on its residuals
  (the same objective as repeating it; not an MC-uncertainty weighting).
  `--p0 <csv>` warm-starts. From Python: `fitting.fit.run(species,
  counts={index: count}, p0=path_or_dict)`.

`fitting/results/` holds the refits that reproduce `fitting_params/`
(`<species>_refit.*`, and one file per start) and the scores of the adopted
parameters, the refits and, for protons, two intermediate parameter sets
(`<species>_metrics.json`, from `fitting.evaluate`).

### Parameter uncertainties

The uncertainties in Tab. 2 of the paper come from a cluster bootstrap over the
primary energies (`fitting/bootstrap.py`, which documents the reasoning and the
commands): each replicate draws the 10 training energies with replacement and
repeats the full two-stage fit, 140 replicates per species. Results per species
in `fitting/results/bootstrap_<species>/`:

- `summary.csv`: point estimate, bootstrap mean, median and standard deviation
  (`se`, the value in Tab. 2), percentile intervals (16-84 % and 2.5-97.5 %),
  and the share of replicates on a bound.
- `correlation.csv`, `correlation_spearman.csv`, `correlation.png`: parameter
  correlation matrices; `correlation_flagged.csv` lists the pairs with
  |r| > 0.9.
- `replicates.csv`, `replicates_used.csv`, `reps/`: every replicate's
  multiplicities and fitted parameters.
- `checks_*`: cross-checks at the point estimate (naive `curve_fit` covariance,
  cluster-robust standard errors, chi2 with the MC errors), which the paper does
  not use (see the docstring of `fitting/bootstrap.py`).

The environment is `requirements.txt` (Python 3.12, NumPy 2.5.4, SciPy 1.18.1).

## Performance

Volume-weighted absolute difference between the model and FLUKA (Eq. 27 of the
paper), for total fluence (`Delta_Phi`) and kerma (`Delta_K`), in %, over the
full scoring volume (5.5 cm radius) and over the core region (radius <= 1 cm,
depth <= primary range). "Fitted" are the 10 training energies, "holdout" the
40 energies that entered no fit. The lowest and highest energies are training
energies, so every holdout energy lies inside the fitted range.
`python toolbox/figures/volume_weighted_difference.py` prints this table and
draws Fig. 7.

| species | set | n | `Delta_Phi` full | `Delta_Phi` core | `Delta_K` full | `Delta_K` core |
|---|---|---|---|---|---|---|
| proton | all | 50 | 15.04 / 8.78 / 41.21 | 8.16 / 5.92 / 22.34 | 20.85 / 14.93 / 70.67 | 6.96 / 6.35 / 17.17 |
| proton | fitted | 10 | 16.06 / 9.43 / 40.32 | 7.98 / 6.26 / 19.55 | 23.37 / 15.46 / 70.67 | 6.98 / 6.37 / 12.18 |
| proton | holdout | 40 | 14.78 / 8.78 / 41.21 | 8.20 / 5.82 / 22.34 | 20.22 / 14.93 / 59.34 | 6.95 / 6.35 / 17.17 |
| carbon | all | 50 | 15.34 / 13.34 / 37.55 | 9.64 / 8.67 / 21.98 | 22.15 / 18.33 / 56.94 | 12.66 / 12.53 / 21.09 |
| carbon | fitted | 10 | 16.49 / 13.35 / 37.55 | 10.42 / 9.29 / 21.98 | 24.06 / 18.30 / 56.94 | 13.40 / 12.64 / 21.09 |
| carbon | holdout | 40 | 15.05 / 13.34 / 31.92 | 9.44 / 8.52 / 16.78 | 21.67 / 18.36 / 47.82 | 12.48 / 12.42 / 17.01 |

Each cell is mean / median / max over the energies of the set. Validation is
against the same Monte Carlo code (FLUKA) only.

## Data

`data/proton/` and `data/carbon/` hold the raw FLUKA output, one directory per
primary energy, 50 energies per species. Each `.lis` file is a neutron fluence
tally on a 45 x 55 x 250 grid in depth, radius and neutron energy, in a
cylindrical water phantom of 45 cm length and 5.5 cm scoring radius.

## Related publication

This software was presented in:

Klassen LF, Mahnke J, Vedelago J. 2026. An analytical model for secondary
neutron fluence in active-scanning proton and carbon-ion radiotherapy.
Submitted to Physics in Medicine and Biology.

## Citation

If you use this code or data, please cite the paper and the archived release
(concept DOI [10.5281/zenodo.22650366](https://doi.org/10.5281/zenodo.22650366),
which resolves to the latest version). See `CITATION.cff`.

## Contributions

- Lukas Fabrizio Klassen (Software Developer)
- Jonas Mahnke (Monte Carlo simulations)
- Dr. José Vedelago (Principal Investigator / Research Group Leader)

## Acknowledgements and funding

This project was partially financed by the German Research Foundation
(Deutsche Forschungsgemeinschaft, DFG; Project number 495217943). The authors
acknowledge support from the state of Baden-Württemberg through bwHPC.

## Licence

MIT — see `LICENSE`.
