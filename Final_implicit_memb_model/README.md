# Implicit Membrane Simulations and Permeability Prediction

Modeling Living Cell — Fall 2026

This project models passive molecular permeation across an implicit DOPC lipid bilayer. Flexible, all-atom Monte Carlo (MC) simulations are used to estimate membrane free energy profiles and permeability. A physics-informed ridge regression model then predicts permeability from molecular structure and reference-derived energetic features, without requiring a new membrane simulation for every target molecule.

## Repository structure

```text
Final_implicit_memb_code/
├── README.md
├── PerMM_implicit_membrane_sim.ipynb
├── PerMM_Ridge_regression.ipynb
├── permm_mc.py
├── functional_group_library.csv
├── molport_panel_100.csv
├── saved_sims/
│   ├── panel_with_split.csv
│   ├── reference_library.csv
│   ├── reference_pmf.csv
│   ├── reference_permeability.csv
│   ├── molport_pmf.csv
│   └── molport_permeability.csv
└── ridge_results/
```

- `PerMM_implicit_membrane_sim.ipynb`: original implicit-membrane simulation workflow and analysis.
- `permm_mc.py`: reusable MC simulation engine.
- `PerMM_Ridge_regression.ipynb`: saved-data analysis, reference-energy mapping, ridge regression, and optional simulation configurations.
- `functional_group_library.csv`: original 74 reference molecules.
- `molport_panel_100.csv`: 100 target molecular structures.
- `saved_sims/`: consolidated simulation results for the expanded 84-reference library and 100 targets, including the fixed train/test split.
- `ridge_results/`: generated figures, predictions, metrics and fitted models.

## Installation

Create a Python environment with the required analysis packages. For example:

```bash
conda create -n permm python=3.11 -y
conda activate permm
python -m pip install numpy pandas scipy matplotlib rdkit scikit-learn joblib jupyter
```

For the original simulation workflow, also install PyPermm and tqdm:

```bash
python -m pip install pypermm==0.0.4 tqdm
```

These are suggested setup commands, not a fully pinned recreation of the original environment. The ridge notebook records key package versions in `ridge_results/manifest.json`.

## Running the notebooks

Start Jupyter from the project directory:

```bash
jupyter notebook
```

### Reproduce the saved-data analysis (recommended)

1. Open `PerMM_Ridge_regression.ipynb`.
2. Keep `RUN_STAGE = None` to disable MC simulations.
3. Keep `REPRESENTATION = "auto"` to reproduce the original training-only selection of the reference representation. The selected representation is recorded in the output manifest; it can also be specified explicitly for subsequent runs.
4. Run all cells. The notebook loads the six CSV files from `saved_sims/` and writes results to `ridge_results/`.

### Run the simulations (optional)

`PerMM_implicit_membrane_sim.ipynb` documents the original simulation workflow. Inspect its simulation and saved-run settings before running it; the original saved-run directory may be required for some of its analysis cells. It is not necessary for reproducing the ridge analysis.

The ridge notebook also contains optional simulation stages for the reference library, target library and sampling repairs. Set `RUN_STAGE` to the appropriate stage only when generating new simulations. These stages write separate raw outputs and checkpoints; they do not automatically replace the consolidated CSV files. Exact reconstruction of the original runs requires the original run settings, repair selections and postprocessing.

## 1. Implicit membrane model

The membrane is represented as a depth-dependent solvent environment rather than explicit lipid and water molecules. The effective molecular energy is

$$
E(\mathbf R)=E_{\mathrm{MMFF94}}(\mathbf R)+G_{\mathrm{hydration}}(\mathbf R)+\Delta G_{\mathrm{PerMM}}(\mathbf R).
$$

- RDKit MMFF94 describes intramolecular interactions.
- An OBC2-like GBSA term approximates hydration in water.
- PerMM describes water-to-membrane transfer energetics using depth-dependent solvation properties, atomic surface areas and electrostatic contributions.

The model uses a symmetric DOPC membrane, a 30 Å hydrophobic thickness parameter and a temperature of 298 K. Umbrella MC samples molecular translation, rotation and internal conformational changes. WHAM removes the umbrella bias to reconstruct the potential of mean force (PMF), relative to bulk water. Half-membrane sampling exploits bilayer symmetry; the reflected leaflet is not an independent measurement.

## 2. Permeability calculation

The inhomogeneous solubility–diffusion model relates permeability to the membrane resistance:

$$
P_m^{-1}=\int \frac{\exp[G(z)/(RT)]}{D(z)}\,dz.
$$

Using the PerMM surface-area-dependent diffusion approximation and empirical black lipid membrane (BLM) calibration, the implemented prediction is

$$
\log_{10}P_{\mathrm{BLM}}=3.669-1.063\log_{10}\left[A_{\mathrm{ref}}\sum_z\exp\left(\frac{G(z)}{RT}\right)\right].
$$

The discrete sum uses depths from −15 to +16 Å in 1 Å increments. Permeability is expressed in cm/s; PMFs are in kcal/mol. These values are model-derived predictions for neutral molecular forms, not experimentally measured permeability or physical-time MC diffusion rates.

## 3. Molecular datasets

| Dataset | Molecules | Purpose |
|---|---:|---|
| Reference library | 84 | Learn chemical environment–energy relationships (74 original + 10 additional molecules) |
| MolPort training | 75 | Train permeability models |
| MolPort test | 25 | Evaluate on held-out molecular scaffolds |

The MolPort panel contains 50 purchased and 50 randomly selected catalog structures from the eligible structure pool. The original scaffold-separated split is preserved in `panel_with_split.csv`.

The PMF tables contain one row per molecule, model and membrane depth. Permeability tables contain one row per molecule/model. The analysis uses the flexible MC results. Interpolated PMF bins for urea and `MOLPORT-000-901-250` are provisional; incomplete reference profiles and exact target/reference structural duplicates are excluded from energy-map fitting.

## 4. Structure-based prediction

The reference mapping compares exact functional-group counts with local Morgan-fingerprint Tanimoto similarity representations (radii 1 and 2). Ridge regression learns depth-dependent energy coefficients jointly from the usable reference PMFs. The original representation-selection procedure uses Random Forest cross-validation on the MolPort training set only; the final permeability predictors are ridge regressions.

The final combined model uses nine features:

| Physicochemical features (7) | Reference-derived energy features (2) |
|---|---|
| Log Labute surface area | Log Boltzmann resistance sum |
| Calculated octanol–water logP | Minimum estimated PMF |
| TPSA / Labute surface area | |
| Hydrogen-bond donor / heavy-atom count | |
| Hydrogen-bond acceptor / heavy-atom count | |
| Rotatable bond / heavy-atom count | |
| Fraction of sp³ carbons | |

Three ridge models compare properties alone, reference energetics alone, and their combination. Features are standardized using training data, and the ridge regularization parameter is selected by scaffold-grouped cross-validation. The target molecule's simulated PMF is not used as a prediction feature.

## 5. Results and outputs

The regression notebook generates:

- Representative reference PMFs, all 100 target PMFs and molecular-property plots.
- Three-panel predicted-versus-simulated permeability plots.
- `metrics.csv`: training, cross-validation and test metrics.
- `representation_selection.csv`: reference representation comparison.
- `features.csv`, `predictions.csv`, `estimated_PMFs.csv`: analysis tables.
- `ridge_models.joblib`: fitted regression models and reference mapping (only load trusted joblib files).
- `manifest.json`: selected representation, molecular splits, exclusions, provisional labels and software versions.

Refer to the generated metrics for the results of the current run. The combined nine-feature ridge model achieved an exploratory test R² of 0.545 and grouped CV R² of 0.364 in the earlier development analysis. These values are not independent external validation.

## Limitations

- The models predict simulated neutral-form permeability, not experimental permeability or transport across a bacterial envelope.
- MC sampling is finite; symmetry and numerical WHAM convergence do not guarantee physical convergence. The consolidated data include repaired and provisionally interpolated profiles.
- The reference library is small, and its learned whole-molecule energy mapping is approximate rather than a rigorous decomposition into independent functional-group free energies.
- The final structural descriptors do not explicitly capture 3D conformational geometry or membrane-dependent exposure.
- The held-out set was repeatedly examined during model development. CV scores are conditional on the selected reference representation; independent validation and larger datasets are needed to establish generalization.

## References

- Lomize et al., *Anisotropic Solvent Model of the Lipid Bilayer*, Parts 1 and 2.
- *Physics-Based Method for Modeling Passive Membrane Permeability and Translocation Pathways of Bioactive Molecules*.
- *PerMM: A Web Tool and Database for Analysis of Passive Membrane Permeability and Translocation Pathways of Bioactive Molecules*.
- [PerMM web tool](https://biomembhub.org/permm)
- [PyPermm source code](https://github.com/rowansci/pypermm)
- [RDKit](https://www.rdkit.org/) and [scikit-learn](https://scikit-learn.org/).
