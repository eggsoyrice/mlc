# Flexible Monte Carlo membrane permeability — team results

## Scope and purpose
This is the all-atom implicit-membrane arm of the Modeling Living Cell ligand diffusion project. The functional-group panel contains 74 structures across 15 families (hydrocarbons, alcohols, polyols, aromatic substitutions, ethers, carbonyls, esters, amides, nitriles, acids, amines, sulfur compounds, halogen substitutions, heteroaromatics, and intramolecular H-bond probes). It tests chemical trends and the effect of molecular flexibility; it is not a fitted fragment model or a set of 74 experimental measurements. The simulation uses neutral molecular forms, including neutral forms of ionizable molecules. The membrane is an implicit symmetric DOPC bilayer, not the team's explicit coarse-grained bead bilayer. Do not equate their energy units or parameters without calibration.

## Physical model
For molecular coordinates R, the unbiased effective energy (kcal/mol) is E_total = E_MMFF94(R) + G_hydration_water(R) + DeltaG_PerMM(R). RDKit provides MMFF94 mechanics. PyPermm (based on the Lomize anisotropic solvation model) provides depth-dependent water-to-membrane transfer energies using atomic solvent-accessible areas, preferential solvation, dipolar electrostatics and intramolecular H-bond corrections. The aqueous hydration term is an OBC2-like GBSA approximation using MMFF94 charges when HYDRATION='obc2'; its combination with MMFF94 and PerMM is not jointly fitted or validated. HYDRATION='none' removes that term. PyPermm supplies a transfer energy, not absolute hydration.

Equilibrium umbrella Monte Carlo samples rotation, translation along the membrane normal, torsion and Cartesian relaxation. For window center z_k, the bias is 0.5*k*(z-z_k)^2. WHAM removes these biases and reconstructs G(z) = -RT ln p(z) + constant. The ligand depth is the engine's heavy-atom geometric-center reference; z=0 is the membrane midplane; distances are in angstroms. The reference is the mean sampled bulk-water PMF over |z|=32–38 Å (one folded side in half mode). Negative G favors the membrane relative to water; positive G is unfavorable. A PMF is an equilibrium free-energy profile, not a single interaction energy or a physical-time trajectory.

Symmetry mode 'half' uses negative umbrella centers including zero and folds signed depths with the two-sign umbrella bias in WHAM; it reflects the reconstructed PMF to positive z. 'pooled' samples both sides then folds; 'full' samples both independently. Reflected points are not independent measurements. Half-mode symmetry is imposed, not evidence of convergence. Default design: T=298 K, hydrophobic thickness parameter DMEMBR=30 Å, 5 Å window spacing, k=0.15 kcal/mol/Å², 2 replicas, 5,000 steps per chain, 1,000 burn-in, thin every 5, 512 ASA points. These are intended defaults; use the actual-run metadata appended by the exporter rather than assuming they were used.

The BLM permeability prediction uses the published PerMM empirical calibration:

    log10(P / (cm/s)) = 3.669 - 1.063*log10(ASA_ref * sum_{z=-15,-14,...,+16} exp(G(z)/(RT)))

Here ASA_ref is in Å², G in kcal/mol, the numerical depth grid uses 1 Å spacing, R=0.001987204 kcal/mol/K. The asymmetric integer bounds reproduce the package convention; a trapezoidal integral over [-15,15] Å is retained as a sensitivity check. This is an empirical diffusion scaling, not a measured diffusion coefficient or direct kinetic rate from MC. Applying the calibration to an equilibrium PMF is a modeling assumption. Higher logP_BLM means higher predicted permeability. Do not confuse this with octanol/water cLogP.

## CSV structure: PerMM_team_results.csv
One row per ligand, model and sampled/reconstructed depth bin. Molecule-level values repeat across the depth rows. For molecule-level statistics first drop duplicates by (ligand, model); do not count depth bins as independent molecules. A ligand without a reconstructed PMF receives a single row with blank z and PMF, if it was in the run's inputs. Missing values are blank, not zero. Use finite PMF values only for plots, and do not interpolate across missing bins. The dataset contains predictions, not automatically experimentally validated values.

| Column(s) | Meaning / units |
|---|---|
| ligand, model, family | Molecule name, flexible or rigid MC model, curated chemical family (Other if not in catalog). Unspecified model means no scheduled model was found. |
| SMILES, ionization | Actual input SMILES when available; catalog ionization label describes potential acid/base behavior, not simulated charge. |
| MW, cLogP, RotB, TPSA, HBD, HBA | RDKit molecular weight (Da), calculated octanol/water log partition coefficient (dimensionless), rotatable-bond count, topological polar surface area (Å²), H-bond donor and acceptor counts. |
| atoms, mc_torsions, conformers, ASA | Prepared ligand atom count including H, MC torsions, eligible conformers, initial ASA (Å²), if available. |
| z, PMF | Signed depth (Å), WHAM free energy relative to bulk water (kcal/mol). Negative depth is one leaflet. |
| PyPermm_energy_interp, matched_PyPermm_energy_interp | Original or matched-center optimized PyPermm transfer-energy profile (kcal/mol), linearly interpolated onto the MC depth grid within its available range. Original reference depth can differ; these are not MC PMFs. |
| ASA_reference | Reference accessible surface area used by the permeability formula (Å²). |
| logP_BLM, P_cm_s | Intrinsic neutral-form predicted log10 permeability (cm/s) and linear permeability (cm/s). |
| logP_trapezoid | Sensitivity estimate using the alternative integration convention. |
| PyPermm_logP_BLM, delta_logP, matched_center_logP | Local PyPermm baseline, MC minus local baseline, and optional matched-center baseline (log10 cm/s). |
| Experimental_logP, Experimental_SD, n_measurements, lipid_compositions | Matched experimental neutral BLM mean log10 permeability, SD across measurements, count, and membrane compositions, where available. Not all compounds have measurements. |
| PerMM_logP, PerMM_error, MC_error, Improvement | Original database prediction and signed errors versus experiment; Improvement = absolute database error minus absolute MC error. Positive means MC is closer to experiment. |
| molecule_id, pubchem | Database/PubChem identifiers for experimental matches if present. |
| kind, pKa, source | Protonation classification, aqueous pKa and source; unknown means no supported correction. |
| neutral_fraction_pH_*, logP_apparent_pH_*, PyPermm_logP_apparent_pH_* | Optional pH-dependent predictions assuming monoprotic equilibrium and negligible charged-state permeability; suffix is the pH value. No charged-state MC or dynamic protonation is modeled. |
| completed, required, ready | Completed and scheduled umbrella chains; ready means all required chains are present, not that sampling has converged. |
| WHAM_converged, min_overlap, min_effective_samples, split_core_RMSE | WHAM numerical convergence, minimum adjacent-window histogram overlap, minimum autocorrelation-adjusted effective sample count per chain, first/second-half core PMF RMSE (kcal/mol). |
| water_delta, symmetry_RMSE | Independent bulk-water offset and leaflet asymmetry (kcal/mol), unavailable in half mode. |
| symmetry_mode, rigid_geometry, quality, failure_reason, result_status | Run symmetry, whether geometry was held rigid, engine quality flags, recorded failures and export completion status. |

## Recommended analysis
1. Use finite PMF rows to plot energy vs depth, grouped by ligand and model; color by family. For half-mode profiles use one leaflet for independent-depth analysis.
2. Use one row per ligand/model with finite logP_BLM for permeability vs cLogP, MW, TPSA, HBD/HBA and RotB. Compare MC and local PyPermm on identical molecules. Control for hydrophobicity before interpreting size correlations.
3. Inspect quality flags, overlap, effective samples and split-core RMSE before using numerical values. Practical screening targets: overlap >=0.10, minimum ESS >=30, split-core RMSE <=0.5 kcal/mol. These are heuristic, not proof of equilibrium. The engine flags some failures at looser thresholds; half-mode's symmetry note is informational.
4. Compare to experimental values only on matched molecules with comparable neutral-form BLM conditions; mixed experimental lipid compositions and database training overlap limit claims of independent validation. Database baseline and locally computed PyPermm baseline are different quantities. A strong descriptor correlation or agreement with PyPermm does not establish experimental accuracy.
5. When comparing with a coarse-grained solute model, use the same observable and water reference. The atomistic PMF may be used as a target for coarse-grained transfer energetics, but it is not directly a bead–lipid pair potential. A PMF is not a diffusion coefficient, and MC iterations do not have physical time units.

## Provenance and reproducibility
Engine: PerMM_07_symmetry_study / permm_mc.py (checkpoint revision v5.2). The original saved-run folder contains settings.json, original native-grid baseline curves, diagnostics, experimental measurement rows and other tables. The share CSV is an analysis convenience, not a replacement for raw checkpoints or original measurement records. Preserve that folder and the engine/notebook separately if reproducing results is needed. Any movies show sampled configurations from umbrella windows, not physical-time translocation trajectories.

Reference method: Lomize et al., Anisotropic solvent model of the lipid bilayer (Parts 1 and 2); Physics-Based Method for Modeling Passive Membrane Permeability and Translocation Pathways of Bioactive Molecules; PerMM web tool/database (https://biomembhub.org/permm); PyPermm implementation (https://github.com/rowansci/pypermm).
