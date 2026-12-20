# Noncommutative curvature and phase structure
## Numerical results and analysis — data release v1

Dragan Prekrat and Juraj Tekel

Companion data to *Noncommutative curvature and phase structure: an exactly
solvable quartic matrix model*. This release corresponds to manuscript draft
v111 (20 December 2026). The suggested public release tag is `data-v1`. It is not the complete private research archive and does not include
production simulation programs, GPU kernels, executables or original
configuration-by-configuration trajectories.

### Repository structure

| Location | Content | Manuscript |
| --- | --- | --- |
| data/01_morphology_N60/ | Dense N=60 raw aggregate archive, pooled histogram arrays, direct morphology flags, diagnostics and comparison | Figure 3, Section 5 |
| data/02_transition_scan/ | 1,460 pooled eigenvalue distributions, six run configurations, central-density extraction, growing windows, finite-size and planar estimates; Figure 6 panel data | Figures 2 and 6, Section 8.2–8.3 |
| data/03_finiteN_validation/ | Independent matrix/eigenvalue numerical comparison, sign-flip tests, matched estimators | Section 8.3 |
| data/04_Taylor_ratio/ | Published reference values, broad/narrow-window fit summaries and smooth finite-N correction | Figure 7, Section 8.4 |
| data/05_analytical_figure_tables/ | Exact-density folds and morphology profile coordinates | Figure 3, Appendix D |
| figures/ | Seven final vector figures, with paper figure numbers in their file names | Figures 1–7 |
| analysis/ | Post-processing of archived data; no HMC/Metropolis implementation | Sections 5 and 8 |

Each data directory has a README with the input format, provenance and
limitations. Numerical comparisons use g2/gr and g4/gr^2 unless a table
explicitly indicates original couplings. The histogram coordinate is recorded
separately from the rescaled physical eigenvalue. The N=60 morphology grid
and N=60 transition grid are different production scans.

### Reproduce the primary numerical analyses

Python 3 with NumPy, SciPy, pandas and Matplotlib. From the repository root
(create a fresh virtual environment if desired):

    python3 -m pip install -r requirements.txt
    python3 analysis/analyse_three_peaks.py data/01_morphology_N60/pooled_histograms.npz --reference data/01_morphology_N60/morphology_N60_three_peak_digitized.csv --output replay/morphology
    python3 analysis/reanalyse_rho0_transitions.py --output replay/transitions
    python3 analysis/verify_finiteN_validation.py --output replay/finiteN_validation
    python3 analysis/export_validation_figure_tables.py --output replay/figure_tables

Outputs go to a separate directory. No GPU or simulation reruns are required.
The morphology analysis also accepts the original aggregate ZIP, aggregate
folder or its dist_eigen file.

Checks in this release:
- Morphology: 740 points, 176 detected, identical flags to historical
  digitization (included for auditing only). Figure 3 uses direct classification.
- Transition scan: 1,460 central densities, 60 finite-size transition
  estimates, 10 primary weighted planar extrapolations. Replayed tables
  agree numerically with the stored manuscript tables.
- Matrix/eigenvalue check: 65 matched points at each of three bin widths,
  with mean squared standardized differences 1.38, 1.38, 1.18.

### Scope and caveats

This is a data and analysis release, not a simulation-code release.
Diagnostic errors from pooled-bin fits and window sensitivity are not
calibrated independent sampling errors. Original full replica histories
are not included; no independent bootstrap from pooled histograms is claimed.
Historical Taylor-ratio fit summaries are available, but the full historical
raw histogram collection used in that reanalysis is not in this snapshot.
The four-peak planar prediction is not claimed as a confirmed finite-N
numerical detection.

The exact closed-form curves in the article are defined by the manuscript
equations. The figure PDFs are the actual publication-draft graphics; this
package does not promise to reconstruct every graphical layout from scratch.

### Citation and versions

Please cite the accompanying paper by Prekrat and Tekel when using these
results and identify the version/tag of the data release used. Journal
bibliographic information / persistent identifier can be added when assigned.
For now the manuscript version is v111, dated 20 December 2026.

The top-level file names and directory layout are intended to remain stable
in future releases. Original data are immutable within a version; later
results should be added in new versioned releases. MANIFEST.sha256 lists
SHA-256 checksums of all files except itself. Verify from the release root
with `sha256sum -c MANIFEST.sha256`.

### Licence

The original numerical results, figures and documentation are licensed
under **CC BY 4.0**; the original Python analysis scripts are licensed
under **MIT**. See [LICENSE.md](LICENSE.md) for the exact scope, attribution
information, and exceptions for pre-existing third-party material. The
production simulation codes are not included or licensed by this release.
