# Neural warm starts and safeguarded Anderson acceleration for 3D neutron diffusion

This archive accompanies the EAAI manuscript by Hang Li, Yun Hu, Jianxiong Shao, Xingkai Huo, and Rui Yang. It contains solver and model implementations, registered case definitions, retained per-request measurements, and independent checks of the IAEA ID.11-A1 comparison.

## CPU smoke check

Use Python 3.13 and install the pinned dependencies with `python -m pip install -r requirements.txt`. Run `python -B scripts/verify_smoke.py` from the repository root. The check evaluates the frozen discretization residuals, reconstructs assembly power comparisons against three reference columns, exercises ring-buffer Anderson on the 10-cm official case, and checks paired timing estimands. The provisioned CPU verification is independent of an NVIDIA GPU. Hardware measurements in the CSV files are archival. The measured environment is recorded in `ENVIRONMENT.json`.

## Layout

- `src/` holds the matrix-free diffusion and PCG kernels, Anderson and classical control solvers, neural architectures, and registered benchmark geometry.
- `data/` holds retained measurement panels, comparison statistics, frozen official IAEA solutions, an input for CPU inspection, and source-attributed reference values. Power metrics distinguish the same radial spacing VENTURE calculation, its extrapolated limit, and the corrected IQSBOX reference.
- The reproduction commands below use frozen inputs.
- `manifests/CHECKPOINTS_AND_DATASETS_SHA256.json` identifies large checkpoints and training snapshots by relative role and SHA-256. These assets are held separately. Replaying new neural predictions requires the corresponding checkpoints.

The locked confirmation timing panel and matched architecture retiming panel use the same 64 synthetic layouts. Analyse them independently. For the retiming comparison, average eligible repeats within layout and seed, then seeds within layout, before paired resampling by layout within each family.

Code is under MIT. The authors' data and figures are released under CC BY 4.0. Please cite this repository and the accompanying manuscript.

## Rebuild the earlier artwork sequence (v4)

The final artwork uses Matplotlib 3.10 and Times New Roman with STIX mathematics. Use the installed system font or set the environment variable EAAI_FONT_DIR to the directory containing its TTF files. Run:

    python -B scripts/make_figures.py --figures path/to/output/figures --audit path/to/output/figure_numbers.json

The eleven main figures are emitted as PDFs and 300 DPI PNGs. The graphical abstract is also available as a 1875 × 750 TIFF and is emitted in the parent of the output figures directory. Frozen plotting inputs and their source hashes are in data/artwork. The caption and figure-label checks are in data/numbers_audit_v4.json. Rebuilding the figures involves no training, hardware timing or eigenvalue solves.

## V5 matched timing progression

The historical direct-LU (two layouts) and restricted-FNO (eight layouts) studies match their own uniform-SI controls. Neither panel intersects the 64-layout deployment cohort under the canonical material-array keys. No historical-to-hybrid speedup is reported. The 64-layout comparison records the clock of each row and reports same-device and cross-device estimands separately.

From the repository root:

    python -B scripts/matched_progression.py --out path/to/output/tables
    python -B scripts/narrative_figure.py --figures path/to/output/figures --audit path/to/output/narrative_figure_labels.json

The second command uses the released tables under data/tables, emits the new Figure 5 and the updated graphical abstract, and leaves the frozen solver data untouched. The other v5 figure artwork is byte-identical to the v4 artwork with these file numbers: 1–4 unchanged, 5–7 become 6–8, 8 becomes 11, 9–10 unchanged, and 11 becomes 12. The exact identity joins and complete numeric ledger are supplied in the data folder. None of these commands trains models or runs timing experiments.
