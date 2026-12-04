# Quantitative Evaluation of MRI Reconstruction Under K-Space Undersampling

**Noise, artefacts and regularization**  
Computational medical imaging research portfolio · Biomedical Engineering, ISIFC

![Reconstruction from a simulated R=4 variable-density acquisition at complex noise RMS 0.06](results/gallery.png)

This project quantifies how the Cartesian phase-encoding mask and reconstruction penalty affect image error, noise propagation and fine detail. It compares zero-filled inverse FFT, quadratic gradient regularization and iterative complex total variation (TV) on the same measurements. The study has two arms: a controlled simulation and a retrospective evaluation on acquired M4Raw brain k-space.

In the simulation, TV lowered magnitude NRMSE in all 12 conditions, while recovery of a one-pixel feature remained limited. In the acquired-data experiment, the tested TV configurations had higher NRMSE than zero-fill in each of the four conditions.

The [technical report](MRI_Research_Report.pdf) interprets the results and discusses methodological limitations. [METHODS](METHODS.md) documents the model, solver, metrics and experimental design.

## Reproduce the results

Use Python 3.11 or later. Run these commands from the extracted project directory.

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` in macOS/Linux. Then run:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py --out reproduced
python figures.py --out reproduced
```

The full CPU simulation takes a few minutes or longer, depending on hardware. For a smaller execution check, run `python benchmark.py --quick --out smoke`. Quick-run metrics use a smaller case set and should be treated as a software check.

To reproduce the raw MRI arm, allow approximately 100 MB for the source data. The download uses the public [M4Raw release](https://huggingface.co/datasets/mylyu/M4Raw_brain) under CC BY 4.0. Input HDF5 files are fetched on demand. The package includes source filenames and SHA-256 hashes for verification.

```bash
python -m pip install -r requirements-raw.txt
python raw_benchmark.py --m4raw data/m4raw --out reproduced
python raw_benchmark.py --m4raw data/m4raw --sensitivity-only --out reproduced
python figures.py --out reproduced
```

The optional custom input path accepts centered complex Cartesian HDF5 with `kspace[slice, channel, readout, phase_encode]` or `kspace[slice, readout, phase_encode]`. Pass files from mutually exclusive subjects. Use fully observed reference acquisitions where available and verify the axis and support before interpreting results. This path computes its own single-channel reference on the stored grid. It does not implement the official fastMRI evaluation protocol.

```bash
python raw_benchmark.py --calibration data/cal.h5 --evaluation data/eval.h5 --out reproduced
```

## Source and outputs

| File | Purpose |
| --- | --- |
| `mri.py` | Fourier and gradient operators, masks, complex noise, solvers, phantom and metrics |
| `benchmark.py` | Calibration, factorial simulation and paired case-level bootstrap |
| `raw_benchmark.py` | Real k-space ingestion, retrospective masks and evaluation |
| `figures.py` | Regenerates visualizations from saved experiments |
| `test_mri.py` | Operator, solver, sampling, noise and metric checks |
| `results/protocol.json` | Case IDs, noise levels, regularization grids, seeds and software versions |
| `results/tuning.csv`, `results/trials.csv` | Calibration scores and trial-level synthetic measurements |
| `results/summary.csv`, `results/paired_effects.csv` | Condition summaries and paired NRMSE differences |
| `results/raw_manifest.csv`, `results/raw_tuning.csv`, `results/raw_trials.csv` | Raw data provenance, calibration and per-slice results |
| `results/raw_calibration_sensitivity.csv` | Post hoc check of smaller penalties on calibration scans |
| `results/convergence.csv` | Representative TV objective through 800 iterations |
| `results/*example.npz` | Representative reconstruction arrays used to plot the galleries |

## Interpretation

The simulation has exact complex ground truth. The raw arm takes one channel from a multichannel acquisition to preserve measurements compatible with the forward model. Its source-data inverse FFT is a channel-specific reference with scanner noise and acquisition limitations. Slice-level scores describe agreement with that reference. The code targets a research portfolio and is intended for educational use.

**Data attribution** · M4Raw brain MRI data and the derived raw gallery are based on Lyu et al. (2023), [Scientific Data 10, 264](https://doi.org/10.1038/s41597-023-02181-4), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing in this project includes single-channel extraction, retrospective phase-encoding masks and reconstruction.
