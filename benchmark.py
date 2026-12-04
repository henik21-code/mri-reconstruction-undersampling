"""Run a paired factorial benchmark and retain all trial-level outcomes."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")

from mri import fft, mask_lines, measure, noise, phantom, reconstruct

PATTERNS = ("equispaced", "variable_density")
METHODS = ("zero_fill", "quadratic", "tv")
RATES = (2, 4)
SIGMAS = (0.0, 0.06, 0.14)
GRIDS = {"quadratic": (0.002, 0.015, 0.08, 0.3),
         "tv": (0.001, 0.004, 0.012, 0.035, 0.075)}
ITERATIONS = 240


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def acquisition(case, repeat, reference, rate, pattern, sigma):
    mask = mask_lines(reference.shape[0], rate, pattern,
                      np.random.default_rng([case, rate, 987]))
    perturbation = noise(reference.shape, np.random.default_rng([case, repeat, 543]))
    return mask * (fft(reference) + sigma * perturbation), mask


def conditions():
    return product(RATES, PATTERNS, SIGMAS)


def calibrate(cases):
    chosen, rows = {}, []
    for rate, pattern, sigma in conditions():
        acquisitions = [(phantom(case), case) for case in cases]
        inputs = [(ref, *acquisition(case, 0, ref, rate, pattern, sigma))
                  for ref, case in acquisitions]
        for method, grid in GRIDS.items():
            scores = []
            for lam in grid:
                errors = []
                for ref, data, mask in inputs:
                    image = reconstruct(data, mask, method, lam, ITERATIONS)
                    errors.append(np.linalg.norm(np.abs(image)-np.abs(ref)) / np.linalg.norm(ref))
                scores.append(float(np.mean(errors)))
            selected = int(np.argmin(scores))
            chosen[rate, pattern, sigma, method] = grid[selected]
            rows.extend(dict(rate=rate, pattern=pattern, sigma=sigma, method=method,
                             lambda_value=lam, mean_nrmse=score, selected=int(i == selected))
                        for i, (lam, score) in enumerate(zip(grid, scores)))
    return chosen, rows


def summarize(rows, n_boot=4000):
    """Resample entire cases with paired conditions and nested noise repeats."""
    rng = np.random.default_rng(773)
    metrics = ("nrmse", "ssim", "psnr_db", "complex_nrmse", "background_rmse",
               "edge_width_px", "one_pixel_contrast_ratio")
    summary, effects = [], []
    for rate, pattern, sigma in conditions():
        group = [r for r in rows if (r["rate"], r["pattern"], r["sigma"]) ==
                 (rate, pattern, sigma)]
        cases = sorted({r["case"] for r in group})
        indices = rng.integers(0, len(cases), (n_boot, len(cases)))
        by_method = {}
        for method in METHODS:
            selected = [r for r in group if r["method"] == method]
            means = {}
            for metric in metrics:
                means[metric] = np.array([
                    np.mean(values) if len(values) else np.nan
                    for case in cases
                    for values in [[r[metric] for r in selected if r["case"] == case
                                    and np.isfinite(r[metric])]]
                ])
            by_method[method] = means
            for metric, values in means.items():
                usable = values[np.isfinite(values)]
                summary.append(dict(rate=rate, pattern=pattern, sigma=sigma, method=method,
                                    metric=metric, mean=float(usable.mean()) if usable.size else np.nan,
                                    cases_with_metric=len(usable), cases=len(cases),
                                    valid_trials=sum(np.isfinite(r[metric]) for r in selected),
                                    trials=len(selected)))
            noise_values = [np.mean([r["repeat_noise_rms"] for r in selected
                                     if r["case"] == case]) for case in cases]
            summary.append(dict(rate=rate, pattern=pattern, sigma=sigma, method=method,
                                metric="repeat_noise_rms", mean=float(np.mean(noise_values)),
                                cases_with_metric=len(cases), cases=len(cases),
                                valid_trials=len(selected), trials=len(selected)))
        for method in METHODS[1:]:
            delta = by_method[method]["nrmse"] - by_method["zero_fill"]["nrmse"]
            low, high = np.quantile(delta[indices].mean(axis=1), (0.025, 0.975))
            effects.append(dict(rate=rate, pattern=pattern, sigma=sigma, method=method,
                                mean_delta_nrmse=float(delta.mean()), ci_low=low, ci_high=high,
                                cases=len(cases)))
    return summary, effects


def run(output, quick):
    output.mkdir(parents=True, exist_ok=True)
    calibration_cases = list(range(10, 12 if quick else 16))
    test_cases = list(range(100, 103 if quick else 116))
    repeats = 2 if quick else 4
    chosen, tuning = calibrate(calibration_cases)
    write_csv(output / "tuning.csv", tuning)
    print("Calibration complete", flush=True)
    rows, example, traces = [], {}, []
    for case in test_cases:
        ref = phantom(case)
        for rate, pattern, sigma in conditions():
            n_trials = 1 if sigma == 0 else repeats
            inputs = [acquisition(case, rep, ref, rate, pattern, sigma) for rep in range(n_trials)]
            for method in METHODS:
                lam = chosen.get((rate, pattern, sigma, method), 0.0)
                representative = (case, rate, pattern, sigma) == (test_cases[0], 4, "variable_density", 0.06)
                trace = [] if representative and method == "tv" else None
                images = [reconstruct(data, mask, method, lam, ITERATIONS,
                                      trace if rep == 0 else None)
                          for rep, (data, mask) in enumerate(inputs)]
                spread = (np.std(images, axis=0, ddof=1) if n_trials > 1
                          else np.zeros(ref.shape))
                repeat_noise_rms = np.sqrt(np.mean(spread**2))
                for repeat, image in enumerate(images):
                    data, mask = inputs[repeat]
                    rows.append(dict(case=case, repeat=repeat, rate=rate,
                                     effective_rate=ref.shape[0]/int(mask.sum()),
                                     pattern=pattern, sigma=sigma, method=method, lambda_value=lam,
                                     repeat_noise_rms=repeat_noise_rms,
                                     relative_data_residual=np.linalg.norm(mask*fft(image)-data)/np.linalg.norm(data),
                                     **measure(image, ref, synthetic=True)))
                if representative:
                    example.update(reference=ref, mask=inputs[0][1], kspace=inputs[0][0])
                    example[method] = images[0]
                    if trace:
                        longer = []
                        extended = reconstruct(*inputs[0], method, lam, 800, longer)
                        traces.extend(dict(iteration=i, objective=o) for i, o in longer)
                        example["tv_extended"] = extended
        print(f"Finished held-out phantom {case}", flush=True)
    write_csv(output / "trials.csv", rows)
    summary, effects = summarize(rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_effects.csv", effects)
    write_csv(output / "convergence.csv", traces)
    np.savez_compressed(output / "example.npz", **example)
    metadata = dict(calibration_cases=calibration_cases, test_cases=test_cases,
                    noisy_repeats=repeats, noiseless_repeats=1, rates=RATES,
                    patterns=PATTERNS, noise_sigma=SIGMAS, lambda_grids=GRIDS,
                    iterations=ITERATIONS, bootstrap_seed=773, bootstrap_draws=4000,
                    example_case=test_cases[0], example_rate=4, example_sigma=0.06,
                    example_pattern="variable_density", python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="Small execution check.")
    args = parser.parse_args()
    run(args.out, args.quick)
