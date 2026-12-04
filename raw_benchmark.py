"""Retrospective raw MRI evaluation with disjoint calibration/evaluation files."""

import argparse
import hashlib
from pathlib import Path
import urllib.request

import h5py
import numpy as np

from benchmark import GRIDS, ITERATIONS, METHODS, PATTERNS, write_csv
from mri import ifft, mask_lines, measure, reconstruct

CASES = ("2022061203", "2022061204", "2022061206", "2022061207",
         "2022061213", "2022061301", "2022061302", "2022062303")
SOURCE = "https://huggingface.co/datasets/mylyu/M4Raw_brain/resolve/main/multicoil_val/"


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for case in CASES:
        file = directory / f"{case}_T201.h5"
        if not file.exists():
            temporary = file.with_suffix(".part")
            urllib.request.urlretrieve(SOURCE + file.name, temporary)
            temporary.replace(file)
        files.append(file)
    return files[:2], files[2:]


def load(file, channel):
    with h5py.File(file, "r") as handle:
        kspace = handle["kspace"]
        if kspace.ndim not in (3, 4) or kspace.shape[0] < 4:
            raise ValueError(f"{file.name}: expected 3D or 4D k-space with at least four slices.")
        if kspace.ndim == 4 and not 0 <= channel < kspace.shape[1]:
            raise ValueError(f"{file.name}: channel {channel} is out of bounds.")
        indices = [kspace.shape[0] * part // 4 for part in (1, 2, 3)]
        for index in indices:
            array = kspace[index] if kspace.ndim == 3 else kspace[index, channel]
            if not np.iscomplexobj(array) or not np.isfinite(array).all():
                raise ValueError(f"{file.name}: expected finite complex samples.")
            # Store phase encoding along the solver's first axis.
            yield index, array.T.astype(np.complex128)


def prepare(files, channel, rate, pattern):
    for case, file in enumerate(files):
        for index, kspace in load(file, channel):
            support = np.any(kspace != 0, axis=1)
            n = kspace.shape[0]
            mask = mask_lines(n, rate, pattern, np.random.default_rng([case, rate, 89]),
                              support=support)
            center_count = max(1, round(0.08 * n))
            start = n // 2 - center_count // 2
            center = np.zeros_like(kspace)
            center[start:start+center_count] = kspace[start:start+center_count]
            scale = np.abs(ifft(center)).max()
            yield file.name, index, mask*kspace/scale, mask, ifft(kspace/scale), int(support.sum())


def checksum(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sensitivity(calibration, output, channel):
    """Explore a lower penalty grid on calibration only, after the main study."""
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for rate in (2, 4):
        for pattern in PATTERNS:
            inputs = list(prepare(calibration, channel, rate, pattern))
            for method, grid in {"zero_fill": (0.0,), "quadratic": (0.0002, 0.0006),
                                 "tv": (0.00003, 0.0001, 0.0003)}.items():
                for lam in grid:
                    scores = [measure(reconstruct(data, mask, method, lam, ITERATIONS), ref)["nrmse"]
                              for _, _, data, mask, ref, _ in inputs]
                    rows.append(dict(rate=rate, pattern=pattern, method=method,
                                     lambda_value=lam, mean_nrmse=np.mean(scores)))
            print(f"Calibration sensitivity complete: {pattern}, R={rate}", flush=True)
    write_csv(output / "raw_calibration_sensitivity.csv", rows)


def run(calibration, evaluation, output, channel):
    all_files = [*calibration, *evaluation]
    hashes = [checksum(file) for file in all_files]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Calibration and evaluation require distinct raw files.")
    output.mkdir(parents=True, exist_ok=True)
    manifest = [dict(file=f.name, sha256=digest, split="calibration" if i < len(calibration)
                     else "evaluation", channel=channel)
                for i, (f, digest) in enumerate(zip(all_files, hashes))]
    write_csv(output / "raw_manifest.csv", manifest)
    rows, tuning = [], []
    example = {}
    for rate in (2, 4):
        for pattern in PATTERNS:
            inputs = list(prepare(calibration, channel, rate, pattern))
            chosen = {"zero_fill": 0.0}
            for method, grid in GRIDS.items():
                scores = []
                for lam in grid:
                    scores.append(np.mean([
                        measure(reconstruct(data, mask, method, lam, ITERATIONS), ref)["nrmse"]
                        for _, _, data, mask, ref, _ in inputs]))
                selected = int(np.argmin(scores))
                chosen[method] = grid[selected]
                tuning.extend(dict(rate=rate, pattern=pattern, method=method, lambda_value=lam,
                                   mean_nrmse=score, selected=int(i == selected))
                              for i, (lam, score) in enumerate(zip(grid, scores)))
            for file, index, data, mask, ref, count in prepare(evaluation, channel, rate, pattern):
                representative = (rate == 4 and pattern == "variable_density"
                                  and file == evaluation[0].name and not example)
                for method in METHODS:
                    image = reconstruct(data, mask, method, chosen[method], ITERATIONS)
                    rows.append(dict(file=file, slice=index, rate=rate, pattern=pattern,
                                     source_lines=count, sampled_lines=int(mask.sum()),
                                     relative_acceleration=count/int(mask.sum()),
                                     method=method, lambda_value=chosen[method],
                                     **measure(image, ref)))
                    if representative:
                        example.update(reference=ref.T, **{method: image.T})
            print(f"Raw MRI complete: {pattern}, R={rate}", flush=True)
    write_csv(output / "raw_trials.csv", rows)
    write_csv(output / "raw_tuning.csv", tuning)
    np.savez_compressed(output / "raw_example.npz", **example)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m4raw", type=Path, help="Cache/download the eight reference M4Raw files.")
    parser.add_argument("--calibration", type=Path, nargs="+")
    parser.add_argument("--evaluation", type=Path, nargs="+")
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--sensitivity-only", action="store_true",
                        help="Run the lower-penalty check on calibration files only.")
    args = parser.parse_args()
    if args.m4raw and args.calibration is None and args.evaluation is None:
        calibration, evaluation = download(args.m4raw)
    elif not args.m4raw and args.calibration and args.evaluation:
        calibration, evaluation = args.calibration, args.evaluation
    else:
        parser.error("Use --m4raw or both --calibration and --evaluation.")
    if args.sensitivity_only:
        sensitivity(calibration, args.out, args.channel)
    else:
        run(calibration, evaluation, args.out, args.channel)
