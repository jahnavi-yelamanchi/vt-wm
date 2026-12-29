#!/usr/bin/env python3
"""Post-process a LIBERO-T suite directory: calibrate contact labels (>2.5 N) and symlog intended_contact."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import h5py
import numpy as np

from vtwm.models.rollout_filter import compute_intended_contact_labels


def postprocess_suite(suite_dir: str | Path, contact_threshold_n: float = 2.5, fps: float = 30.0) -> dict:
    root = Path(suite_dir)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {"suite": root.name, "tasks": {}}

    for p in sorted(glob.glob(str(root / "*.hdf5"))):
        name = Path(p).stem
        with h5py.File(p, "r+") as f:
            data = f["data"]
            all_sym = []
            for k in sorted(data.keys()):
                t30 = data[k]["obs"]["tactile_30d"][:]
                t30_sym = np.sign(t30) * np.log1p(np.abs(t30))
                all_sym.append(t30_sym)
                # Binary contact label above the 30-D Gaussian noise floor (sqrt(30)*0.25 ~= 1.37 N)
                c_lbl = (np.linalg.norm(t30, axis=-1) > contact_threshold_n).astype(np.int64)
                data[k]["obs"]["contact_label"][...] = c_lbl

            cat_sym = np.concatenate(all_sym, axis=0)
            energies_sym = np.linalg.norm(cat_sym, axis=-1)
            med = float(np.median(energies_sym))
            mean = float(np.mean(energies_sym))
            std = float(np.std(energies_sym))
            thresh_sym = med + 1.0 * std

            pos_rates, int_rates = [], []
            for k in sorted(data.keys()):
                t30 = data[k]["obs"]["tactile_30d"][:]
                t30_sym = np.sign(t30) * np.log1p(np.abs(t30))
                intended, _ = compute_intended_contact_labels(
                    t30_sym, fps=fps, min_duration_s=0.2, threshold=thresh_sym
                )
                data[k]["obs"]["intended_contact"][...] = intended
                data[k].attrs["tactile_threshold"] = thresh_sym
                pos_rates.append(float(data[k]["obs"]["contact_label"][:].mean()))
                int_rates.append(float(intended.mean()))

            data.attrs["tactile_threshold"] = thresh_sym
            data.attrs["tactile_symlog_mean_energy"] = mean
            data.attrs["tactile_symlog_median_energy"] = med
            data.attrs["tactile_symlog_std_energy"] = std

            entry = summary.setdefault("tasks", {}).setdefault(name, {})
            entry["tactile_symlog_mean_energy"] = mean
            entry["tactile_symlog_median_energy"] = med
            entry["tactile_symlog_std_energy"] = std
            entry["tactile_symlog_threshold"] = thresh_sym
            entry["contact_positive_rate"] = round(float(np.mean(pos_rates)), 4)
            entry["intended_contact_rate"] = round(float(np.mean(int_rates)), 4)
            print(
                f"[{root.name}] {name[:48]:48s} | contact={np.mean(pos_rates):.2f} "
                f"| intended={np.mean(int_rates):.2f} | symlog_thr={thresh_sym:.2f}"
            )

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Updated {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate LIBERO-T contact and intended-contact labels.")
    parser.add_argument("--suite-dir", type=str, required=True)
    parser.add_argument("--contact-threshold-n", type=float, default=2.5)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    postprocess_suite(args.suite_dir, contact_threshold_n=args.contact_threshold_n, fps=args.fps)


if __name__ == "__main__":
    main()
