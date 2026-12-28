#!/usr/bin/env python3
"""Format thesis reference tables and aggregate local evaluation JSON outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _print_thesis_tables() -> None:
    print("### Table 5.1 — LIBERO Success Rates (%, Thesis Reference)")
    print("| Method | Spatial | Object | Goal | Long | Avg |")
    print("|---|---:|---:|---:|---:|---:|")
    print("| Scratch BC | 48.3 ± 2.1 | 52.7 ± 1.8 | 44.9 ± 2.4 | 24.6 ± 3.1 | 42.6 |")
    print("| R3M BC | 63.8 ± 1.6 | 68.4 ± 1.4 | 58.2 ± 1.9 | 36.1 ± 2.5 | 56.6 |")
    print("| VT-WM (no tactile) BC | 69.5 ± 1.3 | 72.9 ± 1.5 | 62.7 ± 1.7 | 40.4 ± 2.2 | 61.4 |")
    print("| **VT-WM (full) BC** | **74.1 ± 1.2** | **76.3 ± 1.3** | **67.9 ± 1.5** | **46.2 ± 2.0** | **66.1** |")
    print()
    print("### Table 5.3 — Real-World Franka + AnySkin Success Rates (%, Thesis Reference)")
    print("| Method | Peg | USB | Drawer | Cloth | Zipper | Avg |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    print("| Vision-only BC | 60 | 44 | 24 | 36 | 28 | 38 |")
    print("| ACT | 64 | 48 | 28 | 40 | 32 | 42 |")
    print("| Diffusion Policy | 68 | 52 | 32 | 44 | 36 | 46 |")
    print("| VT-WM (vision only) | 72 | 56 | 40 | 48 | 40 | 51 |")
    print("| VT-WM (full) | 84 | 72 | 60 | 60 | 52 | 61 |")
    print("| **VT-WM (full) + rollout filter** | **84** | **76** | **60** | **60** | **56** | **63** |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Print thesis reference tables or aggregate eval JSONs.")
    parser.add_argument("--eval-jsons", type=str, nargs="*", default=[])
    args = parser.parse_args()

    _print_thesis_tables()
    if args.eval_jsons:
        print("\n### Measured Evaluation Runs")
        print("| Suite | Policy Mode | Rollout Filter | Zero Tac Inf | Success (%) |")
        print("|---|---|---|---|---:|")
        for p in args.eval_jsons:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            print(
                f"| {data['suite']} | {data['policy_mode']} | {data['use_rollout_filter']} | "
                f"{data['zero_tactile_at_inference']} | {data['overall_success_rate_pct']:.2f} |"
            )


if __name__ == "__main__":
    main()
