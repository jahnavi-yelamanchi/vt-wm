#!/usr/bin/env python3
"""Generate a synthetic canonical VT-WM HDF5 dataset for testing & CI."""

from __future__ import annotations

import argparse
import json

from vtwm.data.synthetic import generate_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic VT-WM HDF5 trajectories.")
    parser.add_argument("--out", type=str, required=True, help="Output HDF5 file path.")
    parser.add_argument("--num-episodes", type=int, default=8)
    parser.add_argument("--length", type=int, default=40)
    parser.add_argument("--task-name", type=str, default="synthetic_contact_task")
    parser.add_argument("--rgb-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = generate_synthetic_dataset(
        output_path=args.out,
        num_episodes=args.num_episodes,
        episode_length=args.length,
        task_name=args.task_name,
        rgb_size=args.rgb_size,
        seed=args.seed,
    )
    print(f"Generated {args.out} ({args.num_episodes} episodes x {args.length} steps)")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
