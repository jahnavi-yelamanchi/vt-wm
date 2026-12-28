"""Structured JSONL + console metrics logger."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class MetricsLogger:
    """Writes scalar metrics to a JSONL file and prints formatted lines."""

    def __init__(self, output_dir: str | Path, filename: str = "metrics.jsonl") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / filename
        self._start_time = time.time()

    def log(self, step: int, metrics: dict[str, Any], split: str = "train") -> None:
        record = {
            "step": int(step),
            "split": split,
            "elapsed_s": round(time.time() - self._start_time, 3),
        }
        for k, v in metrics.items():
            if hasattr(v, "item"):
                record[k] = float(v.item())
            elif isinstance(v, (int, float, str, bool)):
                record[k] = v
            else:
                record[k] = str(v)

        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        parts = [f"[{split}] step={step}"]
        for k, v in record.items():
            if k in ("step", "split"):
                continue
            if isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")
        print(" | ".join(parts), flush=True)
