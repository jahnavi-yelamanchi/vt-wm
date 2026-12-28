"""Visuo-Tactile World Models (VT-WM) for Dexterous Manipulation.

Official reference implementation for the NYU Tandon MS Thesis:
"Visuo-Tactile World Models for Dexterous Manipulation:
From Simulation Benchmarks to Real-World Skin Sensing"
Jahnavi Yelamanchi (May 2026).
"""

__version__ = "0.1.0"

MODALITY_ORDER = (
    "rgb_third",
    "rgb_wrist",
    "depth",
    "proprio",
    "tactile_left",
    "tactile_right",
)

__all__ = ["__version__", "MODALITY_ORDER"]
