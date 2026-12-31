"""
Load functions and constants out of Phase2_Scaling_Study.ipynb without running it.

The notebook is standalone, so its metric code lives only in its cells. The tests and
scripts/verify.py use this module to exercise that code itself, not a second copy.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent / "Phase2_Scaling_Study.ipynb"


def load(names: set[str], **extra) -> dict:
    """Execute only the named functions and top-level assignments, in notebook order."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    space = {"np": np, "torch": torch, "F": F, "json": json, "math": math,
             "hashlib": hashlib, "Path": Path}
    found: set[str] = set()
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or not any(name in source for name in names):
            continue
        try:
            nodes = ast.parse(source).body
        except SyntaxError:  # a cell with shell commands
            continue
        for node in nodes:
            if isinstance(node, ast.FunctionDef):
                defined = {node.name}
            elif isinstance(node, ast.Assign):
                defined = {t.id for t in node.targets if isinstance(t, ast.Name)}
            else:
                continue
            if defined & names:
                exec(compile(ast.Module([node], []), str(NOTEBOOK), "exec"), space)
                found |= defined
    if names - found:
        raise KeyError(f"not in the notebook: {sorted(names - found)}")
    space.update(extra)  # the functions look their globals up in this same dict
    return space


METRICS = {"LABEL_NAMES", "NUM_CLASSES", "ECE_BINS", "macro_f1", "softmax_np",
           "expected_calibration_error", "fit_temperature", "evaluate_from_logits"}
REPORT = METRICS | {"MODELS", "DATASET", "SEEDS_3B", "SEED_7B", "MAX_STEPS",
                    "sha256_file", "agg", "build_report"}
