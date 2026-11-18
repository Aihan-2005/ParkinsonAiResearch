"""Regression checks for the canonical CPU/GPU Deep-RBF Colab notebook."""

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "DeepRBF_Colab_CPU_GPU.ipynb"


def _notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def test_canonical_notebook_code_cells_are_valid_python():
    notebook = _notebook()
    assert notebook["nbformat"] == 4
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell.get("source", [])), filename=f"notebook-cell-{index}")


def test_canonical_notebook_keeps_cpu_gpu_and_separate_l1_l2_runs():
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in _notebook()["cells"]
    )
    assert 'DEVICE_MODE = "auto"' in source
    assert 'DISTANCES_TO_RUN = ["l1", "l2"]' in source
    assert "audit_deep_rbf_readiness.py" in source
    assert "eval_deep_rbf.py" in source
    assert "heldout_test_loaded_or_evaluated" in source


def test_notebook_does_not_reference_the_removed_overlay_duplicates():
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in _notebook()["cells"]
    )
    assert "overlay/utils/rbf_training.py" not in source
    assert "overlay/scripts/audit_deep_rbf_baselines.py" not in source
