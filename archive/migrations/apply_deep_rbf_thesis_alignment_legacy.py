"""Apply the supplied Deep-RBF v2 files to an existing repository checkout.

Run from the unpacked bundle, for example:
  python apply_deep_rbf_thesis_alignment.py --repo-root /path/to/ParkinsonAiResearch
The script checks every expected source fragment before writing anything and
creates .pre_thesis_alignment.bak backups for replaced files.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil



def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one match for {label}; found {count}. No files were written.")
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    bundle = Path(__file__).resolve().parent

    replacements: dict[Path, str] = {}

    # Full replacements for the two training entry points.
    replacements[repo / "train_deep_rbf.py"] = (bundle / "train_deep_rbf.py").read_text(encoding="utf-8")
    replacements[repo / "train_deep_rbf_all_folds.py"] = (bundle / "train_deep_rbf_all_folds.py").read_text(encoding="utf-8")

    pipeline_path = repo / "utils" / "rbf_pipeline.py"
    pipeline = pipeline_path.read_text(encoding="utf-8")
    pipeline = replace_once(
        pipeline,
        'DEEP_RBF_FORMAT_VERSION = "deep-rbf-thesis-v1"',
        'DEEP_RBF_FORMAT_VERSION = "deep-rbf-thesis-v2"\nSUPPORTED_DEEP_RBF_FORMAT_VERSIONS = {"deep-rbf-thesis-v1", DEEP_RBF_FORMAT_VERSION}',
        "DeepRBF checkpoint format constant",
    )
    pipeline = replace_once(
        pipeline,
        '"group-level balancing follows thesis p. 100. The thesis does not specify the RBF output width, "\n    "literal augmentation transform, exact margin values or threshold-selection objective."',
        '"four-group replacement oversampling follows thesis pp. 88 and 100; configurable train-only "\n    "rotation/flip/noise operations follow thesis p. 88. Numeric augmentation settings, RBF output width, "\n    "exact margins and the final threshold-selection objective remain project choices where the thesis is silent."',
        "DeepRBF fidelity note",
    )
    pipeline = replace_once(
        pipeline,
        'if checkpoint.get("format_version") != DEEP_RBF_FORMAT_VERSION:',
        'if checkpoint.get("format_version") not in SUPPORTED_DEEP_RBF_FORMAT_VERSIONS:',
        "DeepRBF checkpoint loader version guard",
    )
    replacements[pipeline_path] = pipeline

    readme_path = repo / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    readme = replace_once(
        readme,
        'Metric learning and RBF implementation: [64-D contrastive + KNN and RBF L1/L2](README/METRIC_LEARNING_AND_RBF.md).\nRun `train_representation.py` after a fold-specific baseline, then reload with `eval_representation.py`.\n\nThe RBF branch is a learned-centre prototype; metric learning currently covers\ncontrastive + KNN and Triplet + KNN. See the [implementation audit](README/IMPLEMENTATION_AUDIT.md)\nfor source fidelity, test results and remaining methods.',
        'Legacy metric-learning comparator: [64-D contrastive + KNN and centre-RBF L1/L2](README/METRIC_LEARNING_AND_RBF.md).\n\nThesis-oriented affine Deep-RBF: [implementation, v2 augmentation/oversampling protocol and run commands](README/DEEP_RBF_THESIS_ALIGNMENT.md).\nTrain with `train_deep_rbf.py` (one fold) or `train_deep_rbf_all_folds.py` (fold range), then evaluate with `eval_deep_rbf.py`.',
        "root README RBF routing",
    )
    replacements[readme_path] = readme

    # Mark the old audit/comparator documentation as historical rather than silently
    # allowing its learned-centre statements to describe the affine Deep-RBF branch.
    audit_path = repo / "README" / "IMPLEMENTATION_AUDIT.md"
    audit = audit_path.read_text(encoding="utf-8")
    audit = replace_once(
        audit,
        '# Representation learning and RBF implementation audit\n',
        '# Historical B4 representation-learning and centre-RBF comparator audit\n\n> This document describes the legacy `train_representation.py --branch rbf` centre-RBF comparator. It does not describe the separate affine Deep-RBF pipeline in `train_deep_rbf.py`. For the latter, see [DEEP_RBF_THESIS_ALIGNMENT.md](DEEP_RBF_THESIS_ALIGNMENT.md).\n',
        "historical audit heading",
    )
    replacements[audit_path] = audit

    comparator_path = repo / "README" / "METRIC_LEARNING_AND_RBF.md"
    comparator = comparator_path.read_text(encoding="utf-8")
    comparator = replace_once(
        comparator,
        '# Metric learning and learned-centre RBF\n',
        '# Legacy metric-learning and learned-centre RBF comparator\n\n> This document covers the older `train_representation.py` comparator only. It is not the thesis-oriented affine Deep-RBF implementation. See [DEEP_RBF_THESIS_ALIGNMENT.md](DEEP_RBF_THESIS_ALIGNMENT.md) for the separate affine head and its v2 training protocol.\n',
        "legacy comparator heading",
    )
    replacements[comparator_path] = comparator

    # Ensure all source files and expected fragments are present before making changes.
    required = [
        repo / "train_deep_rbf.py",
        repo / "train_deep_rbf_all_folds.py",
        pipeline_path,
        readme_path,
        audit_path,
        comparator_path,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Repository root is incomplete; missing: " + ", ".join(missing))

    new_files = {
        repo / "data" / "rbf_augmentation.py": bundle / "data" / "rbf_augmentation.py",
        repo / "utils" / "rbf_training.py": bundle / "utils" / "rbf_training.py",
        repo / "tests" / "test_deep_rbf_augmentation.py": bundle / "tests" / "test_deep_rbf_augmentation.py",
        repo / "tests" / "test_deep_rbf_rng.py": bundle / "tests" / "test_deep_rbf_rng.py",
        repo / "README" / "DEEP_RBF_THESIS_ALIGNMENT.md": bundle / "README" / "DEEP_RBF_THESIS_ALIGNMENT.md",
    }
    for target, source in new_files.items():
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {target}")
        if not source.is_file():
            raise FileNotFoundError(f"Bundle file is missing: {source}")

    # Back up every replaced file, then write. New files are copied last.
    for target, content in replacements.items():
        backup = target.with_name(target.name + ".pre_thesis_alignment.bak")
        if not backup.exists():
            shutil.copy2(target, backup)
        target.write_text(content, encoding="utf-8")
    for target, source in new_files.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    print("Deep-RBF v2 alignment applied.")
    print("Updated files:")
    for target in replacements:
        print(" -", target.relative_to(repo))
    print("Added files:")
    for target in new_files:
        print(" -", target.relative_to(repo))
    print("Backups use the suffix .pre_thesis_alignment.bak")
    print("Next: python -m pytest -q tests/test_deep_rbf_augmentation.py tests/test_deep_rbf_rng.py tests/test_deep_rbf_thesis.py tests/test_deep_rbf_critical_fixes.py")


if __name__ == "__main__":
    main()
