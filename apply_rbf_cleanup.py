from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DUPLICATES = (
    ROOT / "utils" / "deep_rbf.py",
    ROOT / "utils" / "deep_rbf_thresholds.py",
    ROOT / "tests" / "test_deep_rbf_final_notebook.py",
)
REQUIRED = (
    ROOT / "training" / "deep_rbf.py",
    ROOT / "training" / "deep_rbf_folds.py",
    ROOT / "scripts" / "diagnose_deep_rbf_margins.py",
    ROOT / "evaluation" / "deep_rbf.py",
    ROOT / "evaluation" / "deep_rbf_thresholds.py",
    ROOT / "utils" / "rbf_pipeline.py",
)


def main() -> None:
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED if not path.is_file()]
    if missing:
        raise SystemExit(
            "RBF cleanup was not applied: required project files are missing:\n  "
            + "\n  ".join(missing)
            + "\nExtract this overlay into the repository root, then run it again."
        )

    training_source = (ROOT / "training" / "deep_rbf.py").read_text(encoding="utf-8")
    folds_source = (ROOT / "training" / "deep_rbf_folds.py").read_text(encoding="utf-8")
    margin_source = (ROOT / "scripts" / "diagnose_deep_rbf_margins.py").read_text(encoding="utf-8")

    version_match = re.search(
        r'^MARGIN_REPORT_FORMAT_VERSION\s*=\s*["\']([^"\']+)["\']',
        training_source,
        flags=re.MULTILINE,
    )
    margin_version_match = re.search(
        r'^FORMAT_VERSION\s*=\s*["\']([^"\']+)["\']',
        margin_source,
        flags=re.MULTILINE,
    )
    if not version_match or not margin_version_match:
        raise SystemExit("Could not verify the margin-report format versions.")
    if version_match.group(1) != margin_version_match.group(1):
        raise SystemExit(
            "Margin report version mismatch: training expects "
            f"{version_match.group(1)!r}, calibration writes {margin_version_match.group(1)!r}."
        )
    if '"--margin-report"' not in training_source:
        raise SystemExit("The canonical training module does not accept --margin-report.")
    if '"--margin-report"' not in folds_source:
        raise SystemExit("The fold runner does not forward --margin-report.")

    # Refuse to delete a module if project Python/notebook code still imports it.
    import_patterns = (
        re.compile(r"^\s*from\s+utils\.deep_rbf\s+import\b", re.MULTILINE),
        re.compile(r"^\s*import\s+utils\.deep_rbf(?:\s|$|,)", re.MULTILINE),
        re.compile(r"^\s*from\s+utils\.deep_rbf_thresholds\s+import\b", re.MULTILINE),
        re.compile(r"^\s*import\s+utils\.deep_rbf_thresholds(?:\s|$|,)", re.MULTILINE),
        re.compile(r"^\s*from\s+utils\s+import\s+.*\bdeep_rbf\b", re.MULTILINE),
        re.compile(r"^\s*from\s+utils\s+import\s+.*\bdeep_rbf_thresholds\b", re.MULTILINE),
    )
    references: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".ipynb"}:
            continue
        if ".git" in path.parts or path in DUPLICATES:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if any(pattern.search(content) for pattern in import_patterns):
            references.append(str(path.relative_to(ROOT)))

    if references:
        raise SystemExit(
            "Cleanup stopped because code still imports one of the duplicate utils modules:\n  "
            + "\n  ".join(references)
            + "\nUpdate those imports before removing the duplicate files."
        )

    removed = []
    for path in DUPLICATES:
        if path.is_file():
            path.unlink()
            removed.append(str(path.relative_to(ROOT)))

    print("RBF cleanup completed.")
    print("Canonical training implementation: training/deep_rbf.py")
    print("Canonical threshold implementation: evaluation/deep_rbf_thresholds.py")
    print("Removed duplicate/obsolete files:")
    if removed:
        for name in removed:
            print(f"  - {name}")
    else:
        print("  (already clean)")


if __name__ == "__main__":
    main()
