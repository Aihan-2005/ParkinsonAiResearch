"""Idempotently update historical README statements after applying OSM add-on."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replace_once(path: Path, old: str, new: str, *, required: bool = True) -> bool:
    text = path.read_text(encoding="utf-8")
    if new in text:
        return False
    if old not in text:
        if required:
            raise RuntimeError(f"Expected historical README text not found in {path}: {old!r}")
        return False
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return True


def main() -> None:
    audit = ROOT / "README" / "IMPLEMENTATION_AUDIT.md"
    metric = ROOT / "README" / "METRIC_LEARNING_AND_RBF.md"
    cv07 = ROOT / "README" / "CV07_TRIPLET_KNN.md"

    audit_text = audit.read_text(encoding="utf-8")
    update = (
        "**OSM update (2026-11-17):** a separate OSM + KNN branch is now present; "
        "see [OSM_IMPLEMENTATION.md](OSM_IMPLEMENTATION.md). The historical B4 "
        "tables below describe the earlier comparator and do not inventory this "
        "new branch. OSM does not replace CV04 or CV07.\n\n"
    )
    if update not in audit_text:
        marker = "**Date:** 2026-11-11\n\n"
        if marker not in audit_text:
            raise RuntimeError("Could not find the date marker in README/IMPLEMENTATION_AUDIT.md")
        audit_text = audit_text.replace(marker, marker + update, 1)
    audit_text = audit_text.replace(
        "| OSM, GMML | Not implemented |",
        "| OSM + KNN | Implemented separately; see `OSM_IMPLEMENTATION.md` |\n| GMML | Not implemented |",
        1,
    )
    audit.write_text(audit_text, encoding="utf-8")

    replace_once(
        metric,
        "CV07 implements Triplet + KNN. OSM and GMML remain later comparisons.",
        "CV07 implements Triplet + KNN. OSM + KNN is now a separate branch; see "
        "[OSM_IMPLEMENTATION.md](OSM_IMPLEMENTATION.md). GMML remains a later comparison.",
    )
    replace_once(
        cv07,
        "OSM and GMML are outside this implementation. No new dependency is required.",
        "OSM is implemented as a separate branch; see [OSM_IMPLEMENTATION.md](OSM_IMPLEMENTATION.md). "
        "GMML is outside this CV07 implementation. No new dependency is required.",
    )
    print("Updated historical README references to the separate OSM branch.")


if __name__ == "__main__":
    main()
