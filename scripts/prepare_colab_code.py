"""Package model code separately from the shared Drive dataset."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PACKAGES = ("config", "data", "evaluation", "model", "scripts", "training", "utils")
OSM_FILES = (
    "config/__init__.py",
    "config/data_config.py",
    "config/experiments.py",
    "config/settings.py",
    "data/__init__.py",
    "data/dataloader.py",
    "data/splits.py",
    "evaluation/__init__.py",
    "evaluation/aggregate_osm_oof.py",
    "evaluation/eval_osm_knn.py",
    "evaluation/predict_osm_knn.py",
    "model/__init__.py",
    "model/classifier.py",
    "model/embedding.py",
    "model/rbf.py",
    "model/wide_resnet.py",
    "training/__init__.py",
    "training/train_osm_knn.py",
    "utils/__init__.py",
    "utils/baseline_checkpoints.py",
    "utils/io.py",
    "utils/loops.py",
    "utils/metric_learning.py",
    "utils/metrics.py",
    "utils/osm.py",
    "utils/osm_loss.py",
    "utils/osm_pipeline.py",
    "utils/osm_reporting.py",
    "utils/representation_pipeline.py",
    "utils/reproducibility.py",
)


def code_paths(root: Path) -> list[Path]:
    paths = [*root.glob("*.py"), root / "requirements.txt"]
    for package in SOURCE_PACKAGES:
        paths.extend((root / package).rglob("*.py"))
    return sorted(paths)


def embed_osm_code(notebook_path: Path, archive: bytes) -> None:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell.get("id") == "osm-bundled-code")
    encoded = base64.b64encode(archive).decode("ascii")
    lines = textwrap.wrap(encoded, width=96)
    cell["source"] = [
        "# @title Load bundled OSM training code\n",
        "# Refresh with python -m scripts.prepare_colab_code --embed-osm-notebook.\n",
        "import base64\n",
        "\n",
        "OSM_CODE = base64.b64decode(\n",
        *(f'    "{line}"\n' for line in lines[:-1]),
        f'    "{lines[-1]}",\n',
        "    validate=True,\n",
        ")",
    ]
    notebook_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
                             encoding="utf-8")


def main() -> None:
    root = PROJECT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path)
    destination.add_argument("--embed-osm-notebook", action="store_true",
                             help="Refresh the embedded training code in the OSM Colab notebook.")
    args = parser.parse_args()
    if args.embed_osm_notebook:
        paths = [root / name for name in OSM_FILES]
    else:
        paths = code_paths(root)
    contents = {}
    for path in sorted(paths):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            parser.error(f"Code file points outside the repository: {path}")
        contents[path.relative_to(root).as_posix()] = path.read_bytes()
    metadata = {"files": {name: hashlib.sha256(data).hexdigest()
                           for name, data in contents.items()},
                "note": "Model code only. Load the shared dataset separately from Drive."}
    contents["code_package.json"] = (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in contents.items():
            archive.writestr(zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED)
    packaged_code = buffer.getvalue()
    if args.embed_osm_notebook:
        notebook_path = root / "notebooks/04_OSM_Training_Local.ipynb"
        embed_osm_code(notebook_path, packaged_code)
        print(f"Embedded {len(metadata['files'])} source files in {notebook_path}")
        return

    output = args.output or root / "outputs/colab_upload/parkinson_training_code.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(packaged_code)
    digest = hashlib.sha256(packaged_code).hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n")
    print(f"Code archive: {output}\nFiles: {len(metadata['files'])}\nSHA-256: {digest}")


if __name__ == "__main__":
    main()
