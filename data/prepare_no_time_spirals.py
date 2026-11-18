"""Recover development trace pairings and render black-and-white spiral PNGs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from config import DATA, ROOT_DIR
from utils.io import sha256_file, write_json


SIZE = (640, 480)
STROKE_WIDTH = 9
MATCH_RADIUS = 4.8
MIN_IOU = 0.65
MIN_POINT_COVERAGE = 0.98
MIN_IOU_MARGIN = 0.20


@dataclass(frozen=True)
class Stroke:
    index: int
    start: int
    points: np.ndarray

    def crop(self, first: int, last: int) -> Stroke:
        return Stroke(self.index, self.start + first, self.points[first:len(self.points) - last])


@dataclass(frozen=True)
class TraceMatch:
    path: Path
    strokes: tuple[Stroke, ...]
    iou: float
    point_coverage: float


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")
        return reader.fieldnames, list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def trace_candidates(path: Path) -> list[tuple[tuple[Stroke, ...], np.ndarray]]:
    lines = json.loads(path.read_text(encoding="utf-8-sig"))["lines"]
    strokes = []
    for index, line in enumerate(lines):
        points = np.asarray([(p["x"], -p["y"]) for p in line["points"]], dtype=float)
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite point in {path}, stroke {index}")
        if len(points) >= 2:
            strokes.append(Stroke(index, 0, points))
    if not strokes:
        raise ValueError(f"Trace has no multi-point stroke: {path}")

    # Exports can contain brief setup strokes and unplotted endpoints. Compare a
    # bounded set of such variants against the observed scatter plot geometry.
    groups = [strokes, [s for s in strokes if len(s.points) > 3], [max(strokes, key=lambda s: len(s.points))]]
    candidates = {}
    for group in groups:
        for trim_first, trim_last in ((0, 0), (0, 1), (1, 0), (1, 1)):
            variants = (
                tuple(s.crop(trim_first, trim_last) for s in group),
                tuple(s.crop(trim_first if i == 0 else 0, trim_last if i == len(group) - 1 else 0)
                      for i, s in enumerate(group)),
            )
            for variant in variants:
                selected = tuple(s for s in variant if len(s.points) >= 2)
                if not selected:
                    continue
                key = tuple((s.index, s.start, len(s.points)) for s in selected)
                if key in candidates:
                    continue
                points = np.concatenate([s.points for s in selected])
                span = np.ptp(points, axis=0)
                if (span > 0).all():
                    normalized = (points - points.min(axis=0)) / span
                    candidates[key] = (selected, normalized)
    return list(candidates.values())


def match_trace(
    image_path: Path,
    trace_options: dict[Path, list[tuple[tuple[Stroke, ...], np.ndarray]]],
    drawing_id: str,
) -> tuple[TraceMatch, float]:
    with Image.open(image_path) as source:
        rgba = source.convert("RGBA")
        rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    foreground = np.asarray(rgb).min(axis=2) < 245
    y, x = np.where(foreground)
    if not x.size:
        raise ValueError(f"Empty reference PNG: {image_path}")
    lower = np.array([x.min(), y.min()])
    upper = np.array([x.max(), y.max()])
    center_span = upper - lower - 2 * MATCH_RADIUS
    if (center_span <= 0).any():
        raise ValueError(f"Reference PNG is too small to match: {image_path}")

    matches = []
    for path, candidates in trace_options.items():
        best = None
        for strokes, normalized in candidates:
            points = lower + MATCH_RADIUS + normalized * center_span
            canvas = Image.new("1", rgb.size)
            draw = ImageDraw.Draw(canvas)
            for px, py in points:
                draw.ellipse((round(px - MATCH_RADIUS), round(py - MATCH_RADIUS),
                              round(px + MATCH_RADIUS), round(py + MATCH_RADIUS)), fill=1)
            scatter = np.asarray(canvas)
            iou = float(np.count_nonzero(scatter & foreground) / np.count_nonzero(scatter | foreground))
            px, py = points.round().astype(int).T
            coverage = float(foreground[py, px].mean())
            score = (min(coverage, MIN_POINT_COVERAGE), iou, len(points))
            if best is None or score > best[0]:
                best = (score, TraceMatch(path, strokes, iou, coverage))
        if best is not None:
            matches.append(best[1])
    if not matches:
        raise ValueError(f"No viable TXT candidates for {drawing_id}")
    matches.sort(key=lambda match: match.iou, reverse=True)
    match = matches[0]
    alternative = matches[1].iou if len(matches) > 1 else 0.0
    if (match.iou < MIN_IOU or match.point_coverage < MIN_POINT_COVERAGE
            or match.iou - alternative < MIN_IOU_MARGIN):
        raise ValueError(
            f"Unverified match for {drawing_id}: {match.path.name}, "
            f"overlap={match.iou:.3f}, point coverage={match.point_coverage:.3f}, next={alternative:.3f}"
        )
    return match, alternative


def render_strokes(strokes: tuple[Stroke, ...]) -> Image.Image:
    width, height = SIZE
    scale = 3
    points = np.concatenate([s.points for s in strokes])
    lower = points.min(axis=0)
    # Match the full-frame aspect of the exported scatter plots, with 10 px margins.
    fit = (np.array([width, height]) - 21) / np.ptp(points, axis=0)
    canvas = Image.new("L", (width * scale, height * scale), 255)
    draw = ImageDraw.Draw(canvas)
    line_width = STROKE_WIDTH * scale
    radius = line_width // 2
    for stroke in strokes:
        coords = [tuple(point) for point in np.rint(((stroke.points - lower) * fit + 10) * scale).astype(int)]
        draw.line(coords, fill=0, width=line_width, joint="curve")
        for x, y in (coords[0], coords[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=0)
    return canvas.resize(SIZE, Image.Resampling.LANCZOS)


def prepare(manifest: Path, trace_inventory: Path, root: Path, output: Path) -> dict:
    fields, rows = read_csv(manifest)
    development_rows = [r for r in rows if r["partition"] == "development" and r["cv_eligible"] == "true"]
    roster = {r["drawing_id"]: r for r in development_rows}
    if not roster:
        raise ValueError("The manifest has no eligible development drawings")
    _, traces = read_csv(trace_inventory)
    traces_by_participant = defaultdict(list)
    for row in traces:
        traces_by_participant[row["participant_id"]].append(root / row["trace_path"])

    matches = {}
    options = {}
    used_traces = set()
    for drawing_id, row in sorted(roster.items()):
        participant = row["participant_id"]
        if participant not in options:
            options[participant] = {path: trace_candidates(path) for path in traces_by_participant[participant]}
        match, alternative = match_trace(root / row["image_path"], options[participant], drawing_id)
        if match.path in used_traces:
            raise ValueError(f"The same trace matched multiple drawings: {match.path}")
        used_traces.add(match.path)
        matches[drawing_id] = match, alternative

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory or reuse the existing dataset: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        audit = []
        images = {}
        output_files = set()
        for drawing_id, (match, alternative) in matches.items():
            row = roster[drawing_id]
            relative = Path("images") / row["cohort"] / Path(row["image_path"]).parent.parent.name / row["image_name"]
            target = staging / relative
            if relative in output_files:
                raise ValueError(f"Multiple drawings would overwrite {relative}")
            output_files.add(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            render_strokes(match.strokes).save(target)
            images[drawing_id] = relative.as_posix(), sha256_file(target)
            audit.append({
                "drawing_id": drawing_id,
                "source_png": row["image_path"],
                "trace_path": str(match.path.relative_to(root)) if match.path.is_relative_to(root) else str(match.path),
                "trace_sha256": sha256_file(match.path),
                "scatter_overlap": round(match.iou, 4),
                "point_coverage": round(match.point_coverage, 4),
                "next_trace_overlap": round(alternative, 4),
                "stroke_slices": json.dumps([[s.index, s.start, s.start + len(s.points)] for s in match.strokes]),
                "rendered_png": relative.as_posix(),
            })
        for row in development_rows:
            row["image_path"], row["image_sha256"] = images[row["drawing_id"]]
        new_manifest = staging / "fold_manifest.csv"
        write_csv(new_manifest, fields, development_rows)
        write_csv(staging / "trace_pairs.csv", list(audit[0]), audit)
        assignments = manifest.with_name("fold_assignments.csv")
        if assignments.is_file():
            shutil.copyfile(assignments, staging / assignments.name)
        report = {
            "source_manifest_sha256": sha256_file(manifest),
            "rendered_manifest_sha256": sha256_file(new_manifest),
            "development_drawings": len(images),
            "development_participants": len({r["participant_id"] for r in development_rows}),
            "manifest_rows": len(development_rows),
            "test_drawings_included": 0,
            "minimum_scatter_overlap": min(m.iou for m, _ in matches.values()),
            "minimum_point_coverage": min(m.point_coverage for m, _ in matches.values()),
            "minimum_match_margin": min(m.iou - alt for m, alt in matches.values()),
            "renderer": {"canvas": list(SIZE), "stroke_width": STROKE_WIDTH, "supersampling": 3,
                         "stroke": "connected black lines with round caps on white", "timestamps_used": False},
        }
        write_json(staging / "render_report.json", report)
        staging.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--trace-inventory", type=Path, default=DATA.annotations_dir / "trace_inventory.csv")
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "outputs" / "no_time_spirals" / "dataset")
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.trace_inventory, args.root, args.output), indent=2))


if __name__ == "__main__":
    main()
