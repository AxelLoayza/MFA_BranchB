"""
Standalone preprocessing pipeline for TASK2 raw signature data.

This script is intentionally separate from the runtime cloud flow.
Its job is to take a raw dataset that may contain more than the four
canonical capture fields and export only the core representation:

    [x, y, t, p]

That keeps the training/evaluation pipeline uniform without mixing the
dataset conversion logic into the API service.

Expected output layout:

    output_dir/
        manifest.jsonl
        summary.json
        <user_id>/
            <sample_id>.npy

Each .npy file stores a variable-length float32 array with shape (n, 4).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


logger = logging.getLogger(__name__)


RAW_EXTENSIONS = {".csv", ".json", ".npy", ".npz", ".txt"}
TASK2_SAMPLE_PATTERN = re.compile(r"^(?P<user>U\d+)S(?P<sample>\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class SampleSpec:
    source_path: Path
    user_id: str
    sample_id: str
    sample_index: int | None = None
    sample_label: str | None = None


def sanitize_identifier(value: str, fallback: str = "sample") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or fallback


def infer_task2_sample_metadata(path: Path) -> tuple[str | None, int | None, str | None]:
    """Infer TASK2 metadata from a file stem like U1S1 .. U1S40."""
    match = TASK2_SAMPLE_PATTERN.match(path.stem)
    if not match:
        return None, None, None

    user_id = match.group("user").upper()
    sample_index = int(match.group("sample"))
    if 1 <= sample_index <= 20:
        sample_label = "genuine"
    elif 21 <= sample_index <= 40:
        sample_label = "skilled_forgery"
    else:
        sample_label = "unknown"

    return user_id, sample_index, sample_label


def coerce_index_or_name(value: str) -> str | int:
    value = value.strip()
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    return value


def iter_raw_samples(input_dir: Path) -> list[SampleSpec]:
    samples: list[SampleSpec] = []

    for root, _, files in os.walk(input_dir):
        root_path = Path(root)
        for file_name in sorted(files):
            source_path = root_path / file_name
            if source_path.suffix.lower() not in RAW_EXTENSIONS:
                continue

            inferred_user, inferred_sample_index, inferred_label = infer_task2_sample_metadata(source_path)
            relative_parent = source_path.parent.relative_to(input_dir)
            if inferred_user:
                user_id = sanitize_identifier(inferred_user, fallback="unlabeled")
            elif str(relative_parent) == ".":
                user_id = sanitize_identifier(source_path.stem.split("_")[0], fallback="unlabeled")
            else:
                user_id = sanitize_identifier(relative_parent.parts[0], fallback="unlabeled")

            sample_id = sanitize_identifier(source_path.stem)
            samples.append(
                SampleSpec(
                    source_path=source_path,
                    user_id=user_id,
                    sample_id=sample_id,
                    sample_index=inferred_sample_index,
                    sample_label=inferred_label,
                )
            )

    return samples


def load_json_payload(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_csv_payload(path: Path) -> Any:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)

    if not rows:
        raise ValueError(f"CSV file is empty: {path}")

    header = rows[0]
    has_header = any(re.search(r"[A-Za-z]", cell or "") for cell in header)

    if has_header:
        with path.open("r", encoding="utf-8", newline="") as handle:
            dict_reader = csv.DictReader(handle)
            records = list(dict_reader)

        if not records:
            raise ValueError(f"CSV file contains a header but no rows: {path}")

        return records

    numeric_rows = [[float(cell) for cell in row if cell != ""] for row in rows if row]
    return np.asarray(numeric_rows, dtype=float)


def load_txt_payload(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        raw_lines = [line.strip() for line in handle if line.strip()]

    if not raw_lines:
        raise ValueError(f"TXT file is empty: {path}")

    first_tokens = raw_lines[0].split()
    data_lines = raw_lines[1:] if len(first_tokens) == 1 and re.fullmatch(r"-?\d+", first_tokens[0]) else raw_lines

    rows: list[list[float]] = []
    for line in data_lines:
        tokens = [token for token in re.split(r"[\s,;]+", line) if token]
        if not tokens:
            continue
        rows.append([float(token) for token in tokens])

    if not rows:
        raise ValueError(f"TXT file does not contain numeric rows: {path}")

    return np.asarray(rows, dtype=float)


def load_numpy_payload(path: Path) -> Any:
    data = np.load(path, allow_pickle=True)
    if isinstance(data, np.lib.npyio.NpzFile):
        return {key: data[key] for key in data.files}
    return data


def load_raw_sample(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_json_payload(path)
    if suffix == ".csv":
        return load_csv_payload(path)
    if suffix == ".txt":
        return load_txt_payload(path)
    if suffix in {".npy", ".npz"}:
        return load_numpy_payload(path)
    raise ValueError(f"Unsupported raw file type: {path.suffix}")


def resolve_field(source: Any, field: str | int) -> Any:
    if isinstance(source, np.ndarray):
        if source.dtype.names:
            if isinstance(field, int):
                names = list(source.dtype.names)
                if field < 0 or field >= len(names):
                    raise IndexError(f"Field index out of range: {field}")
                return source[names[field]]
            return source[field]

        if not isinstance(field, int):
            raise TypeError("Plain numpy arrays only support integer column indices")
        return source[:, field]

    if isinstance(source, Mapping):
        if isinstance(field, int):
            keys = list(source.keys())
            if field < 0 or field >= len(keys):
                raise IndexError(f"Field index out of range: {field}")
            return source[keys[field]]
        return source[field]

    if isinstance(source, list):
        if not source:
            raise ValueError("Empty list payload")
        first = source[0]
        if isinstance(first, Mapping):
            if isinstance(field, int):
                keys = list(first.keys())
                if field < 0 or field >= len(keys):
                    raise IndexError(f"Field index out of range: {field}")
                return [row[keys[field]] for row in source]
            return [row[field] for row in source]
        return np.asarray(source, dtype=float)[:, field]  # type: ignore[index]

    raise TypeError(f"Unsupported payload type: {type(source)!r}")


def to_core_matrix(source: Any, x_col: str | int, y_col: str | int, t_col: str | int, p_col: str | int) -> np.ndarray:
    if isinstance(source, np.ndarray) and source.ndim == 2 and source.shape[1] >= 4 and all(isinstance(col, int) for col in (x_col, y_col, t_col, p_col)):
        core = source[:, [int(x_col), int(y_col), int(t_col), int(p_col)]]
        return np.asarray(core, dtype=np.float32)

    x_values = np.asarray(resolve_field(source, x_col), dtype=float)
    y_values = np.asarray(resolve_field(source, y_col), dtype=float)
    t_values = np.asarray(resolve_field(source, t_col), dtype=float)
    p_values = np.asarray(resolve_field(source, p_col), dtype=float)

    lengths = {len(x_values), len(y_values), len(t_values), len(p_values)}
    if len(lengths) != 1:
        raise ValueError(f"Field lengths do not match: {[len(x_values), len(y_values), len(t_values), len(p_values)]}")

    core = np.column_stack([x_values, y_values, t_values, p_values]).astype(np.float32, copy=False)
    return core


def sort_by_timestamp(core: np.ndarray) -> np.ndarray:
    if len(core) < 2:
        return core
    order = np.argsort(core[:, 2], kind="mergesort")
    return core[order]


def clean_core_matrix(core: np.ndarray, sort_points: bool = True) -> np.ndarray:
    if core.ndim != 2 or core.shape[1] < 4:
        raise ValueError(f"Expected a 2D matrix with at least 4 columns, got {core.shape}")

    cleaned = np.asarray(core[:, :4], dtype=np.float32)

    if np.isnan(cleaned).any() or np.isinf(cleaned).any():
        raise ValueError("Core matrix contains NaN or Inf")

    if sort_points:
        cleaned = sort_by_timestamp(cleaned)

    return cleaned


def export_sample(output_root: Path, sample: SampleSpec, core_matrix: np.ndarray) -> Path:
    user_dir = output_root / sample.user_id
    user_dir.mkdir(parents=True, exist_ok=True)

    output_path = user_dir / f"{sample.sample_id}.npy"
    np.save(output_path, core_matrix.astype(np.float32, copy=False))
    return output_path


def build_manifest_entry(sample: SampleSpec, output_path: Path, core_matrix: np.ndarray, source_columns: Sequence[str | int]) -> dict[str, Any]:
    duration_ms = int(core_matrix[-1, 2] - core_matrix[0, 2]) if len(core_matrix) >= 2 else 0
    return {
        "user_id": sample.user_id,
        "sample_id": sample.sample_id,
        "sample_index": sample.sample_index,
        "sample_label": sample.sample_label,
        "source_path": str(sample.source_path),
        "output_path": str(output_path),
        "num_points": int(len(core_matrix)),
        "duration_ms": duration_ms,
        "columns": [str(column) for column in source_columns],
    }


def parse_column_args(args: argparse.Namespace) -> tuple[str | int, str | int, str | int, str | int]:
    return (
        coerce_index_or_name(args.x_col),
        coerce_index_or_name(args.y_col),
        coerce_index_or_name(args.t_col),
        coerce_index_or_name(args.p_col),
    )


def process_dataset(input_dir: Path, output_dir: Path, column_map: tuple[str | int, str | int, str | int, str | int], sort_points: bool = True) -> list[dict[str, Any]]:
    samples = iter_raw_samples(input_dir)
    if not samples:
        raise FileNotFoundError(f"No raw dataset files found under {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    for sample in samples:
        raw_payload = load_raw_sample(sample.source_path)
        core_matrix = to_core_matrix(raw_payload, *column_map)
        core_matrix = clean_core_matrix(core_matrix, sort_points=sort_points)

        output_path = export_sample(output_dir, sample, core_matrix)
        manifest.append(build_manifest_entry(sample, output_path, core_matrix, column_map))

    return manifest


def write_manifest(output_dir: Path, manifest: list[dict[str, Any]]) -> None:
    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in manifest:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_summary(output_dir: Path, manifest: list[dict[str, Any]]) -> None:
    durations = [entry["duration_ms"] for entry in manifest]
    lengths = [entry["num_points"] for entry in manifest]
    label_counts: dict[str, int] = {}
    for entry in manifest:
        label = entry.get("sample_label") or "unlabeled"
        label_counts[label] = label_counts.get(label, 0) + 1

    summary = {
        "samples": len(manifest),
        "users": len({entry["user_id"] for entry in manifest}),
        "label_counts": label_counts,
        "points_min": int(min(lengths)) if lengths else 0,
        "points_max": int(max(lengths)) if lengths else 0,
        "points_mean": float(np.mean(lengths)) if lengths else 0.0,
        "duration_min_ms": int(min(durations)) if durations else 0,
        "duration_max_ms": int(max(durations)) if durations else 0,
        "duration_mean_ms": float(np.mean(durations)) if durations else 0.0,
    }

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract TASK2 core fields [x, y, t, p] from raw dataset files.")
    parser.add_argument("--input-dir", required=True, help="Root folder with raw TASK2 files")
    parser.add_argument("--output-dir", required=True, help="Destination folder for the core-fields dataset")
    parser.add_argument("--x-col", default="0", help="Column/index for x")
    parser.add_argument("--y-col", default="1", help="Column/index for y")
    parser.add_argument("--t-col", default="2", help="Column/index for timestamp")
    parser.add_argument("--p-col", default="6", help="Column/index for pressure")
    parser.add_argument("--no-sort", action="store_true", help="Keep points in source order instead of sorting by timestamp")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO), format="%(asctime)s - %(levelname)s - %(message)s")

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    column_map = parse_column_args(args)
    manifest = process_dataset(input_dir, output_dir, column_map, sort_points=not args.no_sort)
    write_manifest(output_dir, manifest)
    write_summary(output_dir, manifest)

    logger.info("TASK2 core-fields export complete")
    logger.info("  input:  %s", input_dir)
    logger.info("  output: %s", output_dir)
    logger.info("  samples: %s", len(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())