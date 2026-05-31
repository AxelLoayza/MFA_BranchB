"""
Post-training cycle report generator for TASK2.

This script is intentionally separate from the runtime API flow.
It reads the latest training artifacts, compares them with the previous
cycle report if one exists, and writes a new README-style report plus a
set of lightweight SVG charts.

Inputs expected inside --training-dir:
    summary.json
    global_stats.json
    split_manifest.jsonl
    training_history.json (optional)

Outputs created inside --report-dir:
    latest/README.md
    latest/metrics.json
    latest/charts/*.svg
    cycles/cycle_<timestamp>/README.md
    cycles/cycle_<timestamp>/metrics.json
    cycles/cycle_<timestamp>/charts/*.svg
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CycleMetrics:
    samples: int
    genuine: int
    skilled_forgery: int
    train_samples: int
    val_samples: int
    test_samples: int
    tensor_shape: list[int]
    target_frequency: int
    target_length: int
    best_val_accuracy: float | None
    best_val_loss: float | None
    final_train_accuracy: float | None
    final_train_loss: float | None
    final_val_accuracy: float | None
    final_val_loss: float | None
    duration_min_ms: int | None
    duration_max_ms: int | None
    duration_mean_ms: float | None


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def last_metric(history: dict[str, list[Any]], key: str) -> float | None:
    values = history.get(key) or []
    if not values:
        return None
    return safe_float(values[-1])


def best_metric(history: dict[str, list[Any]], key: str, mode: str) -> float | None:
    values = [safe_float(v) for v in history.get(key, [])]
    values = [v for v in values if v is not None]
    if not values:
        return None
    return max(values) if mode == "max" else min(values)


def build_metrics(training_dir: Path) -> CycleMetrics:
    summary = read_json(training_dir / "summary.json") if (training_dir / "summary.json").exists() else {}
    history = read_json(training_dir / "training_history.json") if (training_dir / "training_history.json").exists() else {}

    return CycleMetrics(
        samples=int(summary.get("samples", 0)),
        genuine=int(summary.get("genuine", 0)),
        skilled_forgery=int(summary.get("skilled_forgery", 0)),
        train_samples=int(summary.get("train_samples", 0)),
        val_samples=int(summary.get("val_samples", 0)),
        test_samples=int(summary.get("test_samples", 0)),
        tensor_shape=[int(v) for v in summary.get("tensor_shape", [400, 8])],
        target_frequency=int(summary.get("target_frequency", 100)),
        target_length=int(summary.get("target_length", 400)),
        best_val_accuracy=best_metric(history, "val_accuracy", "max"),
        best_val_loss=best_metric(history, "val_loss", "min"),
        final_train_accuracy=last_metric(history, "accuracy"),
        final_train_loss=last_metric(history, "loss"),
        final_val_accuracy=last_metric(history, "val_accuracy"),
        final_val_loss=last_metric(history, "val_loss"),
        duration_min_ms=safe_float(summary.get("duration_min_ms")) and int(summary.get("duration_min_ms")),
        duration_max_ms=safe_float(summary.get("duration_max_ms")) and int(summary.get("duration_max_ms")),
        duration_mean_ms=safe_float(summary.get("duration_mean_ms")),
    )


def metrics_to_dict(metrics: CycleMetrics) -> dict[str, Any]:
    return {
        "samples": metrics.samples,
        "genuine": metrics.genuine,
        "skilled_forgery": metrics.skilled_forgery,
        "train_samples": metrics.train_samples,
        "val_samples": metrics.val_samples,
        "test_samples": metrics.test_samples,
        "tensor_shape": metrics.tensor_shape,
        "target_frequency": metrics.target_frequency,
        "target_length": metrics.target_length,
        "best_val_accuracy": metrics.best_val_accuracy,
        "best_val_loss": metrics.best_val_loss,
        "final_train_accuracy": metrics.final_train_accuracy,
        "final_train_loss": metrics.final_train_loss,
        "final_val_accuracy": metrics.final_val_accuracy,
        "final_val_loss": metrics.final_val_loss,
        "duration_min_ms": metrics.duration_min_ms,
        "duration_max_ms": metrics.duration_max_ms,
        "duration_mean_ms": metrics.duration_mean_ms,
    }


def make_cycle_dir(report_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cycle_dir = report_dir / "cycles" / f"cycle_{timestamp}"
    cycle_dir.mkdir(parents=True, exist_ok=True)
    return cycle_dir


def latest_report(report_dir: Path) -> Path | None:
    latest_dir = report_dir / "latest"
    readme_path = latest_dir / "README.md"
    return readme_path if readme_path.exists() else None


def read_previous_metrics(report_dir: Path) -> dict[str, Any] | None:
    latest_metrics = report_dir / "latest" / "metrics.json"
    if latest_metrics.exists():
        return read_json(latest_metrics)

    cycles_dir = report_dir / "cycles"
    if not cycles_dir.exists():
        return None

    cycle_dirs = sorted([path for path in cycles_dir.iterdir() if path.is_dir() and path.name.startswith("cycle_")])
    if len(cycle_dirs) < 2:
        return None

    previous_metrics = cycle_dirs[-2] / "metrics.json"
    if previous_metrics.exists():
        return read_json(previous_metrics)
    return None


def svg_bar_chart(title: str, labels: list[str], values: list[float], output_path: Path, width: int = 900, height: int = 480) -> None:
    margin_left = 80
    margin_right = 30
    margin_top = 60
    margin_bottom = 90
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    max_value = max(values) if values else 1.0
    max_value = max(max_value, 1.0)
    bar_count = max(len(values), 1)
    bar_gap = 12
    bar_width = max(20, (plot_width - (bar_gap * (bar_count - 1))) / bar_count)

    def x_for(index: int) -> float:
        return margin_left + index * (bar_width + bar_gap)

    def y_for(value: float) -> float:
        scaled = value / max_value if max_value else 0.0
        return margin_top + plot_height - scaled * plot_height

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin_left}" y="32" font-size="22" font-family="Arial" fill="#111">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#333" stroke-width="1"/>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" stroke="#333" stroke-width="1"/>',
    ]

    for index, (label, value) in enumerate(zip(labels, values)):
        x = x_for(index)
        y = y_for(value)
        bar_height = (margin_top + plot_height) - y
        svg_parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="#4c78a8" rx="4" ry="4"/>')
        svg_parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{margin_top + plot_height + 22}" text-anchor="middle" font-size="12" font-family="Arial" fill="#333">{label}</text>')
        svg_parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="12" font-family="Arial" fill="#333">{value:.3f}</text>')

    svg_parts.append('</svg>')
    output_path.write_text("\n".join(svg_parts), encoding="utf-8")


def svg_line_chart(title: str, labels: list[str], values: list[float], output_path: Path, width: int = 900, height: int = 480) -> None:
    margin_left = 80
    margin_right = 30
    margin_top = 60
    margin_bottom = 90
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    min_value = min(values) if values else 0.0
    max_value = max(values) if values else 1.0
    if math.isclose(min_value, max_value):
        max_value = min_value + 1.0

    def x_for(index: int) -> float:
        if len(values) == 1:
            return margin_left + plot_width / 2
        return margin_left + index * (plot_width / (len(values) - 1))

    def y_for(value: float) -> float:
        scaled = (value - min_value) / (max_value - min_value)
        return margin_top + plot_height - scaled * plot_height

    points = [(x_for(i), y_for(value)) for i, value in enumerate(values)]
    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin_left}" y="32" font-size="22" font-family="Arial" fill="#111">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#333" stroke-width="1"/>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" stroke="#333" stroke-width="1"/>',
        f'<polyline points="{polyline}" fill="none" stroke="#e45756" stroke-width="3"/>',
    ]

    for index, (label, value) in enumerate(zip(labels, values)):
        x, y = points[index]
        svg_parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#e45756"/>')
        svg_parts.append(f'<text x="{x:.1f}" y="{margin_top + plot_height + 22}" text-anchor="middle" font-size="12" font-family="Arial" fill="#333">{label}</text>')
        svg_parts.append(f'<text x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle" font-size="12" font-family="Arial" fill="#333">{value:.3f}</text>')

    svg_parts.append('</svg>')
    output_path.write_text("\n".join(svg_parts), encoding="utf-8")


def write_report(markdown_path: Path, metrics: dict[str, Any], previous: dict[str, Any] | None, chart_names: list[str]) -> None:
    lines: list[str] = []
    lines.append("# TASK2 Cycle Report")
    lines.append("")
    lines.append(f"Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("## Current cycle")
    lines.append("")
    lines.append(f"- Samples: {metrics['samples']}")
    lines.append(f"- Genuine: {metrics['genuine']}")
    lines.append(f"- Skilled forgeries: {metrics['skilled_forgery']}")
    lines.append(f"- Split: train={metrics['train_samples']}, val={metrics['val_samples']}, test={metrics['test_samples']}")
    lines.append(f"- Tensor shape: {tuple(metrics['tensor_shape'])}")
    lines.append(f"- Target frequency: {metrics['target_frequency']} Hz")
    lines.append(f"- Target length: {metrics['target_length']}")
    if metrics.get("duration_mean_ms") is not None:
        lines.append(f"- Duration mean: {metrics['duration_mean_ms']:.2f} ms")
    if metrics.get("best_val_accuracy") is not None:
        lines.append(f"- Best val accuracy: {metrics['best_val_accuracy']:.4f}")
    if metrics.get("best_val_loss") is not None:
        lines.append(f"- Best val loss: {metrics['best_val_loss']:.4f}")
    if metrics.get("final_train_accuracy") is not None:
        lines.append(f"- Final train accuracy: {metrics['final_train_accuracy']:.4f}")
    if metrics.get("final_val_accuracy") is not None:
        lines.append(f"- Final val accuracy: {metrics['final_val_accuracy']:.4f}")

    lines.append("")
    lines.append("## Delta vs previous cycle")
    lines.append("")
    if previous:
        for key in ["samples", "genuine", "skilled_forgery", "train_samples", "val_samples", "test_samples", "best_val_accuracy", "best_val_loss", "final_val_accuracy", "final_val_loss"]:
            if key in metrics and key in previous:
                current_value = metrics.get(key)
                previous_value = previous.get(key)
                if isinstance(current_value, (int, float)) and isinstance(previous_value, (int, float)):
                    diff = current_value - previous_value
                    lines.append(f"- {key}: {previous_value} -> {current_value} ({diff:+.4f})")
    else:
        lines.append("- No previous cycle report found.")

    lines.append("")
    lines.append("## Useful artifacts")
    lines.append("")
    for chart_name in chart_names:
        lines.append(f"- charts/{chart_name}")

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- This report is generated after each training cycle.")
    lines.append("- Keep the latest report as the baseline for the next cycle.")

    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a Markdown cycle report and SVG charts for TASK2 training runs.")
    parser.add_argument("--training-dir", required=True, help="Directory with summary.json, split_manifest.jsonl and optional training_history.json")
    parser.add_argument("--report-dir", required=True, help="Directory where cycle reports will be written")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO), format="%(asctime)s - %(levelname)s - %(message)s")

    training_dir = Path(args.training_dir).expanduser().resolve()
    report_dir = Path(args.report_dir).expanduser().resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    metrics = build_metrics(training_dir)
    metrics_dict = metrics_to_dict(metrics)
    previous = read_previous_metrics(report_dir)

    cycle_dir = make_cycle_dir(report_dir)
    charts_dir = cycle_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # Core charts useful for each cycle.
    chart_names: list[str] = []

    split_labels = ["train", "val", "test"]
    split_values = [metrics.train_samples, metrics.val_samples, metrics.test_samples]
    split_chart = "split_distribution.svg"
    svg_bar_chart("Split distribution", split_labels, [float(value) for value in split_values], charts_dir / split_chart)
    chart_names.append(split_chart)

    label_chart = "class_balance.svg"
    svg_bar_chart("Class balance", ["genuine", "forgery"], [float(metrics.genuine), float(metrics.skilled_forgery)], charts_dir / label_chart)
    chart_names.append(label_chart)

    if metrics.best_val_accuracy is not None or metrics.final_val_accuracy is not None:
        accuracy_values = [
            float(metrics.best_val_accuracy if metrics.best_val_accuracy is not None else 0.0),
            float(metrics.final_val_accuracy if metrics.final_val_accuracy is not None else 0.0),
            float(metrics.final_train_accuracy if metrics.final_train_accuracy is not None else 0.0),
        ]
        accuracy_chart = "accuracy_snapshot.svg"
        svg_line_chart("Accuracy snapshot", ["best val", "final val", "final train"], accuracy_values, charts_dir / accuracy_chart)
        chart_names.append(accuracy_chart)

    if metrics.best_val_loss is not None or metrics.final_val_loss is not None:
        loss_values = [
            float(metrics.best_val_loss if metrics.best_val_loss is not None else 0.0),
            float(metrics.final_val_loss if metrics.final_val_loss is not None else 0.0),
            float(metrics.final_train_loss if metrics.final_train_loss is not None else 0.0),
        ]
        loss_chart = "loss_snapshot.svg"
        svg_line_chart("Loss snapshot", ["best val", "final val", "final train"], loss_values, charts_dir / loss_chart)
        chart_names.append(loss_chart)

    if metrics.duration_mean_ms is not None:
        duration_chart = "duration_snapshot.svg"
        svg_bar_chart(
            "Duration summary",
            ["min", "mean", "max"],
            [
                float(metrics.duration_min_ms or 0),
                float(metrics.duration_mean_ms),
                float(metrics.duration_max_ms or 0),
            ],
            charts_dir / duration_chart,
        )
        chart_names.append(duration_chart)

    # Write the per-cycle artifacts.
    report_metrics_path = cycle_dir / "metrics.json"
    with report_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics_dict, handle, ensure_ascii=False, indent=2)

    write_report(cycle_dir / "README.md", metrics_dict, previous, chart_names)

    # Refresh latest pointer.
    latest_dir = report_dir / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    (latest_dir / "charts").mkdir(parents=True, exist_ok=True)
    (latest_dir / "README.md").write_text((cycle_dir / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
    (latest_dir / "metrics.json").write_text((cycle_dir / "metrics.json").read_text(encoding="utf-8"), encoding="utf-8")
    for chart_name in chart_names:
        source_chart = charts_dir / chart_name
        target_chart = latest_dir / "charts" / chart_name
        target_chart.write_text(source_chart.read_text(encoding="utf-8"), encoding="utf-8")

    logger.info("TASK2 cycle report generated")
    logger.info("  training: %s", training_dir)
    logger.info("  report:   %s", report_dir)
    logger.info("  cycle:    %s", cycle_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())