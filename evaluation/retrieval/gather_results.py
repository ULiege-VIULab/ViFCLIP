#!/usr/bin/env python3
"""Summarize UVRB retrieval results for the release models."""

import argparse
from datetime import datetime, timezone
from html import escape
import importlib
import json
import math
from pathlib import Path
import sys

if __package__:
    _PACKAGE_ROOT = __package__.rsplit(".retrieval", 1)[0]
else:
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_REPO_ROOT))
    _PACKAGE_ROOT = Path(__file__).resolve().parents[1].name

_runner = importlib.import_module(f"{_PACKAGE_ROOT}.retrieval.evaluate_mteb_task")
RESULT_ROOT = _runner.RESULT_ROOT
MODEL_NAMES = {
    "OpenGVLab/ViCLIP-L-14-hf": "ViCLIP-L",
    "alibaba-pai/VideoCLIP-XL": "VideoCLIP-XL",
    "LongViCLIP": "LongViCLIP",
    "ViFCLIP": "ViFCLIP",
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct": "GME",
    "Alibaba-NLP/GVE-3B": "GVE",
    "local/umt-l-17m": "UMT-L/16",
    "OpenGVLab/InternVideo2-Stage2_1B-224p-f4": "InternVideo2",
    "Searchium-ai/clip4clip-webvid150k": "CLIP4Clip",
    "LanguageBind/LanguageBind_Video_Huge_V1.5_FT": "LanguageBind",
    "VLM2Vec/VLM2Vec-V2.0": "VLM2Vec-V2",
    "friedrichor/Unite-Base-Qwen2-VL-2B": "UNITE",
    "BAAI/BGE-VL-v1.5-mmeb": "BGE-VL",
}
MODEL_RESULT_FILENAMES = {name: name.replace("/", "_") + ".json" for name in MODEL_NAMES}


T2V_METRICS = importlib.import_module(f"{_PACKAGE_ROOT}.retrieval.data").UVRB_TASKS
METRIC_NAMES = {"recall_at_1": "R@1", "recall_at_10": "R@10"}


def gather_results(results_dir, selected_tasks=None):
    scores = {model: {} for model in MODEL_NAMES}
    for task in selected_tasks or T2V_METRICS:
        task_folder = Path(results_dir) / f"UVRB{task.replace('-', '')}T2V"
        if not task_folder.is_dir():
            continue
        for model, filename in MODEL_RESULT_FILENAMES.items():
            path = task_folder / filename
            if not path.is_file():
                continue
            try:
                result = json.loads(path.read_text())
                data = result["uvrb_data"]
                if result.get("exceptions") or data.get("candidate_mode", "all") != "all":
                    continue
                task_result = next(
                    row for row in result["task_results"]
                    if row["task_name"] == task_folder.name
                )
                metrics = next(
                    row for row in task_result["scores"]["test"]
                    if row["hf_subset"] == "default"
                )
                value = float(metrics[T2V_METRICS[task]])
                if math.isfinite(value):
                    scores[model][task] = value
            except (json.JSONDecodeError, KeyError, StopIteration, TypeError, ValueError) as error:
                print(f"Skipping {path.name}: {error}", file=sys.stderr)
    return scores


def render_table(scores, *, html=False, selected_tasks=None):
    tasks = selected_tasks or T2V_METRICS
    title = "UVRB text-to-video retrieval results"
    headers = ["Benchmark", "Metric", *[MODEL_NAMES.get(model, model) for model in scores]]
    rows = []
    for task in tasks:
        metric = T2V_METRICS[task]
        ranking = sorted({values[task] for values in scores.values() if task in values}, reverse=True)
        cells = []
        for values in scores.values():
            value = values.get(task)
            cell = "---" if value is None else f"{100 * value:.1f}"
            if value is not None and value == ranking[0]:
                cell = f"<strong>{cell}</strong>" if html else f"**{cell}**"
            elif value is not None and len(ranking) > 1 and value == ranking[1]:
                cell = f"<u>{cell}</u>"
            cells.append(cell)
        rows.append([task, METRIC_NAMES[metric], *cells])
    count = sum(task in values for values in scores.values() for task in tasks)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M %Z")
    note = (f"{stamp}. {count}/{len(scores) * len(tasks)} available cells. Scores are percentages. "
            "Best in bold; second distinct score underlined; ties share highlighting. "
            "--- means unavailable or unsupported. Failed runs are excluded. "
            "Ranking uses stored scores before rounding.")
    if html:
        header = "<tr>" + "".join(f"<th>{escape(cell)}</th>" for cell in headers) + "</tr>"
        body = "\n".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
        return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
                "<style>body{font:14px system-ui;margin:2rem}table{border-collapse:collapse}"
                "th,td{padding:.5rem .8rem;border:1px solid #ccc;text-align:right}"
                "th:first-child,td:first-child{text-align:left}</style></head><body>"
                f"<h1>{title}</h1><p>{escape(note)}</p>"
                f"<table>{header}{body}</table></body></html>\n")
    lines = [f"# {title}", "", note, "",
             "| " + " | ".join(headers) + " |", "| --- | --- | " + " | ".join("---:" for _ in scores) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(RESULT_ROOT))
    parser.add_argument("--tasks", nargs="+", choices=tuple(T2V_METRICS),
                        help="Select benchmarks (default: all release T2V benchmarks)")
    parser.add_argument("--format", choices=("markdown", "html"),
                        help="Output format (inferred from --output, otherwise Markdown)")
    parser.add_argument("--output", type=Path, help="Save Markdown (.md) or HTML (.html)")
    args = parser.parse_args()
    if args.output and args.output.suffix.lower() == ".tex":
        parser.error("LaTeX output has been removed; use a .md or .html output path")
    scores = gather_results(args.results_dir, args.tasks)
    output_format = args.format or ({".html": "html"}.get(args.output.suffix, "markdown")
                                    if args.output else "markdown")
    table = render_table(scores, html=output_format == "html", selected_tasks=args.tasks)
    print(table, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table)

if __name__ == "__main__":
    main()
