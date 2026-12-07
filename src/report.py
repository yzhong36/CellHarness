"""Render annotation results as a report: what ran, why, the caveats, and the outputs."""

import time
from pathlib import Path

from .reference_based import DatasetResult, ToolRun

NOTE = (
    "Reference-based tools give every cell the closest label in their reference, so cell types that a "
    "reference lacks are not flagged. Confidence values are reported as each tool produced them."
)


def _result_lines(run: ToolRun) -> list[str]:
    summary = run.summary
    if not summary:
        return []
    if "lines" in summary:  # the tool wrote its own result lines
        return summary["lines"]
    low, median, high = summary["confidence_quartiles"]
    line = (f"- Result: {summary['cells']:,} cells, {summary['labels']} labels in `{summary['label_column']}`; "
            f"`{summary['confidence_column']}` quartiles {low} / {median} / {high}")
    if "model_genes" in summary:
        line += f"; {summary['model_genes_found']:,} of {summary['model_genes']:,} model genes found in the data"
    if summary.get("normalized_from_counts"):
        line += "; input was raw counts and was log-normalized before annotation"
    top = ", ".join(f"{name} ({count:,})" for name, count in summary["top_labels"].items())
    return [line, f"- Most common labels: {top}"]


def _run_lines(run: ToolRun) -> list[str]:
    selection = run.selection
    model = f" with `{selection.model}`" if selection.model else ""
    verdict = f", {selection.verdict.replace('_', ' ')}" if run.status != "skipped" else ""
    lines = [f"### {run.reference}{model}: {run.status}{verdict}", ""]
    if run.status == "skipped":
        lines.append(f"- Reason: {'; '.join(selection.reasons)}")
    else:
        if run.rationale:
            lines.append(f"- Why: {run.rationale}")
        lines.append(f"- Selection: {'; '.join(selection.reasons)}")
        lines.extend(f"- Caveat: {caveat}" for caveat in run.caveats)
        lines.extend(_result_lines(run))
        lines.extend(f"- Output: {output}" for output in run.outputs)
        if run.error:
            lines += ["- Error (end of the log):", "", "```", run.error.strip()[-1500:], "```"]
    if selection.alternatives:
        lines.append(f"- Also considered: {', '.join(selection.alternatives)}")
    return lines + [""]


def render_report(results: list[DatasetResult]) -> str:
    lines = ["# CellHarness annotation report", "", time.strftime("Generated %Y-%m-%d %H:%M"), ""]
    for result in results:
        dataset = result.dataset
        lines += [f"## {dataset.name}", "", f"- Input: {dataset.input_path}", f"- Context: {dataset.context()}", ""]
        for run in result.runs:
            lines += _run_lines(run)
    return "\n".join(lines + [f"Note: {NOTE}", ""])


def write_reports(results: list[DatasetResult]) -> list[Path]:
    """Write one report into each output directory."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    written = []
    for folder in sorted({result.dataset.output_dir for result in results}):
        group = [result for result in results if result.dataset.output_dir == folder]
        path = Path(folder) / f"cellharness_report_{stamp}.md"
        path.write_text(render_report(group))
        written.append(path)
    return written
