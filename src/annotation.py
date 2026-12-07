"""The annotation pipeline: plan which tools run for each dataset, run a confirmed plan, write the report."""

import asyncio
from pathlib import Path

from .clustering_based import CLUSTERING_TOOL
from .query_context_types import Dataset, Query
from .reference_based import REFERENCE_TOOLS, DatasetResult, Selection, Tool, ToolRun, explain, select
from .report import render_report, write_reports
from .utils import log

# Every annotation method, in the order it appears in plans and reports.
TOOLS = REFERENCE_TOOLS + [CLUSTERING_TOOL]


def expected_outputs(dataset: Dataset) -> list[Path]:
    """Annotated files and plots the tools may write for a dataset; intake checks none exist yet."""
    folder = Path(dataset.output_dir)
    return [folder / name for tool in TOOLS
            for name in (f"{dataset.stem}_{tool.slug}.h5ad", f"umap_{dataset.stem}_{tool.slug}.png")]


async def plan_dataset(dataset: Dataset) -> list[Selection]:
    """One selection per tool. Fast: only the decision model is called."""
    return list(await asyncio.gather(*(select(tool, dataset) for tool in TOOLS)))


async def _run(dataset: Dataset, tool: Tool, selection: Selection) -> ToolRun:
    """Carry out one selection. Failures are reported, not raised."""
    chosen = f" with {selection.model}" if selection.model else ""
    if selection.verdict == "not_suitable":
        log(f"[{dataset.name}] {tool.name}: skipped. {selection.reasons[0]}")
        return ToolRun(reference=tool.name, status="skipped", selection=selection)

    log(f"[{dataset.name}] {tool.name}{chosen}: queued to run")
    # A reference tool gets a written rationale for the reference chosen; a tool without
    # references explains itself through its description and the caveats it returns.
    explanation = asyncio.create_task(explain(dataset, selection)) if tool.candidates else None
    try:
        outputs, summary, seconds = await tool.run(dataset, selection)
        status, error = "ran", None
        log(f"[{dataset.name}] {tool.name}{chosen}: done, {seconds:.0f}s in containers")
    except Exception as exc:  # whatever went wrong in one tool, the other tools and datasets carry on
        outputs, summary, seconds, status, error = [], {}, None, "failed", f"{type(exc).__name__}: {exc}"
        log(f"[{dataset.name}] {tool.name}{chosen}: FAILED. {error.strip()[-300:]}")
    if explanation:
        text = await explanation
        rationale, caveats = text.rationale, text.caveats
    else:
        rationale, caveats = tool.description, summary.pop("caveats", [])
    return ToolRun(
        reference=tool.name, status=status, selection=selection, rationale=rationale,
        caveats=caveats, outputs=outputs, summary=summary, error=error, seconds=seconds,
    )


async def annotate_dataset(dataset: Dataset, plan: list[Selection]) -> DatasetResult:
    """Run a confirmed plan (one selection per tool, in TOOLS order) for one dataset."""
    runs = await asyncio.gather(*(_run(dataset, tool, selection) for tool, selection in zip(TOOLS, plan)))
    return DatasetResult(dataset=dataset, runs=list(runs))


async def annotate(query: Query, plan: list[list[Selection]]) -> tuple[list[DatasetResult], str, list[Path]]:
    """Run the plan for every dataset. Returns results, report text, report files."""
    for dataset in query.datasets:
        Path(dataset.output_dir).mkdir(parents=True, exist_ok=True)
    log(f"\nAnnotating {len(query.datasets)} dataset(s)...")
    results = list(await asyncio.gather(
        *(annotate_dataset(dataset, selections) for dataset, selections in zip(query.datasets, plan))
    ))
    return results, render_report(results), write_reports(results)
