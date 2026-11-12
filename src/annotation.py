"""The annotation pipeline: a confirmed plan in, annotated files and a report out."""

import asyncio
from pathlib import Path

from query_context_types import Query
from reference_based import DatasetResult, Selection, annotate_dataset
from report import render_report, write_reports
from utils import log


async def annotate(query: Query, plan: list[list[Selection]]) -> tuple[list[DatasetResult], str, list[Path]]:
    """Run the plan for every dataset. Returns results, report text, report files."""
    for dataset in query.datasets:
        Path(dataset.output_dir).mkdir(parents=True, exist_ok=True)
    log(f"\nAnnotating {len(query.datasets)} dataset(s)...")
    results = list(await asyncio.gather(
        *(annotate_dataset(dataset, selections) for dataset, selections in zip(query.datasets, plan))
    ))
    return results, render_report(results), write_reports(results)
