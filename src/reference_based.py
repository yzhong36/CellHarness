"""Reference-based annotation.

Every reference tool is described in words. For each dataset the decision
model judges, from that description alone, how suitable each candidate
reference is; the best one per tool is selected. The selections form a plan
that the user confirms before anything runs. Nothing here inspects the
annotation results: each run is reported with the reason it was chosen and
its caveats.

To add a tool: write its description, a function that proposes candidates,
and a function that runs it, then add it to TOOLS.
"""

import asyncio
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Literal

from agents import Agent, ModelSettings, Runner, custom_span
from agents.exceptions import AgentsException
from openai import APIError
from openai.types.shared import Reasoning
from pydantic import BaseModel

from configs import (
    BASE_MODEL_NAME,
    BASE_MODEL_REASONING_LEVEL,
    CELLTYPIST_CATALOG_URL,
    CELLTYPIST_IMAGE_NAME,
    CELLTYPIST_SHORTLIST_SIZE,
    CONTAINER_RUNTIME,
    CONTAINER_TIMEOUT_SECONDS,
    MAX_CONCURRENT_CONTAINERS,
    PANHUMANPY_IMAGE_NAME,
)
from container import run_container
from decision import api_slots, choice, decide, score, top_level
from query_context_types import Dataset
from utils import log

Verdict = Literal["not_suitable", "suitable_with_caveats", "suitable"]

# The decision model picks one of these levels for a candidate reference. Order matters: worst first.
SUITABILITY: dict[Verdict, str] = {
    "not_suitable": "Not suitable: the reference is from a different species or does not cover this "
                    "tissue, so its labels would be misleading",
    "suitable_with_caveats": "Usable with caveats: the reference covers this kind of sample, but differs in "
                             "tissue coverage, health or disease state, or developmental stage",
    "suitable": "Suitable: the reference matches the species, tissue, and health or disease state of the dataset",
}
NO_MODEL = "none"


class Candidate(BaseModel):
    """A reference a tool could use for a dataset."""
    model: str | None = None  # model file, for tools that have several
    description: str
    note: str = ""  # how the tool came to propose it


class Selection(BaseModel):
    """What one tool will do for one dataset."""
    reference: str  # tool name
    model: str | None = None
    description: str = ""
    verdict: Verdict
    reasons: list[str]
    alternatives: list[str] = []


class Explanation(BaseModel):
    rationale: str
    caveats: list[str]


class ReferenceRun(BaseModel):
    reference: str
    status: Literal["ran", "skipped", "failed"]
    selection: Selection
    rationale: str = ""
    caveats: list[str] = []
    outputs: list[str] = []
    summary: dict = {}
    error: str | None = None
    seconds: float | None = None


class DatasetResult(BaseModel):
    dataset: Dataset
    runs: list[ReferenceRun]


@dataclass(frozen=True)
class Tool:
    name: str
    slug: str  # used in output file names
    candidates: Callable[[Dataset], Awaitable[tuple[list[Candidate], list[str]]]]  # candidates, and others considered
    run: Callable[[Dataset, Selection], Awaitable[tuple[list[str], dict, float]]]  # outputs, summary, seconds


# ---------------------------------------------------------------- selection

def _state(dataset: Dataset) -> str:
    return (
        "You are an expert cell biologist selecting a pre-trained reference for cell type annotation "
        "of a single-cell dataset. The reference must match the species, tissue, and health or disease "
        f"state of the dataset.\nDataset: {dataset.context()}."
    )


async def _suitability(dataset: Dataset, tool: Tool, candidate: Candidate) -> tuple[Verdict, float]:
    name = f"{tool.name} model {candidate.model}" if candidate.model else tool.name
    answer = await decide(_state(dataset), {"suitability": score(
        f"Reference `{name}`: {candidate.description}\n"
        "How suitable is this reference for annotating the cell types of this dataset?",
        list(SUITABILITY.values()),
    )})
    level, probability = top_level(answer["suitability"])
    return list(SUITABILITY)[level], probability


async def select(tool: Tool, dataset: Dataset) -> Selection:
    """Judge each candidate the tool proposes and keep the most suitable one."""
    candidates, others = await tool.candidates(dataset)
    if not candidates:
        return Selection(reference=tool.name, verdict="not_suitable", alternatives=others,
                         reasons=[f"No {tool.name} reference matches this dataset."])
    # One request per candidate: the decision model is sharpest when asked one thing at a time.
    judged = await asyncio.gather(*(_suitability(dataset, tool, candidate) for candidate in candidates))
    order = list(SUITABILITY)
    # Best verdict wins; candidates are already in the tool's order of preference, which breaks ties.
    best = max(range(len(candidates)), key=lambda i: (order.index(judged[i][0]), -i))
    candidate, (verdict, probability) = candidates[best], judged[best]
    described = [f"{c.model or tool.name} ({v.replace('_', ' ')}, {p:.2f})"
                 for i, (c, (v, p)) in enumerate(zip(candidates, judged)) if i != best]
    reasons = [f"{verdict.replace('_', ' ')} ({probability:.2f})"] + ([candidate.note] if candidate.note else [])
    return Selection(reference=tool.name, model=candidate.model, description=candidate.description,
                     verdict=verdict, reasons=reasons, alternatives=described + others)


# ------------------------------------------------------------- CellTypist

_catalog: dict[str, str] | None = None
_catalog_lock = asyncio.Lock()


def _fetch_catalog() -> dict[str, str]:
    raw = subprocess.check_output(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "60", CELLTYPIST_CATALOG_URL], text=True
    )
    return {model["filename"]: model["details"] for model in json.loads(raw)["models"]}


async def celltypist_catalog() -> dict[str, str]:
    """CellTypist model file -> description, fetched once per process."""
    global _catalog
    async with _catalog_lock:
        if _catalog is None:
            _catalog = await asyncio.to_thread(_fetch_catalog)
    return _catalog


async def _celltypist_candidates(dataset: Dataset) -> tuple[list[Candidate], list[str]]:
    """Rank the whole catalog in one question; the models ranked above "none" are the candidates."""
    catalog = await celltypist_catalog()
    answer = (await decide(_state(dataset), {"model": choice(
        "Which reference model best matches this dataset?",
        {**catalog, NO_MODEL: "No listed model is appropriate for this dataset"},
    )}))["model"]
    ranked = sorted(answer["probabilities"].items(), key=lambda item: item[1], reverse=True)
    cutoff = [name for name, _ in ranked].index(NO_MODEL)
    above = ranked[:cutoff][:CELLTYPIST_SHORTLIST_SIZE]
    candidates = [
        Candidate(model=name, description=catalog[name],
                  note=f"ranked {position} of {len(catalog)} catalog models (probability {probability:.2f})")
        for position, (name, probability) in enumerate(above, start=1)
    ]
    if candidates:
        return candidates, []
    closest = [f"{name} ({p:.2f})" for name, p in ranked[1:1 + CELLTYPIST_SHORTLIST_SIZE]]
    return [], [f'"no model fits" ranked first ({ranked[0][1]:.2f})'] + closest


# ------------------------------------------------------------- panhumanpy

PANHUMANPY_DESCRIPTION = (
    "panhumanpy (Pan-human Azimuth) is a neural-network annotator trained on healthy human tissues "
    "from across the body, giving hierarchical cell type labels. It suits broad annotation of healthy "
    "human tissue and can interpret many non-cancer disease datasets against its healthy reference. "
    "Its applicability is limited for developmental stages, disease-specific cell states, and especially cancer."
)


async def _panhumanpy_candidates(dataset: Dataset) -> tuple[list[Candidate], list[str]]:
    return [Candidate(description=PANHUMANPY_DESCRIPTION)], []


# -------------------------------------------------------------- explanation

def _explainer() -> Agent:
    return Agent(
        name="Reference rationale writer",
        instructions=(
            "You explain to a biologist why a reference was chosen to annotate the cell types of their "
            "single-cell dataset, and what to be careful about when reading the labels. "
            "You receive the dataset context, the reference description, and the suitability verdict "
            "from the selection step. Write a rationale of at most two sentences, and up to three "
            "caveats of one sentence each. Base caveats on real differences between the dataset and the "
            "reference: species, tissue coverage, health or disease state, developmental stage. "
            "If the verdict is 'suitable with caveats', the first caveat must name the specific difference. "
            "If the verdict is 'suitable', give at most one caveat, or none. "
            "Do not repeat the probabilities, do not speculate about properties of the dataset that are "
            "not in its context (for example its assay or donors), and do not give generic warnings that "
            "apply to any classifier. "
            "Be scientifically accurate."
        ),
        output_type=Explanation,
        model=BASE_MODEL_NAME,
        model_settings=ModelSettings(reasoning=Reasoning(effort=BASE_MODEL_REASONING_LEVEL)),
    )


async def explain(dataset: Dataset, selection: Selection) -> Explanation:
    """Rationale and caveats in prose; falls back to the selection facts if the model call fails."""
    try:
        async with api_slots:
            result = await Runner.run(_explainer(), input=(
                f"Dataset: {dataset.context()}\n"
                f"Reference: {selection.reference}{f' model {selection.model}' if selection.model else ''}. "
                f"{selection.description}\n"
                f"Verdict: {selection.verdict.replace('_', ' ')}"
            ))
        return result.final_output_as(Explanation)
    except (AgentsException, APIError) as exc:
        log(f"  rationale for {selection.reference} on {dataset.name} not written ({type(exc).__name__})")
        return Explanation(rationale="Selected by the decision model: " + "; ".join(selection.reasons), caveats=[])


# --------------------------------------------------------------------- runs

CELLTYPIST_SCRIPT = '''
import json
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import celltypist
from celltypist import models

P = json.loads(__PARAMS__)
adata = sc.read_h5ad(P["input"])

sample = adata.X[:200]
sample = sample.toarray() if sp.issparse(sample) else np.asarray(sample)
normalized_from_counts = bool(sample.min() >= 0 and np.allclose(sample, np.round(sample)))
if normalized_from_counts:
    # CellTypist expects log1p of counts normalized to 10,000 per cell.
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

models.download_models(model=P["model"])
model = models.Model.load(model=P["model"])
predictions = celltypist.annotate(adata, model=model, majority_voting=True)
result = predictions.to_adata(insert_conf_by="majority_voting")

if "X_umap" in result.obsm:
    sc.settings.figdir = "/output/"
    sc.pl.umap(result, color=["majority_voting", "conf_score"], ncols=1, save=P["plot_suffix"], show=False)
result.write_h5ad(P["output"])

labels = result.obs["majority_voting"].value_counts()
labels = labels[labels > 0]
summary = {
    "cells": int(result.n_obs),
    "model_genes_found": int(np.isin(model.features, adata.var_names).sum()),
    "model_genes": int(len(model.features)),
    "normalized_from_counts": normalized_from_counts,
    "label_column": "majority_voting",
    "labels": int(len(labels)),
    "top_labels": {str(name): int(count) for name, count in labels.head(10).items()},
    "confidence_column": "conf_score",
    "confidence_quartiles": [round(float(q), 3) for q in result.obs["conf_score"].quantile([0.25, 0.5, 0.75])],
}
with open(P["summary"], "w") as handle:
    json.dump(summary, handle)
'''

PANHUMANPY_SCRIPT = '''
import json
import anndata as ad
import panhumanpy as ph

P = json.loads(__PARAMS__)
adata = ad.read_h5ad(P["input"])
azimuth = ph.AzimuthNN(adata)
azimuth.azimuth_embed()
umap = azimuth.azimuth_umap()
result = azimuth.pack_adata()
result.obsm["X_umap"] = umap
result.write_h5ad(P["output"])

labels = result.obs["final_level_labels"].value_counts()
labels = labels[labels > 0]
summary = {
    "cells": int(result.n_obs),
    "label_column": "final_level_labels",
    "labels": int(len(labels)),
    "top_labels": {str(name): int(count) for name, count in labels.head(10).items()},
    "confidence_column": "final_level_confidence",
    "confidence_quartiles": [round(float(q), 3)
                             for q in result.obs["final_level_confidence"].astype(float).quantile([0.25, 0.5, 0.75])],
}
with open(P["summary"], "w") as handle:
    json.dump(summary, handle)
'''

PANHUMANPY_PLOT_SCRIPT = '''
import json
import scanpy as sc

P = json.loads(__PARAMS__)
sc.settings.figdir = "/output/"
adata = sc.read_h5ad(P["annotated"])
sc.pl.umap(adata, color=["final_level_labels", "final_level_confidence"], ncols=1, save=P["plot_suffix"], show=False)
'''

_container_slots = asyncio.Semaphore(MAX_CONCURRENT_CONTAINERS)


async def _container(dataset: Dataset, image: str, script: str, params: dict, output_name: str) -> tuple[Path, float]:
    """Run one script in a container. Returns the output file and the run time, excluding the wait for a slot."""
    code = script.replace("__PARAMS__", repr(json.dumps(params)))
    async with _container_slots:
        started = time.monotonic()
        with custom_span("Container run", data={"dataset": dataset.name, "image": Path(image).name, "output": output_name}):
            output = await run_container(
                CONTAINER_RUNTIME, Path(dataset.input_path), Path(dataset.output_dir), image,
                output_name, code, CONTAINER_TIMEOUT_SECONDS,
            )
        return output, time.monotonic() - started


def _collect(output: Path, plot: Path, summary: Path, seconds: float) -> tuple[list[str], dict, float]:
    """Gather a run's outputs. The summary file only carries numbers out of the container, so it is removed."""
    outputs = [str(path) for path in (output, plot) if path.is_file()]
    numbers = {}
    if summary.is_file():
        numbers = json.loads(summary.read_text())
        summary.unlink()
    return outputs, numbers, round(seconds, 1)


async def _run_celltypist(dataset: Dataset, selection: Selection) -> tuple[list[str], dict, float]:
    name = f"{dataset.stem}_celltypist"
    output, seconds = await _container(dataset, CELLTYPIST_IMAGE_NAME, CELLTYPIST_SCRIPT, {
        "input": f"/input/{dataset.name}", "model": selection.model,
        "output": f"/output/{name}.h5ad", "summary": f"/output/{name}_summary.json",
        "plot_suffix": f"_{name}.png",
    }, f"{name}.h5ad")
    return _collect(output, output.with_name(f"umap_{name}.png"), output.with_name(f"{name}_summary.json"), seconds)


async def _run_panhumanpy(dataset: Dataset, selection: Selection) -> tuple[list[str], dict, float]:
    name = f"{dataset.stem}_panhumanpy"
    output, seconds = await _container(dataset, PANHUMANPY_IMAGE_NAME, PANHUMANPY_SCRIPT, {
        "input": f"/input/{dataset.name}",
        "output": f"/output/{name}.h5ad", "summary": f"/output/{name}_summary.json",
    }, f"{name}.h5ad")
    plot = output.with_name(f"umap_{name}.png")
    try:  # the plot uses scanpy, which only the CellTypist image has
        await _container(dataset, CELLTYPIST_IMAGE_NAME, PANHUMANPY_PLOT_SCRIPT, {
            "annotated": f"/output/{name}.h5ad", "plot_suffix": f"_{name}.png",
        }, plot.name)
    except (RuntimeError, OSError, ValueError) as exc:
        log(f"  panhumanpy plot for {dataset.name} failed: {str(exc)[-300:]}")
    return _collect(output, plot, output.with_name(f"{name}_summary.json"), seconds)


TOOLS = [
    Tool("CellTypist", "celltypist", _celltypist_candidates, _run_celltypist),
    Tool("panhumanpy", "panhumanpy", _panhumanpy_candidates, _run_panhumanpy),
]


def expected_outputs(dataset: Dataset) -> list[Path]:
    """Annotated files the tools may write for a dataset; intake checks none exist yet."""
    return [Path(dataset.output_dir) / f"{dataset.stem}_{tool.slug}.h5ad" for tool in TOOLS]


async def plan_dataset(dataset: Dataset) -> list[Selection]:
    """One selection per tool. Fast: only the decision model is called."""
    return list(await asyncio.gather(*(select(tool, dataset) for tool in TOOLS)))


async def _run(dataset: Dataset, tool: Tool, selection: Selection) -> ReferenceRun:
    """Carry out one selection. Failures are reported, not raised."""
    chosen = f" with {selection.model}" if selection.model else ""
    if selection.verdict == "not_suitable":
        log(f"[{dataset.name}] {tool.name}: skipped. {selection.reasons[0]}")
        return ReferenceRun(reference=tool.name, status="skipped", selection=selection)

    log(f"[{dataset.name}] {tool.name}{chosen}: queued to run")
    explanation = asyncio.create_task(explain(dataset, selection))
    try:
        outputs, summary, seconds = await tool.run(dataset, selection)
        status, error = "ran", None
        log(f"[{dataset.name}] {tool.name}{chosen}: done, {seconds:.0f}s in the container")
    except (RuntimeError, OSError, ValueError) as exc:
        outputs, summary, seconds, status, error = [], {}, None, "failed", str(exc)
        log(f"[{dataset.name}] {tool.name}{chosen}: FAILED. {str(exc).strip()[-300:]}")
    text = await explanation
    return ReferenceRun(
        reference=tool.name, status=status, selection=selection, rationale=text.rationale,
        caveats=text.caveats, outputs=outputs, summary=summary, error=error, seconds=seconds,
    )


async def annotate_dataset(dataset: Dataset, plan: list[Selection]) -> DatasetResult:
    """Run a confirmed plan (one selection per tool, in TOOLS order) for one dataset."""
    runs = await asyncio.gather(*(_run(dataset, tool, selection) for tool, selection in zip(TOOLS, plan)))
    return DatasetResult(dataset=dataset, runs=list(runs))
