"""Clustering-based annotation: name clusters from their marker genes.

Needs no reference. For one dataset:
  1. A container clusters the cells at every configured resolution and finds
     the marker genes of each cluster.
  2. The knowledge model names each cluster from its markers and the dataset
     context, one call per resolution so names stay consistent within it.
  3. Every name is reviewed. The knowledge model, in a separate call that sees
     one cluster only, comments on how well the markers support the name; the
     decision model turns that comment into a support score. Weakly supported
     names go back to the annotator with the score and the comment, for a
     bounded number of rounds; the best-supported name proposed is kept.
  4. The decision model compares the names within each resolution; clusters
     whose names mean the same cell type are merged under one name.
  5. The decision model rates how granular each resolution's annotation is;
     the least granular one gives the broad cell types and the most granular
     one the granular cell types.
  6. A container writes the names into the annotated file and plots them.
"""

import asyncio
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

from agents import Agent, ModelSettings, Runner
from agents.exceptions import AgentsException
from openai import APIError
from openai.types.shared import Reasoning
from pydantic import BaseModel

from configs import (
    CELLTYPIST_IMAGE_NAME,
    KNOWLEDGE_MODEL_NAME,
    KNOWLEDGE_MODEL_REASONING_LEVEL,
    KNOWLEDGE_MODEL_TEMPERATURE,
    MARKER_ANNOTATION_ATTEMPTS,
    MARKER_MAX_PVAL,
    MARKER_MERGE_MIN_PROBABILITY,
    MARKER_MIN_LOGFC,
    MARKER_MIN_PCT,
    MARKER_MIN_SUPPORT,
    MARKER_RESOLUTIONS,
    MARKER_REVIEW_ROUNDS,
    MARKER_TEST_METHOD,
    MARKER_TOP_N,
    MARKER_USE_RAW,
)
from decision import api_slots, decide, noul, score, top_level
from query_context_types import Dataset
from reference_based import Selection, Tool, discard, run_script
from utils import log

UNASSIGNED = "unassigned"
DESCRIPTION = (
    "Needs no reference: the cells are clustered at several resolutions and each cluster is named "
    "from its marker genes, so it runs for every dataset."
)

# Step 1, in the container: cluster at every resolution and find each cluster's markers.
MARKER_SCRIPT = '''
import json
import numpy as np
import scanpy as sc
import scipy.sparse as sp

P = json.loads(__PARAMS__)
adata = sc.read_h5ad(P["input"])

sample = adata.X[:200]
sample = sample.toarray() if sp.issparse(sample) else np.asarray(sample)
normalized_from_counts = bool(sample.min() >= 0 and np.allclose(sample, np.round(sample)))
if normalized_from_counts:
    if "counts" not in adata.layers:
        adata.layers["counts"] = adata.X.copy()  # the counts stay in a layer
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

computed = []
if "neighbors" not in adata.uns:
    if "X_pca" not in adata.obsm:
        sc.pp.highly_variable_genes(adata, n_top_genes=2000)
        sc.pp.pca(adata, mask_var="highly_variable")
        computed.append("PCA")
    sc.pp.neighbors(adata)
    computed.append("neighbors")
if "X_umap" not in adata.obsm:
    sc.tl.umap(adata)
    computed.append("UMAP")

resolutions = {}
for res in P["resolutions"]:
    key = f"leiden_{res}"
    sc.tl.leiden(adata, resolution=res, key_added=key)
    sizes = adata.obs[key].value_counts()
    clusters = {str(cluster): {"cells": int(cells), "markers": []} for cluster, cells in sizes.items()}
    testable = [cluster for cluster, cells in sizes.items() if cells > 1]  # one cell gives no statistics
    if len(sizes) > 1 and testable:
        sc.tl.rank_genes_groups(adata, key, groups=testable, method=P["method"], pts=True, use_raw=P["use_raw"])
        df = sc.get.rank_genes_groups_df(adata, group=None)
        if "group" not in df:  # scanpy leaves the column out when only one cluster was tested
            df["group"] = testable[0]
        df = df[(df["pvals_adj"] < P["pval"]) & (df["logfoldchanges"] >= P["logfc"]) & (df["pct_nz_group"] >= P["min_pct"])]
        marker_df = (df.sort_values(["group", "scores"], ascending=[True, False])
                       .groupby("group", sort=False, observed=True).head(P["top_n"]))
        for cluster, rows in marker_df.groupby("group", observed=True):
            clusters[str(cluster)]["markers"] = rows["names"].tolist()
        # Keep the marker table with the data; drop the full ranking, which is large.
        adata.uns[f"markers_{res}"] = marker_df.reset_index(drop=True).astype({"group": str})
        del adata.uns["rank_genes_groups"]
    resolutions[str(res)] = clusters

adata.write_h5ad(P["output"])
with open(P["work"], "w") as handle:
    json.dump({"cells": int(adata.n_obs), "normalized_from_counts": normalized_from_counts,
               "computed": computed, "resolutions": resolutions}, handle)
'''

# Last step, in the container: add the cell type columns to the annotated file and plot them.
LABEL_SCRIPT = '''
import json
import anndata as ad
import h5py
import scanpy as sc

P = json.loads(__PARAMS__)
with h5py.File(P["annotated"], "a") as handle:
    obs = ad.io.read_elem(handle["obs"])
    for res, names in P["names"].items():
        obs[f"cell_type_{res}"] = obs[f"leiden_{res}"].astype(str).map(names).astype("category")
    obs["broad_cell_type"] = obs[f"cell_type_{P['broad']}"]
    obs["granular_cell_type"] = obs[f"cell_type_{P['granular']}"]
    # Rewrite the cell table only, not the expression matrix. The new table is complete before the old one goes.
    ad.io.write_elem(handle, "obs_with_names", obs)
    del handle["obs"]
    handle.move("obs_with_names", "obs")
    umap = handle["obsm/X_umap"][:]

sc.settings.figdir = "/output/"
cells = ad.AnnData(obs=obs, obsm={"X_umap": umap})
sc.pl.umap(cells, color=["broad_cell_type", "granular_cell_type"], ncols=1, save=P["plot_suffix"], show=False)
'''


# ------------------------------------------------- naming (knowledge model)

class ClusterName(BaseModel):
    cell_type: str
    key_markers: list[str]


class ClusterNames(BaseModel):
    clusters: list[ClusterName]  # one per cluster, in the order the clusters were listed


def _annotator() -> Agent:
    return Agent(
        name="Cluster annotator",
        instructions=(
            "You are an expert cell biologist annotating clusters of a single-cell dataset. You are given "
            "the dataset context and, for each cluster, its marker genes ordered from strongest. "
            "Name the cell type of each cluster. Use a standard cell type name, in the singular, as "
            "specific as the markers support and consistent with the dataset's species and tissue. "
            "For each cluster, list the three to five of its own given markers that support the name most. "
            "A cluster may come with names already tried, each with a reviewer's score, from 0 to 1, for how "
            "well its markers support it, and the reviewer's comment. Reconsider such a cluster: give a "
            "better-supported name if there is one, or the best of the tried names if not. "
            "Give exactly one answer per cluster, in the same order as the clusters are listed."
        ),
        output_type=ClusterNames,
        model=KNOWLEDGE_MODEL_NAME,
        model_settings=ModelSettings(
            reasoning=Reasoning(effort=KNOWLEDGE_MODEL_REASONING_LEVEL),
            temperature=KNOWLEDGE_MODEL_TEMPERATURE,
        ),
    )


def grounded_names(answers: list[ClusterName], waiting: dict[str, dict]) -> dict[str, ClusterName]:
    """Match answers to clusters by position and keep the ones that are grounded in their cluster.

    The model is not asked to repeat cluster ids, which it often garbles. An answer counts only
    if at least half of the markers it cites are markers of the cluster at its position: an
    answer that slipped to the wrong cluster cites that other cluster's markers and is dropped.
    """
    if len(answers) != len(waiting):
        return {}
    kept = {}
    for (cluster, info), answer in zip(waiting.items(), answers):
        name = " ".join(answer.cell_type.split())
        own = [gene for gene in answer.key_markers if gene in info["markers"]]
        if name and answer.key_markers and 2 * len(own) >= len(answer.key_markers):
            kept[cluster] = ClusterName(cell_type=name, key_markers=own)
    return kept


async def propose_names(dataset: Dataset, clusters: dict[str, dict], feedback: dict[str, str]) -> dict[str, ClusterName]:
    """Ask the knowledge model to name clusters. Asks again for clusters without a grounded answer."""
    waiting = dict(clusters)
    named: dict[str, ClusterName] = {}
    for _ in range(MARKER_ANNOTATION_ATTEMPTS):
        if not waiting:
            break
        listing = "\n".join(
            f"Cluster {cluster} ({info['cells']} cells): {', '.join(info['markers'])}"
            + (f"\n  {feedback[cluster]}" if cluster in feedback else "")
            for cluster, info in waiting.items()
        )
        try:
            async with api_slots:
                result = await Runner.run(_annotator(), f"Dataset: {dataset.context()}\n{listing}")
        except (AgentsException, APIError) as exc:
            log(f"  cluster naming for {dataset.name} failed once ({type(exc).__name__}); asking again")
            continue
        accepted = grounded_names(result.final_output_as(ClusterNames).clusters, waiting)
        named.update(accepted)
        waiting = {cluster: info for cluster, info in waiting.items() if cluster not in accepted}
    return named


# -------------------------------- review (knowledge model and decision model)

@dataclass
class NamedCluster:
    """The name kept for a cluster: the best-supported of the names proposed for it."""
    cell_type: str
    key_markers: list[str]
    support: float  # probability, from the decision model, that the markers support the name
    # Every name proposed, with its support and the reviewer's comment.
    tried: list[tuple[str, float, str]] = field(default_factory=list)
    settled: bool = False  # no further revision will be asked


def _reviewer() -> Agent:
    return Agent(
        name="Cluster name reviewer",
        instructions=(
            "You are an expert cell biologist reviewing a cell type name given to one cluster of a single-cell "
            "dataset. You are given the dataset context, the cluster's marker genes ordered from strongest, and "
            "the proposed name. The markers are only the cluster's top differentially expressed genes, so a "
            "well-known marker missing from the list is not by itself evidence against a name. Judge whether "
            "the listed genes point to this cell type, as specifically as it is named. In one or two "
            "sentences, say whether the markers support the name and which of them support or contradict it. "
            "Do not name or suggest any other cell type: the annotator must reconsider from your evidence alone."
        ),
        model=KNOWLEDGE_MODEL_NAME,
        model_settings=ModelSettings(
            reasoning=Reasoning(effort=KNOWLEDGE_MODEL_REASONING_LEVEL),
            temperature=KNOWLEDGE_MODEL_TEMPERATURE,
        ),
    )


async def name_support(dataset: Dataset, markers: list[str], name: str) -> tuple[float, str]:
    """How well a cluster's markers support a proposed name, and the reviewer's comment.

    The knowledge model writes the comment: it knows marker biology better than the decision
    model does. The decision model turns the comment into a probability: it is the more
    reliable of the two at giving a verdict. If no comment can be had, the decision model
    judges from the markers alone.
    """
    case = f"Dataset: {dataset.context()}\nMarkers: {', '.join(markers)}\nProposed name: {name}"
    comment = ""
    for _ in range(MARKER_ANNOTATION_ATTEMPTS):
        try:
            async with api_slots:
                result = await Runner.run(_reviewer(), case)
        except (AgentsException, APIError) as exc:
            log(f"  review of '{name}' for {dataset.name} failed once ({type(exc).__name__}); asking again")
            continue
        comment = " ".join(str(result.final_output or "").split())
        if comment:
            break
    answer = await decide(
        "You are an expert cell biologist reviewing a cell type name given to one cluster of a single-cell "
        f"dataset. {case}" + (f"\nReviewer's comment: {comment}" if comment else ""),
        {"supported": noul("Do the marker genes support the proposed cell type name?")},
    )
    return answer["supported"]["noul"], comment


async def _judge(
    dataset: Dataset, clusters: dict[str, dict], proposals: dict[str, ClusterName]
) -> dict[str, tuple[float, str]]:
    # One review per name: a reviewer that sees a single cluster judges it on its own evidence.
    reviews = await asyncio.gather(*(name_support(dataset, clusters[cluster]["markers"], proposal.cell_type)
                                     for cluster, proposal in proposals.items()))
    return dict(zip(proposals, reviews))


async def name_clusters(dataset: Dataset, clusters: dict[str, dict]) -> dict[str, NamedCluster]:
    """Name every cluster of one resolution that has markers, with review.

    The knowledge model proposes names and every name is reviewed. Names judged weakly
    supported go back to the knowledge model with the scores and comments so far. For each
    cluster the best-supported name is kept, so a revision can only improve on the first proposal.
    """
    clusters = {cluster: info for cluster, info in clusters.items() if info["markers"]}
    proposals = await propose_names(dataset, clusters, {})
    reviews = await _judge(dataset, clusters, proposals)
    named = {cluster: NamedCluster(proposal.cell_type, proposal.key_markers, reviews[cluster][0],
                                   [(proposal.cell_type, *reviews[cluster])])
             for cluster, proposal in proposals.items()}

    for _ in range(MARKER_REVIEW_ROUNDS):
        weak = {cluster: clusters[cluster] for cluster, name in named.items()
                if name.support < MARKER_MIN_SUPPORT and not name.settled}
        if not weak:
            break
        feedback = {cluster: "Names tried, with the reviewer's support score and comment:"
                             + "".join(f"\n    - {name} ({value:.2f}): {comment}"
                                       for name, value, comment in named[cluster].tried)
                    for cluster in weak}
        revised = await propose_names(dataset, weak, feedback)
        fresh = {cluster: proposal for cluster, proposal in revised.items()
                 if proposal.cell_type.lower() not in {name.lower() for name, _, _ in named[cluster].tried}}
        reviews = await _judge(dataset, clusters, fresh)
        for cluster in weak:
            current = named[cluster]
            if cluster not in fresh:
                current.settled = True  # the knowledge model stands by a name it already gave
                continue
            proposal = fresh[cluster]
            support, comment = reviews[cluster]
            current.tried.append((proposal.cell_type, support, comment))
            if support > current.support:
                current.cell_type, current.key_markers, current.support = (
                    proposal.cell_type, proposal.key_markers, support)
    return named


# --------------------------------------------------- merging (decision model)

RELATIONS = [
    "Unrelated cell types",
    "Different cell types of the same broad lineage",
    "One is a subtype or state of the other",
    "The same cell type under two names",
]
SAME_CELL_TYPE = len(RELATIONS) - 1


async def _same_cell_type(dataset: Dataset, first: str, second: str, cache: dict) -> tuple[bool, float]:
    """Whether two names mean the same cell type. Pairs repeat across resolutions, so answers are cached."""
    pair = frozenset((first.lower(), second.lower()))
    if pair not in cache:
        answer = await decide(
            "You are an expert cell biologist comparing cell type names given to clusters of one "
            f"single-cell dataset. Dataset: {dataset.context()}",
            {"relation": score(f'How are these two cell type names related: "{first}" and "{second}"?', RELATIONS)},
        )
        level, probability = top_level(answer["relation"])
        cache[pair] = (level == SAME_CELL_TYPE and probability >= MARKER_MERGE_MIN_PROBABILITY, probability)
    return cache[pair]


async def merge_same_types(
    dataset: Dataset, names: dict[str, str], cells: dict[str, int], cache: dict
) -> tuple[dict[str, str], list[str]]:
    """Give clusters of the same cell type one name.

    names maps cluster -> cell type. Returns the merged mapping and a note for
    each set of different names the decision model judged to be the same type.
    """
    # Names differing only in letter case are the same name.
    spelling: dict[str, str] = {}
    for name in names.values():
        spelling.setdefault(name.lower(), name)
    distinct = [name for name in spelling.values() if name != UNASSIGNED]
    pairs = list(itertools.combinations(distinct, 2))
    # One request per pair: the decision model is sharpest when asked one thing at a time.
    verdicts = await asyncio.gather(*(_same_cell_type(dataset, a, b, cache) for a, b in pairs))

    group = {name: name for name in distinct}  # union-find over names

    def root(name: str) -> str:
        while group[name] != name:
            name = group[name]
        return name

    total = {name: sum(n for cluster, n in cells.items() if names[cluster].lower() == name.lower()) for name in distinct}
    notes = []
    for (a, b), (same, probability) in zip(pairs, verdicts):
        if same and root(a) != root(b):
            keep, drop = sorted((root(a), root(b)), key=lambda name: total[name], reverse=True)
            group[drop] = keep  # the name covering more cells is kept
            total[keep] += total[drop]
            notes.append(f'"{drop}" merged into "{keep}" ({probability:.2f})')
    merged = {cluster: (name if name == UNASSIGNED else root(spelling[name.lower()])) for cluster, name in names.items()}
    return merged, notes


# ------------------------------------------- broad and granular (decision model)

GRANULARITY = [
    "Only major cell classes, each named once",
    "Major cell classes, with a few of them split into subtypes or states",
    "Many of the cell classes are split into subtypes or states",
    "Most cell classes are split into fine subtypes or states",
]


def _type_sizes(names: dict[str, str], cells: dict[str, int]) -> dict[str, int]:
    """Cell type -> number of cells, largest first."""
    sizes: dict[str, int] = {}
    for cluster, name in names.items():
        sizes[name] = sizes.get(name, 0) + cells[cluster]
    return dict(sorted(sizes.items(), key=lambda item: item[1], reverse=True))


async def rate_granularity(dataset: Dataset, types: dict[str, dict[str, int]]) -> dict[str, float]:
    """How granular each resolution's annotation is, from 0 (major classes) to 3 (fine subtypes).

    Each resolution is rated in its own request, so the ratings do not compete.
    """
    state = ("You are an expert cell biologist reviewing cluster annotations of one single-cell dataset, made at "
             f"several clustering resolutions. Dataset: {dataset.context()}")
    answers = await asyncio.gather(*(
        decide(state, {"granularity": score(
            f"This is the annotation at one resolution. {len(sizes)} cell types: "
            + ", ".join(f"{name} ({cells} cells)" for name, cells in sizes.items())
            + "\nHow granular is this annotation?",
            GRANULARITY,
        )})
        for sizes in types.values()
    ))
    return {resolution: answer["granularity"]["score"] for resolution, answer in zip(types, answers)}


def pick_levels(granularity: dict[str, float]) -> dict[str, str]:
    """The least granular resolution is the broad annotation, the most granular one the granular annotation.

    Ties go to the lower resolution for broad and the higher one for granular.
    """
    return {
        "broad": min(granularity, key=lambda res: (granularity[res], float(res))),
        "granular": max(granularity, key=lambda res: (granularity[res], float(res))),
    }


# ------------------------------------------------------------------- report

def _table(clusters: dict[str, dict], named: dict[str, NamedCluster], merged: dict[str, str]) -> list[str]:
    rows = ["", "| Cluster | Cells | Cell type | Support | Supporting markers |", "|---|---|---|---|---|"]
    for cluster, info in clusters.items():
        name = named.get(cluster)
        rows.append(f"| {cluster} | {info['cells']:,} | {merged[cluster]} | "
                    f"{f'{name.support:.2f}' if name else ''} | {', '.join(name.key_markers) if name else ''} |")
    return rows + [""]


def _review_lines(named: dict[str, dict[str, NamedCluster]]) -> list[str]:
    """What the review changed, and what it left weakly supported."""
    reviewed = [(res, cluster, name) for res, clusters in named.items() for cluster, name in clusters.items()
                if len(name.tried) > 1]
    changed = [f"resolution {res} cluster {cluster}: {name.tried[0][0]} ({name.tried[0][1]:.2f}) to "
               f"{name.cell_type} ({name.support:.2f})"
               for res, cluster, name in reviewed if name.cell_type != name.tried[0][0]]
    total = sum(len(clusters) for clusters in named.values())
    weak = sum(1 for clusters in named.values() for name in clusters.values() if name.support < MARKER_MIN_SUPPORT)
    lines = [f"- Review: {total} names judged; {len(reviewed)} received a new proposal; "
             f"{len(changed)} changed; {weak} still below {MARKER_MIN_SUPPORT} support"]
    if changed:
        lines.append("- Names changed after review: " + "; ".join(changed))
    return lines


def _report_lines(work: dict, named: dict, merged: dict, notes: dict, types: dict,
                  granularity: dict, picks: dict) -> list[str]:
    per_resolution = "; ".join(f"{res}: {len(work['resolutions'][res])} clusters, {len(sizes)} cell types"
                               for res, sizes in types.items())
    lines = [f"- Result: {work['cells']:,} cells clustered at {len(types)} resolutions ({per_resolution})"]
    prepared = (["log-normalized the raw counts"] if work["normalized_from_counts"] else []) + \
               [f"computed {step}" for step in work["computed"]]
    if prepared:
        lines.append(f"- Preparation: {'; '.join(prepared)}")
    lines.append("- Granularity of each resolution, rated by the decision model from 0 (major classes only) "
                 "to 3 (fine subtypes): " + "; ".join(f"{res}: {value:.2f}" for res, value in granularity.items()))
    for level, column, why in (("broad", "broad_cell_type", "least granular"),
                               ("granular", "granular_cell_type", "most granular")):
        resolution = picks[level]
        listed = ", ".join(f"{name} ({cells:,})" for name, cells in types[resolution].items())
        lines.append(f"- {level.capitalize()} cell types: resolution {resolution} ({why}), in `{column}`: {listed}")
    lines += _review_lines(named)
    merges = [f"resolution {res}: {note}" for res, items in notes.items() for note in items]
    lines.append("- Names merged as the same cell type: " + ("; ".join(merges) if merges else "none beyond identical names"))
    lines.append("- Every resolution is kept in the file as `leiden_<resolution>` and `cell_type_<resolution>`, "
                 "with its marker table in `uns['markers_<resolution>']`")
    for level in ("broad", "granular"):
        resolution = picks[level]
        if level == "granular" and resolution == picks["broad"]:
            break
        lines += [f"- Clusters at the {level} resolution ({resolution}):"]
        lines += _table(work["resolutions"][resolution], named[resolution], merged[resolution])
    return lines


# ---------------------------------------------------------------------- run

async def run_clustering(dataset: Dataset, selection: Selection) -> tuple[list[str], dict, float]:
    name = f"{dataset.stem}_clustering"
    work_name = f"{name}_work.json"
    output, seconds = await run_script(dataset, CELLTYPIST_IMAGE_NAME, MARKER_SCRIPT, {
        "input": f"/input/{dataset.name}", "output": f"/output/{name}.h5ad", "work": f"/output/{work_name}",
        "resolutions": MARKER_RESOLUTIONS, "method": MARKER_TEST_METHOD, "use_raw": MARKER_USE_RAW,
        "pval": MARKER_MAX_PVAL, "logfc": MARKER_MIN_LOGFC, "min_pct": MARKER_MIN_PCT, "top_n": MARKER_TOP_N,
    }, f"{name}.h5ad")
    work_file = output.with_name(work_name)  # only carries the markers out of the container
    plot = output.with_name(f"umap_{name}.png")
    try:
        work = json.loads(work_file.read_text())
        summary, label_seconds = await _name_and_label(dataset, name, work, plot)
    except BaseException:
        discard(output, plot)  # a clustered file without cell type names would look like a result
        raise
    finally:
        discard(work_file)
    return [str(path) for path in (output, plot) if path.is_file()], summary, round(seconds + label_seconds, 1)


async def _name_and_label(dataset: Dataset, name: str, work: dict, plot: Path) -> tuple[dict, float]:
    """Steps 2 to 6: name the clusters, review, merge, pick the levels, and write them into the file."""
    resolutions = work["resolutions"]
    log(f"[{dataset.name}] Clustering-based: clusters and markers ready "
        f"({', '.join(f'{res}: {len(clusters)}' for res, clusters in resolutions.items())}); naming and reviewing")

    named = dict(zip(resolutions, await asyncio.gather(
        *(name_clusters(dataset, clusters) for clusters in resolutions.values())
    )))
    if not any(named.values()):
        raise RuntimeError("The knowledge model gave no usable name for any cluster.")

    cache: dict = {}
    merged, notes, types = {}, {}, {}
    for resolution, clusters in resolutions.items():
        cells = {cluster: info["cells"] for cluster, info in clusters.items()}
        names = {cluster: named[resolution][cluster].cell_type if cluster in named[resolution] else UNASSIGNED
                 for cluster in clusters}
        merged[resolution], notes[resolution] = await merge_same_types(dataset, names, cells, cache)
        types[resolution] = _type_sizes(merged[resolution], cells)

    granularity = await rate_granularity(dataset, {res: sizes for res, sizes in types.items() if named[res]})
    picks = pick_levels(granularity)

    _, label_seconds = await run_script(dataset, CELLTYPIST_IMAGE_NAME, LABEL_SCRIPT, {
        "annotated": f"/output/{name}.h5ad", "names": merged,
        "broad": picks["broad"], "granular": picks["granular"], "plot_suffix": f"_{name}.png",
    }, plot.name)

    caveats = ["Cell type names come from a language model reading marker genes and the dataset context, and "
               "are reviewed by the same model in a separate call, scored by a decision model; they are not checked "
               "against a reference."]
    weak = sum(1 for clusters in named.values() for kept in clusters.values() if kept.support < MARKER_MIN_SUPPORT)
    if weak:
        caveats.append(f"{weak} cluster name(s) across the resolutions kept a support below {MARKER_MIN_SUPPORT} "
                       "after review; see the Support column.")
    if picks["broad"] != picks["granular"]:
        caveats.append("The broad and granular names come from two separate clusterings, so a granular type "
                       "is not always contained in a single broad type.")
    else:
        caveats.append("Only one resolution was annotated, so the broad and granular names are the same.")
    unnamed = sum(1 for names in merged.values() for cell_type in names.values() if cell_type == UNASSIGNED)
    if unnamed:
        caveats.append(f"{unnamed} cluster(s) across the resolutions are '{UNASSIGNED}': they had no marker "
                       "passing the filters, or the model gave no usable name.")
    summary = {"lines": _report_lines(work, named, merged, notes, types, granularity, picks), "caveats": caveats}
    return summary, label_seconds


CLUSTERING_TOOL = Tool(
    "Clustering-based", "clustering", None, run_clustering,
    description=DESCRIPTION,
    note=f"clusters at resolutions {', '.join(str(r) for r in MARKER_RESOLUTIONS)}",
)
