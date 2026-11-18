"""Clustering-based annotation: name clusters from their marker genes, and test each name against the data.

Needs no reference. For one dataset:
  1. A container clusters the cells and finds the marker genes of each cluster.
  2. The knowledge model names each cluster from its markers and the dataset
     context, in one call so the names stay consistent.
  3. Every name is tested against the expression data. The knowledge model names
     the cell type most easily mistaken for it and the genes expected in each of
     the two; these need not be among the cluster's markers. A container looks up
     the percentage of cells expressing those genes in the cluster and outside it. The
     knowledge model reads the result and the decision model gives the verdict: a
     cluster whose expression supports the other cell type takes its name.
  4. The decision model compares the names; clusters whose names mean the same
     cell type are merged under one name. These are the granular cell types.
  5. The knowledge model groups the granular names under their broad cell type and
     the decision model checks each grouping, so every broad type contains its
     granular types.
  6. A container writes the names into the annotated file and plots them.
"""

import asyncio
import itertools
import json
from dataclasses import dataclass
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
    MARKER_RESOLUTION,
    MARKER_TEST_METHOD,
    MARKER_TOP_N,
    MARKER_USE_RAW,
)
from decision import api_slots, decide, noul, score, top_level
from query_context_types import Dataset
from reference_based import Selection, Tool, discard, run_script
from utils import log

UNASSIGNED = "unassigned"

# Step 1, in the container: cluster the cells and find each cluster's markers.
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

key = f"leiden_{P['resolution']}"
sc.tl.leiden(adata, resolution=P["resolution"], key_added=key)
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
    adata.uns[f"markers_{P['resolution']}"] = marker_df.reset_index(drop=True).astype({"group": str})
    del adata.uns["rank_genes_groups"]

adata.write_h5ad(P["output"])
with open(P["work"], "w") as handle:
    json.dump({"cells": int(adata.n_obs), "normalized_from_counts": normalized_from_counts,
               "computed": computed, "clusters": clusters}, handle)
'''

# Step 3, in the container: for each cluster, the fraction of cells expressing each gene of its test (any count
# above zero), in the cluster and in all other cells.
LOOKUP_SCRIPT = '''
import json
import numpy as np
import scanpy as sc

P = json.loads(__PARAMS__)
adata = sc.read_h5ad(P["annotated"])
cluster = adata.obs[f"leiden_{P['resolution']}"].astype(str)
position = {gene.upper(): i for i, gene in enumerate(adata.var_names)}  # symbols are matched whatever their case
expressed = adata.X > 0
expressed = expressed.tocsc() if hasattr(expressed, "tocsc") else np.asarray(expressed)
everywhere = np.asarray(expressed.sum(axis=0)).ravel()

expressing = {}
for name, genes in P["genes"].items():
    inside = (cluster == name).values
    found = [gene for gene in dict.fromkeys(genes) if gene in position]
    columns = [position[gene] for gene in found]
    within = np.asarray(expressed[inside][:, columns].sum(axis=0)).ravel()
    cells_in, cells_out = max(int(inside.sum()), 1), max(int((~inside).sum()), 1)
    expressing[name] = {gene: [round(float(count / cells_in), 3), round(float((everywhere[column] - count) / cells_out), 3)]
                        for gene, column, count in zip(found, columns, within)}

with open(P["work"], "w") as handle:
    json.dump(expressing, handle)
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
    granular = obs[f"leiden_{P['resolution']}"].astype(str).map(P["names"])
    obs["broad_cell_type"] = granular.map(P["broad"]).astype("category")  # granular name -> broad name
    obs["granular_cell_type"] = granular.astype("category")
    # Rewrite the cell table only, not the expression matrix. The new table is complete before the old one goes.
    ad.io.write_elem(handle, "obs_with_names", obs)
    del handle["obs"]
    handle.move("obs_with_names", "obs")
    umap = handle["obsm/X_umap"][:]

sc.settings.figdir = "/output/"
cells = ad.AnnData(obs=obs, obsm={"X_umap": umap})
sc.pl.umap(cells, color=["broad_cell_type", "granular_cell_type"], ncols=1, save=P["plot_suffix"], show=False)
'''


# ------------------------------------------------------- the knowledge model

def _knowledge_agent(name: str, instructions: str, output_type: type | None = None) -> Agent:
    return Agent(
        name=name, instructions=instructions, output_type=output_type, model=KNOWLEDGE_MODEL_NAME,
        model_settings=ModelSettings(reasoning=Reasoning(effort=KNOWLEDGE_MODEL_REASONING_LEVEL),
                                     temperature=KNOWLEDGE_MODEL_TEMPERATURE),
    )


async def _ask(agent: Agent, text: str, dataset: Dataset):
    """One call to the knowledge model. Returns its answer, or None if the call failed."""
    try:
        async with api_slots:
            return (await Runner.run(agent, text)).final_output
    except (AgentsException, APIError) as exc:
        log(f"  {agent.name} for {dataset.name} failed once ({type(exc).__name__}); asking again")
        return None


def _type_sizes(names: dict[str, str], cells: dict[str, int]) -> dict[str, int]:
    """Cell type -> number of cells, largest first. names maps cluster -> cell type."""
    sizes: dict[str, int] = {}
    for cluster, name in names.items():
        sizes[name] = sizes.get(name, 0) + cells[cluster]
    return dict(sorted(sizes.items(), key=lambda item: item[1], reverse=True))


# ------------------------------------------------- naming (knowledge model)

class ClusterName(BaseModel):
    cell_type: str
    key_markers: list[str]


class ClusterNames(BaseModel):
    clusters: list[ClusterName]  # one per cluster, in the order the clusters were listed


ANNOTATOR = _knowledge_agent("Cluster annotator", (
    "You are an expert cell biologist annotating clusters of a single-cell dataset. You are given "
    "the dataset context and, for each cluster, its marker genes ordered from strongest. "
    "Name the cell type of each cluster. Use a standard cell type name, in the singular, as "
    "specific as the markers support and consistent with the dataset's species and tissue. "
    "For each cluster, list the three to five of its own given markers that support the name most. "
    "Give exactly one answer per cluster, in the same order as the clusters are listed."
), ClusterNames)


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


async def propose_names(dataset: Dataset, clusters: dict[str, dict]) -> dict[str, ClusterName]:
    """Ask the knowledge model to name clusters. Asks again for clusters without a grounded answer."""
    waiting = dict(clusters)
    named: dict[str, ClusterName] = {}
    for _ in range(MARKER_ANNOTATION_ATTEMPTS):
        if not waiting:
            break
        listing = "\n".join(f"Cluster {cluster} ({info['cells']} cells): {', '.join(info['markers'])}"
                            for cluster, info in waiting.items())
        answer = await _ask(ANNOTATOR, f"Dataset: {dataset.context()}\n{listing}", dataset)
        if answer is None:
            continue
        accepted = grounded_names(answer.clusters, waiting)
        named.update(accepted)
        waiting = {cluster: info for cluster, info in waiting.items() if cluster not in accepted}
    return named


# ------------------------ testing names against the data (knowledge model and decision model)

TEST_GENES = 8  # most genes looked up for each of the two cell types of a test


class NameTest(BaseModel):
    alternative: str
    expected: list[str]
    alternative_expected: list[str]


@dataclass
class NamedCluster:
    """The name kept for a cluster after its test against the expression data."""
    cell_type: str
    key_markers: list[str]  # genes supporting the name: the annotator's, or the looked-up ones after a rename
    first: str  # the name the annotator gave
    tested: bool = False


NOMINATOR = _knowledge_agent("Marker nominator", (
    "You are an expert cell biologist. A cluster of a single-cell dataset was named a cell type from its "
    "marker genes, and the name will now be tested against the expression data. Give three things. "
    "alternative: the cell type most likely to be mistaken for the named one in this tissue, given these "
    "markers. expected: four to six genes that are expressed in the named cell type and not in the "
    "alternative. alternative_expected: four to six genes that are expressed in the alternative and not in "
    "the named cell type. Choose well-established marker genes and write official gene symbols of the "
    "dataset's species. They need not be among the listed markers."
), NameTest)

TESTING = ("You are an expert cell biologist testing a cell type name given to one cluster of a single-cell dataset "
           "against the expression data.")
READER = _knowledge_agent("Expression reviewer", (
    f"{TESTING} You are given the name, an alternative cell type, and for genes expected in "
    "each of the two the percentage of cells expressing the gene in the cluster and in all other cells of the "
    "dataset. A marker is often detected in only part of the cells of its cell type, so judge each gene by "
    "how much higher its percentage is in the cluster than in the other cells, and compare the two sets of "
    "genes. In one or two sentences, say which of the two cell types the expression supports and which genes "
    "show it."
))


def _symbols(genes: list[str]) -> list[str]:
    return [gene.strip().upper() for gene in genes if gene.strip()][:TEST_GENES]


async def propose_test(dataset: Dataset, markers: list[str], name: str) -> NameTest | None:
    """A test of one cluster's name: the cell type closest to it, and the genes that tell the two apart.

    One call per cluster. Asked for all clusters at once, the model tends to take the genes from
    each cluster's own marker list, and a cluster expresses its markers whatever it is.
    """
    text = f"Dataset: {dataset.context()}\nMarkers: {', '.join(markers)}\nName: {name}"
    for _ in range(MARKER_ANNOTATION_ATTEMPTS):
        answer = await _ask(NOMINATOR, text, dataset)
        if answer is None:
            continue
        test = NameTest(alternative=" ".join(answer.alternative.split()), expected=_symbols(answer.expected),
                        alternative_expected=_symbols(answer.alternative_expected))
        if test.alternative and test.expected and test.alternative_expected:
            return test
    return None


def _expressing(genes: list[str], measured: dict[str, list[float]]) -> str:
    shown = [f"{gene} ({measured[gene][0]:.0%} vs {measured[gene][1]:.0%})" for gene in genes if gene in measured]
    return ", ".join(shown) if shown else "none measured"


async def name_support(dataset: Dataset, name: str, test: NameTest, measured: dict[str, list[float]]) -> float:
    """Probability that the expression supports a cluster's name over the alternative of its test.

    measured maps gene -> fraction of cells expressing it in the cluster and in all other cells.
    The knowledge model reads the numbers and writes a comment: it knows marker biology better
    than the decision model does. The decision model turns the comment into a probability. If
    no comment can be had, the decision model judges from the numbers alone.
    """
    case = (f"Dataset: {dataset.context()}\nName: {name}\n"
            f"Genes expected in {name} (cells expressing, in the cluster vs elsewhere): {_expressing(test.expected, measured)}\n"
            f"Alternative: {test.alternative}\n"
            f"Genes expected in {test.alternative} (cells expressing, in the cluster vs elsewhere): "
            f"{_expressing(test.alternative_expected, measured)}")
    comment = ""
    for _ in range(MARKER_ANNOTATION_ATTEMPTS):
        comment = " ".join(str(await _ask(READER, case, dataset) or "").split())
        if comment:
            break
    answer = await decide(f"{TESTING} {case}" + (f"\nReviewer's comment: {comment}" if comment else ""), {"supported": noul(
        f"Does the expression support the name '{name}' over the alternative '{test.alternative}'?")})
    return answer["supported"]["noul"]


async def tested_names(dataset: Dataset, name: str, clusters: dict[str, dict],
                     proposals: dict[str, ClusterName]) -> tuple[dict[str, NamedCluster], float]:
    """Step 3 for every named cluster. Returns the names kept and the seconds spent in the container.

    One test per cluster, one container run to look up the genes of all tests, one verdict per
    cluster. A cluster keeps the annotator's name unless the expression supports the alternative.
    The outcome of a test is not reported beyond the rename: a name that wins against one
    alternative may still lose to a third cell type.
    """
    tests = dict(zip(proposals, await asyncio.gather(
        *(propose_test(dataset, clusters[cluster]["markers"], proposal.cell_type) for cluster, proposal in proposals.items())
    )))
    lookup, seconds = await run_script(dataset, CELLTYPIST_IMAGE_NAME, LOOKUP_SCRIPT, {
        "annotated": f"/output/{name}.h5ad", "work": f"/output/{name}_expressing.json", "resolution": MARKER_RESOLUTION,
        "genes": {cluster: test.expected + test.alternative_expected for cluster, test in tests.items() if test},
    }, f"{name}_expressing.json")
    try:
        expressing = json.loads(lookup.read_text())
    finally:
        discard(lookup)  # only carries the fractions out of the container

    async def kept(cluster: str, proposal: ClusterName) -> NamedCluster:
        test, measured = tests[cluster], expressing.get(cluster, {})
        if test is None or not measured:
            return NamedCluster(proposal.cell_type, proposal.key_markers, proposal.cell_type)
        if await name_support(dataset, proposal.cell_type, test, measured) >= MARKER_MIN_SUPPORT:
            return NamedCluster(proposal.cell_type, proposal.key_markers, proposal.cell_type, tested=True)
        enriched = [gene for gene in test.alternative_expected if gene in measured and measured[gene][0] > measured[gene][1]]
        return NamedCluster(test.alternative, enriched, proposal.cell_type, tested=True)

    named = await asyncio.gather(*(kept(cluster, proposal) for cluster, proposal in proposals.items()))
    return dict(zip(proposals, named)), seconds


# --------------------------------------------------- merging (decision model)

RELATIONS = [
    "Unrelated cell types",
    "Different cell types of the same broad lineage",
    "One is a subtype or state of the other",
    "The same cell type under two names",
]
SUBTYPE, SAME_CELL_TYPE = len(RELATIONS) - 2, len(RELATIONS) - 1


async def _relation(dataset: Dataset, first: str, second: str, cache: dict) -> tuple[int, float]:
    """How two cell type names are related: the most probable of RELATIONS and its probability.

    The merge and the grouping ask about some of the same pairs, so answers are cached.
    """
    pair = frozenset((first.lower(), second.lower()))
    if pair not in cache:
        answer = await decide(
            "You are an expert cell biologist comparing cell type names given to clusters of one "
            f"single-cell dataset. Dataset: {dataset.context()}",
            {"relation": score(f'How are these two cell type names related: "{first}" and "{second}"?', RELATIONS)},
        )
        cache[pair] = top_level(answer["relation"])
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
    names = {cluster: spelling[name.lower()] for cluster, name in names.items()}
    total = _type_sizes(names, cells)
    distinct = [name for name in total if name != UNASSIGNED]
    pairs = list(itertools.combinations(distinct, 2))
    # One request per pair: the decision model is sharpest when asked one thing at a time.
    verdicts = await asyncio.gather(*(_relation(dataset, a, b, cache) for a, b in pairs))

    group = {name: name for name in distinct}  # union-find over names

    def root(name: str) -> str:
        while group[name] != name:
            name = group[name]
        return name

    notes = []
    for (a, b), (level, probability) in zip(pairs, verdicts):
        same = level == SAME_CELL_TYPE and probability >= MARKER_MERGE_MIN_PROBABILITY
        if same and root(a) != root(b):
            keep, drop = sorted((root(a), root(b)), key=lambda name: total[name], reverse=True)
            group[drop] = keep  # the name covering more cells is kept
            total[keep] += total[drop]
            notes.append(f'"{drop}" merged into "{keep}" ({probability:.2f})')
    return {cluster: name if name == UNASSIGNED else root(name) for cluster, name in names.items()}, notes


# --------------------------------- broad cell types (knowledge model and decision model)

class BroadTypes(BaseModel):
    broad_types: list[str]  # one per cell type name, in the order the names were listed


GROUPER = _knowledge_agent("Broad cell type grouper", (
    "You are an expert cell biologist. You are given the dataset context and the cell type names given "
    "to the clusters of a single-cell dataset. For each name, give the broad cell type it belongs to: "
    "the major cell type, without subtype, state, layer or location. For example, basal keratinocyte "
    "and spinous keratinocyte are both keratinocyte. A name that is already a major cell type stays "
    "as it is, and names of the same major cell type get exactly the same broad name. Do not go as "
    "far as a lineage or compartment, such as immune cell or stromal cell. "
    "Use a standard cell type name, in the singular. "
    "Give exactly one answer per name, in the same order as the names are listed."
), BroadTypes)


async def broad_types(dataset: Dataset, names: list[str], cache: dict) -> tuple[dict[str, str], list[str]]:
    """Group cell type names under their broad cell type.

    The knowledge model proposes a broad type for every name. The decision model checks each
    proposal: it stands only if the name is the same type as the broad type, or a subtype or
    state of it. A name without a confirmed broad type keeps its own name, so a wrong grouping
    costs detail but never mislabels. Returns name -> broad type, and a note for each proposal
    that was not confirmed.
    """
    listing = "\n".join(f"- {name}" for name in names)
    proposed: list[str] = []
    for _ in range(MARKER_ANNOTATION_ATTEMPTS):
        answer = await _ask(GROUPER, f"Dataset: {dataset.context()}\nCell type names:\n{listing}", dataset)
        answers = [" ".join(broad.split()) for broad in answer.broad_types] if answer else []
        if answers and len(answers) == len(names) and all(answers):  # matched by position, so the count must agree
            proposed = answers
            break
    if not proposed:
        return {name: name for name in names}, ["no grouping was proposed, so the broad types are the granular types"]

    # One spelling per name: a broad type that is also a granular name is written as that name.
    spelling = {name.lower(): name for name in names}
    proposed = [spelling.setdefault(broad.lower(), broad) for broad in proposed]
    different = [(name, broad) for name, broad in zip(names, proposed) if broad != name]
    # One request per pair: the decision model is sharpest when asked one thing at a time.
    relations = await asyncio.gather(*(_relation(dataset, name, broad, cache) for name, broad in different))
    groups = {name: name for name in names}
    notes = []
    for (name, broad), (level, probability) in zip(different, relations):
        if level >= SUBTYPE:
            groups[name] = broad
        else:
            notes.append(f'"{name}" not grouped under "{broad}" ({RELATIONS[level].lower()}, {probability:.2f})')
    return groups, notes


# ------------------------------------------------------------------- report

def _report_lines(work: dict, named: dict[str, NamedCluster], merged: dict[str, str], merge_notes: list[str],
                  sizes: dict[str, int], groups: dict[str, str], group_notes: list[str]) -> list[str]:
    clusters = work["clusters"]
    lines = [f"- Result: {work['cells']:,} cells in {len(clusters)} clusters at resolution {MARKER_RESOLUTION}, "
             f"{len(sizes)} cell types"]
    prepared = (["log-normalized the raw counts"] if work["normalized_from_counts"] else []) + \
               [f"computed {step}" for step in work["computed"]]
    if prepared:
        lines.append(f"- Preparation: {'; '.join(prepared)}")
    listed = ", ".join(f"{name} ({cells:,})" for name, cells in sizes.items())
    lines.append(f"- Granular cell types, in `granular_cell_type`: {listed}")
    members: dict[str, dict[str, int]] = {}  # broad type -> its granular types and their cells
    for name, cells in sizes.items():
        members.setdefault(groups[name], {})[name] = cells
    listed = "; ".join(
        f"{broad} ({sum(parts.values()):,})" + ("" if list(parts) == [broad] else f" = {' + '.join(parts)}")
        for broad, parts in sorted(members.items(), key=lambda item: sum(item[1].values()), reverse=True))
    lines.append(f"- Broad cell types: the granular types grouped under their broad type, in `broad_cell_type`: {listed}")
    lines.append("- Groupings not confirmed by the decision model: " + ("; ".join(group_notes) if group_notes else "none"))
    renamed = [f"cluster {cluster}: {name.first} to {name.cell_type}"
               for cluster, name in named.items() if name.cell_type != name.first]
    lines.append(f"- Names tested against the expression data: {sum(name.tested for name in named.values())} of "
                 f"{len(named)}; {len(renamed)} renamed" + (": " + "; ".join(renamed) if renamed else ""))
    lines.append("- Names merged as the same cell type: " + ("; ".join(merge_notes) if merge_notes else "none beyond identical names"))
    lines.append(f"- The clusters are kept in the file as `leiden_{MARKER_RESOLUTION}`, with their marker table in "
                 f"`uns['markers_{MARKER_RESOLUTION}']`")
    lines += ["- Clusters:", "", "| Cluster | Cells | Cell type | Broad cell type | Supporting genes |", "|---|---|---|---|---|"]
    lines += [f"| {cluster} | {info['cells']:,} | {merged[cluster]} | {groups[merged[cluster]]} | "
              f"{', '.join(named[cluster].key_markers) if cluster in named else ''} |" for cluster, info in clusters.items()]
    return lines + [""]


# ---------------------------------------------------------------------- run

async def run_clustering(dataset: Dataset, selection: Selection) -> tuple[list[str], dict, float]:
    name = f"{dataset.stem}_clustering"
    work_name = f"{name}_work.json"
    output, seconds = await run_script(dataset, CELLTYPIST_IMAGE_NAME, MARKER_SCRIPT, {
        "input": f"/input/{dataset.name}", "output": f"/output/{name}.h5ad", "work": f"/output/{work_name}",
        "resolution": MARKER_RESOLUTION, "method": MARKER_TEST_METHOD, "use_raw": MARKER_USE_RAW,
        "pval": MARKER_MAX_PVAL, "logfc": MARKER_MIN_LOGFC, "min_pct": MARKER_MIN_PCT, "top_n": MARKER_TOP_N,
    }, f"{name}.h5ad")
    work_file = output.with_name(work_name)  # only carries the markers out of the container
    plot = output.with_name(f"umap_{name}.png")
    try:
        work = json.loads(work_file.read_text())
        summary, more_seconds = await _name_and_label(dataset, name, work, plot)
    except BaseException:
        discard(output, plot)  # a clustered file without cell type names would look like a result
        raise
    finally:
        discard(work_file)
    return [str(path) for path in (output, plot) if path.is_file()], summary, round(seconds + more_seconds, 1)


async def _name_and_label(dataset: Dataset, name: str, work: dict, plot: Path) -> tuple[dict, float]:
    """Steps 2 to 6: name the clusters, test the names, merge, group into broad types, and write them into the file."""
    clusters = work["clusters"]
    log(f"[{dataset.name}] Clustering-based: {len(clusters)} clusters and their markers ready; naming and testing")

    proposals = await propose_names(dataset, {cluster: info for cluster, info in clusters.items() if info["markers"]})
    if not proposals:
        raise RuntimeError("The knowledge model gave no usable name for any cluster.")
    named, lookup_seconds = await tested_names(dataset, name, clusters, proposals)

    cells = {cluster: info["cells"] for cluster, info in clusters.items()}
    names = {cluster: named[cluster].cell_type if cluster in named else UNASSIGNED for cluster in clusters}
    cache: dict = {}
    merged, merge_notes = await merge_same_types(dataset, names, cells, cache)
    sizes = _type_sizes(merged, cells)
    groups, group_notes = await broad_types(dataset, [cell_type for cell_type in sizes if cell_type != UNASSIGNED], cache)
    groups[UNASSIGNED] = UNASSIGNED

    _, label_seconds = await run_script(dataset, CELLTYPIST_IMAGE_NAME, LABEL_SCRIPT, {
        "annotated": f"/output/{name}.h5ad", "resolution": MARKER_RESOLUTION, "names": merged, "broad": groups,
        "plot_suffix": f"_{name}.png",
    }, plot.name)

    caveats = ["Cell type names come from a language model reading marker genes and the dataset context. Each name "
               "is then tested against the expression of genes expected in it and in the cell type closest to it; "
               "the names are not checked against a reference."]
    untested = sum(not kept.tested for kept in named.values())
    if untested:
        caveats.append(f"{untested} cluster name(s) could not be tested against the expression data.")
    caveats.append("The broad cell types are groupings of the granular names, so an error in a granular name "
                   "carries into its broad type.")
    unnamed = sum(cell_type == UNASSIGNED for cell_type in merged.values())
    if unnamed:
        caveats.append(f"{unnamed} cluster(s) are '{UNASSIGNED}': they had no marker passing the filters, or the "
                       "model gave no usable name.")
    summary = {"lines": _report_lines(work, named, merged, merge_notes, sizes, groups, group_notes), "caveats": caveats}
    return summary, lookup_seconds + label_seconds


CLUSTERING_TOOL = Tool(
    "Clustering-based", "clustering", None, run_clustering,
    description=("Needs no reference: the cells are clustered, each cluster is named from its marker genes, and "
                 "each name is tested against the expression data, so it runs for every dataset."),
    note=f"clusters at resolution {MARKER_RESOLUTION}",
)
