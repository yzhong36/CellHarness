"""Checks against the live models. Run, with the package installed: python tests/live_checks.py

These call the real endpoint, so results can shift when a model or the
CellTypist catalog changes. A failure means: look at the case, not necessarily a bug.
"""

import asyncio
import sys
import tempfile
from pathlib import Path

from agents import set_default_openai_client, set_tracing_disabled
from openai import AsyncOpenAI

from cellharness.configs import DECISION_API_KEY, DECISION_API_URL, LLM_API_KEY, LLM_API_URL

from cellharness.intake import DatasetRequest, check_requests, unsupported_context
from cellharness.query_context_types import Dataset
from cellharness.annotation import plan_dataset
from cellharness.clustering_based import (
    ClusterName, NameTest, broad_types, grounded_names, merge_same_types, propose_test, supports_name,
)


def dataset(species: str, tissue: str, state: str, name: str = "a.h5ad") -> Dataset:
    return Dataset(input_path=f"/data/{name}", species=species, tissue=tissue, health_state=state, output_dir="/out")


# (species, tissue, state) -> expected CellTypist model (None = skipped), panhumanpy runs?
SELECTION = [
    (("human", "heart", "healthy"), "Healthy_Adult_Heart.pkl", True),
    (("human", "lung", "healthy"), "Human_Lung_Atlas.pkl", True),
    (("human", "skin", "healthy"), "Adult_Human_Skin.pkl", True),
    (("human", "breast", "healthy"), "Cells_Adult_Breast.pkl", True),
    (("human", "prostate", "healthy"), None, True),
    (("human", "skeletal muscle", "healthy"), None, True),
    (("human", "esophagus mucosa", "healthy"), None, True),
    (("human", "esophagus muscularis", "healthy"), None, True),
    (("human", "lung", "idiopathic pulmonary fibrosis"), "Human_IPF_Lung.pkl", True),
    (("human", "breast", "breast cancer tumor"), "Cells_Adult_Breast.pkl", True),
    (("mouse", "whole brain", "healthy"), "Mouse_Whole_Brain.pkl", False),
    (("zebrafish", "fin", "regenerating"), None, False),
]

OWN_PROMPT = ("do cell type annotation for all adata files in /data/GTEx. save in /out. They are all human "
              "healthy cells. Each adata's tissue context can be inferred from its own filename.")
# (conversation, dataset, fields the check must flag as unsupported)
CONTEXT = [
    ([("user", OWN_PROMPT)], dataset("human", "skeletal muscle", "healthy", "GTEx_skeletalmuscle_snRNAseq_atlas.h5ad"), set()),
    ([("user", OWN_PROMPT)], dataset("mouse", "liver", "healthy", "GTEx_skin_snRNAseq_atlas.h5ad"), {"species", "tissue"}),
    ([("user", "Annotate /data/GTEx_heart_snRNAseq_atlas.h5ad and save to /out")],
     dataset("human", "heart", "healthy", "GTEx_heart_snRNAseq_atlas.h5ad"), {"species", "tissue", "health or disease state"}),
    ([("user", "Annotate /data/a.h5ad, PBMC from COVID-19 patients, output to /out.")],
     dataset("human", "PBMC", "COVID-19"), {"species"}),
    ([("user", "Annotate the skin file in /data, it is healthy skin. Save to /out"),
      ("assistant", "What species is skin.h5ad?"), ("user", "human")],
     dataset("human", "skin", "healthy", "skin.h5ad"), set()),
]


async def check_selection() -> int:
    failures = 0
    for context, model, runs_panhumanpy in SELECTION:
        celltypist, panhumanpy, _ = await plan_dataset(dataset(*context))
        ok = celltypist.model == model and (panhumanpy.verdict != "not_suitable") == runs_panhumanpy
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {' | '.join(context)}: CellTypist {celltypist.model or 'skipped'} "
              f"({celltypist.verdict}), panhumanpy {panhumanpy.verdict}")
    return failures


async def check_context() -> int:
    failures = 0
    for conversation, item, expected in CONTEXT:
        issues = await unsupported_context(conversation, [item])
        flagged = {text for text in ("species", "tissue", "health or disease state") if any(f"the {text} is" in i for i in issues)}
        ok = flagged == expected
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {item.name}: flagged {sorted(flagged) or 'nothing'}, expected {sorted(expected) or 'nothing'}")
    return failures


def check_paths() -> int:
    with tempfile.TemporaryDirectory() as folder:
        good = Path(folder, "sample.h5ad")
        good.touch()
        Path(folder, "notes.txt").touch()
        cases = [
            ("complete request", DatasetRequest(input_path=str(good), species="human", tissue="lung",
                                                health_state="healthy", output_dir=f"{folder}/out"), None),
            ("directory as input", DatasetRequest(input_path=folder, species="human", tissue="lung",
                                                  health_state="healthy", output_dir=f"{folder}/out"), "is a directory"),
            ("not an h5ad file", DatasetRequest(input_path=f"{folder}/notes.txt", species="human", tissue="lung",
                                                health_state="healthy", output_dir=f"{folder}/out"), "not an existing .h5ad"),
            ("missing context", DatasetRequest(input_path=str(good), tissue="lung", output_dir=f"{folder}/out"),
             "missing species, health or disease state"),
            ("missing output", DatasetRequest(input_path=str(good), species="human", tissue="lung",
                                              health_state="healthy"), "output directory is missing"),
            ("output is a file", DatasetRequest(input_path=str(good), species="human", tissue="lung",
                                                health_state="healthy", output_dir=str(good)), "not a directory"),
        ]
        failures = 0
        for name, request, expected in cases:
            _, issues = check_requests([request])
            ok = (not issues) if expected is None else any(expected in issue for issue in issues)
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}: {issues or 'no issues'}")
        return failures


# Cluster names in one resolution -> names that must end up merged (kept name first)
MERGE_NAMES = ["T cell", "T lymphocyte", "CD8 T cell", "fibroblast", "Fibroblast", "sebocyte", "sebaceous gland cell",
               "endothelial cell", "lymphatic endothelial cell", "keratinocyte", "basal keratinocyte", "macrophage"]
MERGE_EXPECTED = {("T cell", "T lymphocyte"), ("fibroblast", "Fibroblast"), ("sebocyte", "sebaceous gland cell")}


def check_clustering_helpers() -> int:
    waiting = {"3": {"markers": ["PECAM1", "VWF", "EMCN"]}, "5": {"markers": ["CD3E", "CD247", "THEMIS"]}}
    aligned = [ClusterName(cell_type="endothelial cell", key_markers=["PECAM1", "VWF"]),
               ClusterName(cell_type="T cell", key_markers=["CD3E", "THEMIS", "PTPRC"])]
    cases = [
        ("answers in order are matched by position", {c: n.cell_type for c, n in grounded_names(aligned, waiting).items()}
         == {"3": "endothelial cell", "5": "T cell"}),
        ("only a cluster's own markers are kept", grounded_names(aligned, waiting)["5"].key_markers == ["CD3E", "THEMIS"]),
        ("answers that slipped to the wrong cluster are dropped", grounded_names(aligned[::-1], waiting) == {}),
        ("a wrong number of answers is dropped", grounded_names(aligned[:1], waiting) == {}),
    ]
    for name, ok in cases:
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    return sum(not ok for _, ok in cases)


async def check_merging() -> int:
    names = {str(index): name for index, name in enumerate(MERGE_NAMES)}
    cells = {cluster: 100 - int(cluster) for cluster in names}  # earlier names cover more cells, so they are kept
    merged, notes = await merge_same_types(dataset("human", "skin", "healthy"), names, cells)
    together = {(kept, name) for cluster, name in names.items() if (kept := merged[cluster]) != name}
    ok = together == MERGE_EXPECTED
    print(f"{'ok  ' if ok else 'FAIL'} merged {sorted(together)}; expected {sorted(MERGE_EXPECTED)}")
    for note in notes:
        print(f"       {note}")
    return int(not ok)


# Granular names of one annotation -> names that must share a broad type, and names that must keep their own
GROUP_NAMES = ["basal keratinocyte", "spinous keratinocyte", "granular keratinocyte", "capillary endothelial cell",
               "endothelial cell", "fibroblast", "melanocyte", "T cell", "sebocyte", "adipocyte"]
GROUP_TOGETHER = [("basal keratinocyte", "spinous keratinocyte", "granular keratinocyte"),
                  ("capillary endothelial cell", "endothelial cell")]
GROUP_ALONE = ["fibroblast", "melanocyte", "T cell", "adipocyte"]


async def check_grouping() -> int:
    groups = await broad_types(dataset("human", "skin", "healthy"), GROUP_NAMES) or {name: name for name in GROUP_NAMES}
    together = all(len({groups[name] for name in names}) == 1 for names in GROUP_TOGETHER)
    separate = len({groups[names[0]] for names in GROUP_TOGETHER} | {groups[name] for name in GROUP_ALONE}) == len(GROUP_TOGETHER) + len(GROUP_ALONE)
    alone = all(groups[name] == name for name in GROUP_ALONE)
    ok = together and separate and alone
    print(f"{'ok  ' if ok else 'FAIL'} broad types: {groups}")
    return int(not ok)


# Markers of a T cell cluster, from the GTEx lung data
T_CELL_MARKERS = ["ARHGAP15", "SKAP1", "PARP8", "FYN", "PTPRC", "ANKRD44", "FKBP5", "SYTL3", "THEMIS", "CD247", "ITK"]
# Tests of two cluster names from the GTEx atlas, with the looked-up share of cells expressing each gene in the
# cluster and elsewhere. The heart cluster is fibroblasts that were named Schwann cell; the lung name is right.
# (tissue, name, test, shares, name supported?)
LOOKUPS = [
    ("heart", "Schwann cell",
     NameTest(alternative="cardiac fibroblast", expected=["SOX10", "MPZ", "PLP1", "S100B"],
              alternative_expected=["COL1A1", "COL1A2", "PDGFRA", "ELN"]),
     {"SOX10": [0.002, 0.005], "MPZ": [0.004, 0.008], "PLP1": [0.004, 0.006], "S100B": [0.001, 0.007],
      "COL1A1": [0.244, 0.038], "COL1A2": [0.467, 0.066], "PDGFRA": [0.166, 0.016], "ELN": [0.364, 0.075]}, False),
    ("lung", "alveolar type 2 cell",
     NameTest(alternative="alveolar type 1 cell", expected=["SFTPC", "ABCA3", "SFTPA1", "LAMP3"],
              alternative_expected=["AGER", "PDPN", "CAV1", "RTKN2"]),
     {"SFTPC": [0.849, 0.036], "ABCA3": [0.744, 0.135], "SFTPA1": [0.672, 0.01], "LAMP3": [0.459, 0.012],
      "AGER": [0.01, 0.129], "PDPN": [0.009, 0.029], "CAV1": [0.024, 0.268], "RTKN2": [0.01, 0.204]}, True),
]


async def check_lookup() -> int:
    test = await propose_test(dataset("human", "lung", "healthy"), T_CELL_MARKERS, "T cell")
    ok = test is not None and len(test.expected) >= 3 and len(test.alternative_expected) >= 3
    failures = int(not ok)
    print(f"{'ok  ' if ok else 'FAIL'} a test is proposed for 'T cell': against "
          f"'{test.alternative if test else None}', {test.expected if test else []} vs {test.alternative_expected if test else []}")
    for tissue, name, case, shares, supported in LOOKUPS:
        verdict = await supports_name(dataset("human", tissue, "healthy"), name, case, shares)
        ok = verdict is supported
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} '{name}' over '{case.alternative}': "
              f"{'no answer' if verdict is None else 'supported' if verdict else 'not supported'}; "
              f"expected {'supported' if supported else 'not supported'}")
    return failures


async def main() -> int:
    if not (LLM_API_URL and LLM_API_KEY and DECISION_API_URL and DECISION_API_KEY):
        print("Set both endpoints first: CELLHARNESS_LLM_API_URL, CELLHARNESS_LLM_API_KEY, "
              "CELLHARNESS_DECISION_API_URL and CELLHARNESS_DECISION_API_KEY")
        return 1
    set_tracing_disabled(True)  # checks leave no trace
    set_default_openai_client(AsyncOpenAI(base_url=LLM_API_URL, api_key=LLM_API_KEY), use_for_tracing=False)
    print("== path and field checks (no model)")
    failures = check_paths()
    print("\n== clustering helpers (no model)")
    failures += check_clustering_helpers()
    print("\n== same-cell-type merging (decision model)")
    failures += await check_merging()
    print("\n== grouping into broad cell types (knowledge model)")
    failures += await check_grouping()
    print("\n== names tested against the expression data (knowledge model)")
    failures += await check_lookup()
    print("\n== context supported by the user's messages (decision model)")
    failures += await check_context()
    print("\n== reference selection (decision model)")
    failures += await check_selection()
    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
