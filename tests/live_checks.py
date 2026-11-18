"""Checks against the live models. Run: python tests/live_checks.py

These call the real endpoint, so results can shift when a model or the
CellTypist catalog changes. A failure means: look at the case, not necessarily a bug.
"""

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agents import set_default_openai_client, set_tracing_disabled  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from configs import API_KEY, API_URL  # noqa: E402

from intake import DatasetRequest, check_requests, unsupported_context  # noqa: E402
from query_context_types import Dataset  # noqa: E402
from annotation import plan_dataset  # noqa: E402
from clustering_based import ClusterName, grounded_names, merge_same_types, name_support, pick_levels  # noqa: E402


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
        ("broad is least granular, granular is most", pick_levels({"0.2": 1.1, "0.4": 1.9, "1.0": 1.5}) == {"broad": "0.2", "granular": "0.4"}),
        ("ties go to the lower and higher resolution", pick_levels({"0.2": 2.0, "0.6": 2.0}) == {"broad": "0.2", "granular": "0.6"}),
    ]
    for name, ok in cases:
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    return sum(not ok for _, ok in cases)


async def check_merging() -> int:
    names = {str(index): name for index, name in enumerate(MERGE_NAMES)}
    cells = {cluster: 100 - int(cluster) for cluster in names}  # earlier names cover more cells, so they are kept
    merged, notes = await merge_same_types(dataset("human", "skin", "healthy"), names, cells, {})
    together = {(kept, name) for cluster, name in names.items() if (kept := merged[cluster]) != name}
    ok = together == MERGE_EXPECTED
    print(f"{'ok  ' if ok else 'FAIL'} merged {sorted(together)}; expected {sorted(MERGE_EXPECTED)}")
    for note in notes:
        print(f"       {note}")
    return int(not ok)


# Markers of a T cell cluster and of a ciliated cell cluster, from the GTEx lung data
T_CELL_MARKERS = ["ARHGAP15", "SKAP1", "PARP8", "FYN", "PTPRC", "ANKRD44", "FKBP5", "SYTL3", "THEMIS", "CD247", "ITK"]
CILIATED_MARKERS = ["C4orf22", "AGBL4", "DNAH12", "LRRIQ1", "HYDIN", "TMEM232", "CDHR3", "STK33", "CFAP54", "DNAH7"]
# Markers of a fibroblast cluster from the GTEx lung data, and of a sweat gland cluster from the GTEx skin
# data: clusters without the textbook markers, where a correct name is easy to doubt
FIBROBLAST_MARKERS = ["SLIT2", "PRKG1", "LAMA2", "LSAMP", "RBMS3", "ARHGAP6", "ROBO2", "CACNA1C", "PLEKHH2", "RORA",
                      "SLIT3", "A2M", "USP53", "CACNB2", "CCBE1", "SVEP1", "SH3D19", "SCN7A", "MACF1", "ITGA8"]
SWEAT_GLAND_MARKERS = ["DCD", "SCGB2A2", "ESRRG", "ERBB4", "SLC12A2", "PDE4D", "SCGB1D2", "AZGP1", "TRPS1", "ALCAM",
                       "TTC6", "XBP1", "SERHL2", "SHANK2", "STK39", "PIP"]
# (tissue, markers, name, supported?)
REVIEW = [("lung", T_CELL_MARKERS, "T cell", True), ("lung", T_CELL_MARKERS, "lymphatic endothelial cell", False),
          ("lung", CILIATED_MARKERS, "ciliated cell", True), ("lung", CILIATED_MARKERS, "T cell", False),
          ("lung", FIBROBLAST_MARKERS, "fibroblast", True), ("lung", FIBROBLAST_MARKERS, "smooth muscle cell", False),
          ("skin", SWEAT_GLAND_MARKERS, "eccrine sweat gland cell", True),
          ("skin", SWEAT_GLAND_MARKERS, "sebaceous gland cell", False)]


async def check_review() -> int:
    failures = 0
    for tissue, markers, name, supported in REVIEW:
        value, _ = await name_support(dataset("human", tissue, "healthy"), markers, name)
        ok = (value >= 0.5) == supported
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} support {value:.2f} for '{name}' given {markers[4]}, {markers[8]}, ...; "
              f"expected {'supported' if supported else 'not supported'}")
    return failures


async def main() -> int:
    set_tracing_disabled(True)  # checks leave no trace
    set_default_openai_client(AsyncOpenAI(base_url=API_URL, api_key=API_KEY), use_for_tracing=False)
    print("== path and field checks (no model)")
    failures = check_paths()
    print("\n== clustering helpers (no model)")
    failures += check_clustering_helpers()
    print("\n== same-cell-type merging (decision model)")
    failures += await check_merging()
    print("\n== review of cluster names (knowledge model and decision model)")
    failures += await check_review()
    print("\n== context supported by the user's messages (decision model)")
    failures += await check_context()
    print("\n== reference selection (decision model)")
    failures += await check_selection()
    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
