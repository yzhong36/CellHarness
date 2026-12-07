# CellHarness

An agentic workflow for cell type annotation of single-cell data. You describe your `.h5ad` files in a chat, CellHarness proposes a plan, and after you confirm it annotates each dataset with three methods and writes a report.

## How it works

1. **Intake.** An agent finds your files, checks that the species, tissue, and health or disease state are stated, and asks you about anything missing.
2. **Plan.** A decision model picks the reference that fits each dataset, or skips a method when nothing fits. You see the plan and confirm it before anything runs.
3. **Annotation.** Each dataset is annotated by:
   - **CellTypist**, with the model chosen from its catalog.
   - **panhumanpy** (Pan-human Azimuth).
   - **Clustering-based naming**: clusters are named from their marker genes by a language model. Each name is then tested against the data: the model names the cell type most easily mistaken for it and the genes that tell the two apart, then reads how many cells express those genes in the cluster and outside it, and keeps the name or takes the other one. Names of the same cell type are merged; these are the granular cell types, and they are grouped into broad cell types.
4. **Report.** A Markdown report lists what ran, why, the caveats, and the results.

## Requirements

- Python 3.10 or later.
- [Docker](https://docs.docker.com/get-docker/) or [Apptainer](https://apptainer.org/docs/admin/main/installation.html), to run the annotation tools. Their images ([tinywind1997/reference_mapping_tools_single_cells](https://hub.docker.com/r/tinywind1997/reference_mapping_tools_single_cells)) come from Docker Hub, about 1.3 GB in all.
- API keys for two endpoints, which may be the same one: an OpenAI-compatible LLM endpoint that serves the generative models, and a decision model endpoint, whose model answers yes/no, choice, and score questions with probabilities. The default endpoints and models are those of Indiana University (`reallms.rescloud.iu.edu`).

## Installation

```bash
pip install git+https://github.com/yzhong36/CellHarness.git
```

or, from a copy of this repository, `pip install .` (`pip install -e .` to work on the code).

## Setup

Set the two API keys in your shell, and add the lines to `~/.bashrc` or `~/.zshrc` to keep them. If one endpoint serves both, the keys are the same.

```bash
export CELLHARNESS_LLM_API_KEY=<your LLM endpoint key>
export CELLHARNESS_DECISION_API_KEY=<your decision model endpoint key>
```

Then download the container images once:

```bash
module load apptainer   # if Apptainer is provided as a module
cellharness pull
```

With Apptainer, the images are saved as two `.sif` files, 1.3 GB, in `~/.cache/cellharness` (or `CELLHARNESS_IMAGE_DIR`, below), and nothing else is kept. While it pulls, Apptainer unpacks each image into a temporary folder, `/tmp` unless `APPTAINER_TMPDIR` says otherwise, which needs about 5 GB. Keep that folder on a local disk: on a shared network file system, unpacking the tens of thousands of small files makes the pull many times slower. The `.sif` files themselves can be on a shared folder. With Docker, the images go into Docker's own image store. If you skip this step, the images are pulled when the first annotation needs them.

Optional settings, also environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `CELLHARNESS_LLM_API_URL` | `https://reallms.rescloud.iu.edu/direct/v1` | The LLM endpoint (OpenAI-compatible base URL). |
| `CELLHARNESS_DECISION_API_URL` | `https://reallms.rescloud.iu.edu/direct/v1/systemone` | The decision model endpoint (full URL). |
| `CELLHARNESS_CONTAINER_RUNTIME` | `apptainer` if installed, else `docker` | Which runtime runs the tools. |
| `CELLHARNESS_CELLTYPIST_IMAGE` | `tinywind1997/reference_mapping_tools_single_cells:celltypist-1.7.1` | The CellTypist image; for Apptainer, also a `.sif` file. |
| `CELLHARNESS_PANHUMANPY_IMAGE` | `tinywind1997/reference_mapping_tools_single_cells:panhumanpy-1.0.0` | The panhumanpy image; for Apptainer, also a `.sif` file. |
| `CELLHARNESS_IMAGE_DIR` | `~/.cache/cellharness` | Where Apptainer saves the images it pulls. |
| `OPENAI_API_KEY` | not set | Needed only for `cellharness --trace`. |

On a cluster whose compute nodes have no internet access, run `cellharness pull` on a login node; the images are then found from any node that shares the folder. CellTypist still downloads its models at run time, so the containers need internet access.

The model names, the clustering resolution, and the marker filters are set in `src/configs.py`; install with `pip install -e .` to change them.

## Usage

```bash
module load apptainer   # if Apptainer is provided as a module
cellharness
```

Add `--trace` to send a trace of the session to the [OpenAI Traces dashboard](https://platform.openai.com/traces), using `OPENAI_API_KEY`; without it, nothing is traced.

Then describe the request on one line, for example:

```
Annotate all h5ad files in /data/my_project and save the results in /data/my_project/annotated. They are healthy human lung.
```

Inputs are `.h5ad` files with gene symbols as variable names, either raw counts or log-normalized.

## Output

For each dataset, in the output directory:

- `<name>_celltypist.h5ad`, `<name>_panhumanpy.h5ad`, and `<name>_clustering.h5ad`, the annotated data from each method.
- `umap_<name>_<method>.png`, a UMAP coloured by the labels.
- `cellharness_report_<time>.md`, the report.

## Tests

With the package installed (`pip install -e .`) and both API keys set:

```bash
python tests/live_checks.py
```

These checks call the live endpoint.

## Acknowledgement

This project is sponsored by the Indiana University [Advanced Cyberinfrastructure (ACI) Student Fellows Program](https://ci.iu.edu/ci/aci/aci-student-fellows/index.php), of which the author is a fellow. We thank Research & Academic Technologies, part of University Information Technology Services (UITS) at Indiana University, for their support.

## License

MIT
