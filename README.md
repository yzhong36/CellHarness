# CellHarness

![CellHarness workflow: an orchestration agent takes .h5ad files and their context, runs reference-based and clustering-based annotation in containers, and writes a report](fig/workflow.png)

CellHarness is an agentic workflow for cell type annotation of single-cell data. You describe your `.h5ad` files in a chat, CellHarness proposes a plan, and after you confirm it annotates each dataset with three methods and writes a report.

**NOTE**: If you are a member of the IU community, you can request API keys through the [REALLMS service](https://servicenow.iu.edu/kb?id=kb_article_view&sysparm_article=KB0026671) and use them free of charge on your own datasets (see [models](#models)). You can also use your own OpenAI-compatible LLM endpoint and a decision model endpoint with the same API; then set the models too.

**How it works**:
1. **Input.** An agent finds your files, checks that the species, tissue, and health or disease state are stated, and asks you about anything missing.
2. **Annotation.** Each dataset is annotated by:
   - Reference-based:
      - CellTypist, with the model chosen from its catalog.
      - panhumanpy (Pan-human Azimuth).
   - Clustering-based: Differentially Expressed Genes (DEGs) are identified as marker genes from expression data. Clusters are named from their marker genes by a language model.
3. **Report.** A Markdown report lists what ran, why, the caveats, and the results.

## Requirements

- Python 3.10 or later.
- A container runtime to run the annotation tools: [Docker](https://docs.docker.com/get-docker/) or [Apptainer](https://apptainer.org/docs/admin/main/installation.html). **NOTE**: On a laptop or workstation, Docker is the easier choice. On an HPC cluster, where Docker is usually not allowed, use Apptainer, which is often available as a module (`module load apptainer`).
- API keys for two endpoints, which may be the same one: an OpenAI-compatible LLM endpoint that serves the generative models, and a decision model endpoint whose model returns probabilities for yes/no, choice, and score questions.

## Installation

```bash
pip install git+https://github.com/yzhong36/CellHarness.git
```

or, from a copy of this repository, `pip install .` (`pip install -e .` to work on the code).

## Setup
### Core settings
| Variable | Default | Purpose |
|---|---|---|
| `CELLHARNESS_LLM_API_URL` | required | The LLM endpoint (OpenAI-compatible base URL). |
| `CELLHARNESS_DECISION_API_URL` | required | The decision model endpoint (full URL). |
| `CELLHARNESS_LLM_API_KEY` | required | The LLM API key. |
| `CELLHARNESS_DECISION_API_KEY` | required | The decision model API key. |
| `CELLHARNESS_CONTAINER_RUNTIME` | `apptainer` if installed, else `docker` | Which runtime runs the tools: `apptainer` or `docker`. Set it only if both are installed and you want Docker. |

Set the environment variables in your shell, or add the lines to `~/.bashrc` or `~/.zshrc` to keep them permanently. If one endpoint serves both, the keys are the same.

```bash
export CELLHARNESS_LLM_API_URL=<your LLM endpoint URL>
export CELLHARNESS_DECISION_API_URL=<your decision model endpoint URL>
export CELLHARNESS_LLM_API_KEY=<your LLM endpoint key>
export CELLHARNESS_DECISION_API_KEY=<your decision model endpoint key>
```

### Optional settings
| Variable | Default | Purpose |
|---|---|---|
| `CELLHARNESS_IMAGE_DIR` | `~/.cache/cellharness` | Where Apptainer saves the images it pulls. Not used with Docker. |
| `OPENAI_API_KEY` | not set | Needed only for `cellharness --trace` to enable session tracing via the [OpenAI Traces dashboard](https://platform.openai.com/traces). Without `--trace`, nothing is traced. |

### Models
The default models are served by Indiana University's endpoints through the [REALLMS service](https://servicenow.iu.edu/kb?id=kb_article_view&sysparm_article=KB0026671). To use them, set:

```bash
export CELLHARNESS_LLM_API_URL=https://reallms.rescloud.iu.edu/direct/v1
export CELLHARNESS_DECISION_API_URL=https://reallms.rescloud.iu.edu/direct/v1/systemone
```

With your own endpoints, set each model to one that your endpoint serves, and its reasoning level to one that model accepts, such as `low`, `medium`, or `high`.

| Variable | Default | Purpose |
|---|---|---|
| `CELLHARNESS_ORCHESTRATION_MODEL` | `qwen3.8-27b` | Runs the session with you: finds your files, collects the dataset details, reviews the plan, and starts the annotation. |
| `CELLHARNESS_ORCHESTRATION_REASONING` | `max` | Its reasoning level. |
| `CELLHARNESS_BASE_MODEL` | `qwen3.8-27b` | Explains why each reference was chosen, with caveats. |
| `CELLHARNESS_BASE_REASONING` | `high` | Its reasoning level. |
| `CELLHARNESS_KNOWLEDGE_MODEL` | `glm-5.3-flash` | Names the clusters, checks the names against the data, and groups them into broad cell types. |
| `CELLHARNESS_KNOWLEDGE_REASONING` | `high` | Its reasoning level. |
| `CELLHARNESS_DECISION_MODEL` | `clef` | Picks the references, checks the context you gave, and merges clusters of the same cell type. |

The clustering resolution and the marker filters are set in `src/configs.py`; install with `pip install -e .` to change them.

### Container images
Sanity check that the runtime is installed and working:

```bash
docker info          # if using Docker: fails if Docker is not running
apptainer --version  # if using Apptainer
```

Then download the container images once. [Images](https://hub.docker.com/r/tinywind1997/reference_mapping_tools_single_cells) come from my Docker Hub.

```bash
cellharness pull
```

## Usage

Start a session:

```bash
cellharness
```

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

## Acknowledgement

CellHarness is built on the [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/). This project is sponsored by the Indiana University [Advanced Cyberinfrastructure (ACI) Student Fellows Program](https://ci.iu.edu/ci/aci/aci-student-fellows/index.php), of which the author is a fellow. We thank Research & Academic Technologies, part of University Information Technology Services (UITS) at Indiana University, for their support.

## Citation

If you use CellHarness in your research, please cite:

```bibtex
@misc{zhong2026cellharness,
  author       = {Zhong, Yu},
  title        = {{CellHarness}: AI agentic workflow for cell-type annotation in single-cell genomics},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished = {\url{https://github.com/yzhong36/CellHarness}}
}
```
