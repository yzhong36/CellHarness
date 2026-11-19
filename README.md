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

- Python with `openai-agents`, `openai`, `httpx`, and `pydantic`.
- Apptainer, and container images for CellTypist and panhumanpy.
- An OpenAI-compatible endpoint that serves the generative models and a decision model, one that answers yes/no, choice, and score questions with probabilities.

## Setup

Edit `src/configs.py`: the API URL and key, the model names, and the paths to the container images. The clustering resolution and marker filters are set there too.

## Usage

```bash
module load apptainer   # if Apptainer is provided as a module
cd src
python main.py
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

## Tests

```bash
python tests/live_checks.py
```

These checks call the live endpoint.

## Acknowledgement

This project is sponsored by the Indiana University [Advanced Cyberinfrastructure (ACI) Student Fellows Program](https://ci.iu.edu/ci/aci/aci-student-fellows/index.php), of which the author is a fellow. We thank Research & Academic Technologies, part of University Information Technology Services (UITS) at Indiana University, for their support.

## License

MIT
