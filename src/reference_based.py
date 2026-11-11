from openai import AsyncOpenAI
from pydantic import BaseModel
from agents import (
    Agent,
    function_tool,
    ModelSettings,
    RunContextWrapper,
    Runner,
    trace,
    set_tracing_disabled,
    set_default_openai_client,
    set_tracing_export_api_key
)
from openai.types.shared import Reasoning
import json
import subprocess
from configs import API_URL, API_KEY, API_TRACE_KEY, BASE_MODEL_NAME, BASE_MODEL_REASONING_LEVEL, ORCHESTRATION_MODEL_NAME, ORCHESTRATION_MODEL_REASONING_LEVEL, CELLTYPIST_IMAGE_NAME, PANHUMANPY_IMAGE_NAME, CONTAINER_RUNTIME
import asyncio
from container import run_container
import textwrap
from pathlib import Path
from query_context_types import QueryFormat
from utils import tool_error_handler

class SuitableForCellTypist(BaseModel):
    reasoning: str
    is_suitable: bool
    model_name: str | None = None

class SuitableForPanhumanpy(BaseModel):
    reasoning: str
    is_suitable: bool

def fetch_celltypist_model() -> dict[str, str]:
    """Fetch the available CellTypist model catalog."""
    raw = subprocess.check_output(
        ["curl", "-fsSL", "https://celltypist.cog.sanger.ac.uk/models/models.json"],
        text=True
    )
    data = json.loads(raw)
    return {model["filename"]: model["details"] for model in data["models"]}
def get_celltypist_input_guardrail_agent():
    agent = Agent(
        name="Input guardrail check for CellTypist",
        instructions="""Check if the context of user's adata object is suitable to use CellTypist for cell type annotation.
        CellTypist is only suited when user's context matches at least one of pre-trained cellTypist models.
        Requirements: 1. Same species. 2. Similar tissue. 3. Similar non-disease or disease state.
        If suitable, find the most matching model name that end with '*.pkl'.
        Be scientifically accurate.""",
        output_type=SuitableForCellTypist,
        model=BASE_MODEL_NAME,
        model_settings=ModelSettings(
        reasoning=Reasoning(effort=BASE_MODEL_REASONING_LEVEL),
    ),
    )
    return agent

def get_panhumanpy_input_guardrail_agent():
    agent = Agent(
        name="Input guardrail check for Panhumanpy",
        instructions="""Check if the context of user's adata object is suitable to use Panhumanpy (Azimuth) for cell type annotation.
        Panhumanpy (Azimuth) is suited for broad cell-type annotation and biological interpretation of healthy human tissues (human only).
        It can also meaningfully interpret many non-cancer disease datasets using healthy reference atlases.
        However, its applicability is limited for developmental stages, disease-specific cell states, and especially cancer.
        Be scientifically accurate.""",
        output_type=SuitableForPanhumanpy,
        model=BASE_MODEL_NAME,
        model_settings=ModelSettings(
        reasoning=Reasoning(effort=BASE_MODEL_REASONING_LEVEL),
    ),
    )
    return agent

@function_tool(failure_error_function=tool_error_handler)
async def celltypist_tool(wrapper: RunContextWrapper[QueryFormat], index: int) -> str:
    """Run CellTypist for the dataset at the given index."""
    query = wrapper.context
    if index < 0 or index >= len(query.input_path):
        return f"Invalid dataset index: {index}"

    input_path = Path(query.input_path[index]).resolve()
    output_dir = Path(query.output_path[index]).resolve()
    catalog = await asyncio.to_thread(fetch_celltypist_model)
    decision_run = await Runner.run(
        starting_agent=get_celltypist_input_guardrail_agent(),
        input=(
            f"Dataset context:\n{query.context[index]}\n\n"
            f"Available CellTypist models:\n{json.dumps(catalog)}"
        ),
    )
    decision = decision_run.final_output_as(SuitableForCellTypist)
    if not decision.is_suitable:
        return f"Dataset {index}: CellTypist is not suitable. {decision.reasoning}"

    model_name = decision.model_name
    if model_name not in catalog:
        raise ValueError(f"Invalid CellTypist model: {model_name!r}")
    output_name = f"{input_path.stem}_celltypist.h5ad"
    container_input = f"/input/{input_path.name}"
    container_output = f"/output/{output_name}"
    code = textwrap.dedent(f"""
        import scanpy as sc
        import celltypist
        from celltypist import models

        adata = sc.read_h5ad({container_input!r})
        models.download_models(model={model_name!r})
        model = models.Model.load(model={model_name!r})
        predictions = celltypist.annotate(adata, model=model, majority_voting=True)

        final_adata = predictions.to_adata(insert_conf_by='majority_voting')

        if 'X_umap' in final_adata.obsm:
            sc.settings.figdir = '/output/'
            sc.pl.umap(final_adata, color = ['majority_voting', 'conf_score'], ncols = 1,
                       save = '_'{output_name!r}.replace('.h5ad', '.png'), show=False)
        final_adata.write_h5ad({container_output!r})
    """)
    output_path = await run_container(
        CONTAINER_RUNTIME, input_path, output_dir, CELLTYPIST_IMAGE_NAME, output_name, code,
    )

    return (
        f"Dataset {index} annotated with {model_name}.\n"
        f"Output: {output_path}\nModel selection: {decision.reasoning}"
    )


@function_tool(failure_error_function=tool_error_handler)
async def panhumanpy_tool(wrapper: RunContextWrapper[QueryFormat], index: int) -> str:
    """Run Panhumanpy for the dataset at the given index."""
    query = wrapper.context
    if index < 0 or index >= len(query.input_path):
        return f"Invalid dataset index: {index}"

    input_path = Path(query.input_path[index]).resolve()
    output_dir = Path(query.output_path[index]).resolve()
    decision_run = await Runner.run(
        starting_agent=get_panhumanpy_input_guardrail_agent(),
        input=f"Dataset context:\n{query.context[index]}",
    )
    decision = decision_run.final_output_as(SuitableForPanhumanpy)
    if not decision.is_suitable:
        return f"Dataset {index}: Panhumanpy is not suitable. {decision.reasoning}"

    output_name = f"{input_path.stem}_panhumanpy.h5ad"
    container_input = f"/input/{input_path.name}"
    container_output = f"/output/{output_name}"
    code = textwrap.dedent(f"""
        import anndata as ad
        import panhumanpy as ph

        adata = ad.read_h5ad({container_input!r})
        azimuth = ph.AzimuthNN(adata) 
        azimuth.azimuth_embed()
        umap = azimuth.azimuth_umap()
        obj_annotated = azimuth.pack_adata()
        obj_annotated.obsm['X_umap'] = umap
        obj_annotated.write_h5ad({container_output!r})
    """)
    output_path = await run_container(
        CONTAINER_RUNTIME, input_path, output_dir, PANHUMANPY_IMAGE_NAME, output_name, code,
    )

    output_plot_name = f"umap_{input_path.stem}_panhumanpy.png"
    container_plot_input = f"/output/{output_name}"
    code_plot = textwrap.dedent(f"""
        import scanpy as sc
        sc.settings.figdir = '/output/'

        adata = sc.read_h5ad({container_plot_input!r})
        sc.pl.umap(adata, color=['final_level_labels', 'final_level_confidence'], ncols=1,
                   save = '_'{output_name!r}.replace('.h5ad', '.png'), show=False)
    """)
    await run_container(
        CONTAINER_RUNTIME, input_path, output_dir, CELLTYPIST_IMAGE_NAME, output_plot_name, code_plot,
    )

    return (
        f"Dataset {index} annotated with Panhumanpy.\n"
        f"Output: {output_path}\nModel selection: {decision.reasoning}"
    )

def get_reference_based_agent():
    return Agent[QueryFormat](
        name="Reference-based agent",
        instructions=(
            "You coordinate reference-based cell-type annotation in single-cell genomics. "
            "Use both celltypist_tool and panhumanpy_tool for each dataset index in the request. "
            "Report the result for each dataset."
        ),
        tools=[celltypist_tool, panhumanpy_tool],
        model=ORCHESTRATION_MODEL_NAME,
        model_settings=ModelSettings(
            reasoning=Reasoning(effort=ORCHESTRATION_MODEL_REASONING_LEVEL)
        ),
    )

async def main():

    client = AsyncOpenAI(
    base_url=API_URL,
    api_key=API_KEY,
    )

    set_default_openai_client(client=client, use_for_tracing=False)
    set_tracing_disabled(disabled=True)
    set_tracing_export_api_key(API_TRACE_KEY)

    # user_context = QueryFormat(
    #     input_path=["/N/project/SpatialML/LLM/CellHarness_datasets/scRNA_seq/GTEx_v9/GTEx_8_tissues_snRNAseq_atlas_071421.public_obs.h5ad",
    #                 "/N/project/SpatialML/LLM/CellHarness_datasets/scRNA_seq/GTEx_v9/GTEx_8_tissues_snRNAseq_immune_atlas_071421.public_obs.h5ad"],
    #     context=["human brain healthy cell types", "human blood immune healthy cells"],
    #     output_path=["/N/project/SpatialML/LLM/run/test", "/N/project/SpatialML/LLM/run/test"]
    # )
    user_context = QueryFormat(
            input_path=["/N/project/SpatialML/LLM/CellHarness_datasets/scRNA_seq/GTEx_v9/GTEx_8_tissues_snRNAseq_atlas_071421.public_obs.h5ad"],
            context=["human brain healthy cell types"],
            output_path=["/N/project/SpatialML/LLM/run/test"]
        )

    with trace("Reference-based agent run"):

        dataset_count = len(user_context.input_path)
        result = await Runner.run(
            starting_agent=get_reference_based_agent(),
            input=(f"Annotate all {dataset_count} datasets."
                   f"for each index from 0 to {dataset_count - 1}."),
            context=user_context,
        )
        print("Reference-based agent final output:", result.final_output)

        # usage = result.context_wrapper.usage

        # print("Requests:", usage.requests)
        # print("Input tokens:", usage.input_tokens)
        # print("Output reasoning tokens:", usage.output_tokens_details.reasoning_tokens)
        # print("Output tokens:", usage.output_tokens)
        # print("Total tokens:", usage.total_tokens)


if __name__ == "__main__":
    asyncio.run(main())
