import sys
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI
from agents import (
    trace,
    function_tool,
    Runner,
    set_tracing_disabled,
    set_default_openai_client,
    set_tracing_export_api_key
)
from agents.exceptions import MaxTurnsExceeded
from configs import API_URL, API_KEY, API_TRACE_KEY
import asyncio
from query_context_h5ad_model import get_query_validation_agent, collect_query
from reference_based import get_reference_based_agent
from configs import API_URL, API_KEY, API_TRACE_KEY
from utils import tool_error_handler

@function_tool(failure_error_function=tool_error_handler)
async def cell_type_annotation_tool(request: str):

    ## 1. Query check
    try:
        print("\nRequest:", request, flush=True)
        input_query = await collect_query(get_query_validation_agent(), request)

        if not input_query.is_valid:
            return "Query validation stopped: the query was not completed."
        
        print("\nQuery input:", input_query.query, flush=True)

    except (MaxTurnsExceeded, APIConnectionError, APITimeoutError) as exc:
        return f"Query validation failed: {type(exc).__name__}"

    # 2. Reference-based annotation
    try:
        dataset_count = len(input_query.query.input_path)

        print(f"\nStarting reference-based annotation for {dataset_count} dataset(s)...", flush=True)

        referenece_based_result = await Runner.run(
            starting_agent=get_reference_based_agent(),
            input=(f"Annotate all {dataset_count} datasets."
                    f"for each index from 0 to {dataset_count - 1}."),
            context=input_query.query,
        )
        return f"Reference-based agent final output: {referenece_based_result.final_output}"

    except (MaxTurnsExceeded, APIConnectionError, APITimeoutError) as exc:
        return f"Reference-based annotation failed: {type(exc).__name__}"


async def main():

    client = AsyncOpenAI(
    base_url=API_URL,
    api_key=API_KEY,
    )

    set_default_openai_client(client=client, use_for_tracing=False)
    set_tracing_disabled(disabled=True)
    set_tracing_export_api_key(API_TRACE_KEY)

    prompt = "Provide the context and input/output paths for the automated cell-type annotation task:\n"
    
    with trace("Cell type annotation agent"):

        ## 1. Query check
        try:
            input_query = await collect_query(get_query_validation_agent(), input(prompt))
            print("Query input:", input_query)
            if not input_query.is_valid:
                print("Annotation stopped: the query was not completed.", file=sys.stderr)
                return 1

        except (MaxTurnsExceeded, APIConnectionError, APITimeoutError) as exc:
            print(f"Query validation failed: {type(exc).__name__}", file=sys.stderr)
            return 1

        # 2. Reference-based annotation
        try:
            dataset_count = len(input_query.query.input_path)
            referenece_based_result = await Runner.run(
                starting_agent=get_reference_based_agent(),
                input=(f"Annotate all {dataset_count} datasets."
                        f"for each index from 0 to {dataset_count - 1}."),
                context=input_query.query,
            )
            print("Reference-based agent final output:", referenece_based_result.final_output)

        except (MaxTurnsExceeded, APIConnectionError, APITimeoutError) as exc:
            print(f"Reference-based annotation failed: {type(exc).__name__}", file=sys.stderr)
            return 1
        
    return 0

if __name__ == "__main__":
    asyncio.run(main())
