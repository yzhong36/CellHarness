from openai import AsyncOpenAI
from agents import (
    Agent,
    SQLiteSession,
    ModelSettings,
    set_tracing_disabled,
    set_default_openai_client,
    set_tracing_export_api_key
)
from openai.types.shared import Reasoning
from configs import API_URL, API_KEY, API_TRACE_KEY
import asyncio
from configs import API_URL, API_KEY, API_TRACE_KEY, ORCHESTRATION_MODEL_NAME, ORCHESTRATION_MODEL_REASONING_LEVEL, MAX_CONCURRENT_REQUESTS
from shell import execute_shell, run_with_approvals, prompt_for_approval
from annotation import cell_type_annotation_tool
import httpx

def get_orchestration_agent():
    return Agent(
        name="Cell Type Annotation Agent",
        instructions=(
            "You are an agent that performs cell-type annotation for single-cell omics data. "
            "You will be provided with .h5ad files and a user-supplied biological context. "
            "Use search commands via 'execute_shell' to find "
            "all requested .h5ad files. Pass every discovered file's full path, the "
            "output location, and any user-supplied biological context to "
            "'cell_type_annotation_tool'. Report its result to the user. "
        ),
        tools=[execute_shell, cell_type_annotation_tool],
    model=ORCHESTRATION_MODEL_NAME,
    model_settings=ModelSettings(reasoning=Reasoning(effort=ORCHESTRATION_MODEL_REASONING_LEVEL)),
)

async def main():
    http_client = httpx.AsyncClient(http2=False,
                                    limits=httpx.Limits(max_connections=MAX_CONCURRENT_REQUESTS,
                                                        max_keepalive_connections=MAX_CONCURRENT_REQUESTS,))
    
    client = AsyncOpenAI(base_url=API_URL, api_key=API_KEY, http_client=http_client,)
    set_default_openai_client(client=client, use_for_tracing=True)
    set_tracing_disabled(disabled=False)
    set_tracing_export_api_key(API_TRACE_KEY)

    agent = get_orchestration_agent()

    # Parent agent conversation memory
    session = SQLiteSession("User_session")

    print("General Agent ready. Type 'exit' to quit.")

    while True:
        try:
            user_input = await asyncio.to_thread(input, "\nYou: ")
        except (EOFError, KeyboardInterrupt):
            break

        if user_input.strip().lower() in ("exit", "quit"):
            break

        if not user_input.strip():
            continue

        try:
            result = await run_with_approvals(
                agent, user_input, prompt_for_approval, session=session
            )

            print(f"\nAgent: {result.final_output}")

        except Exception as e:
            print(f"\nError: {e}")

    print("\nSession closed.")

if __name__ == "__main__":
    asyncio.run(main())
