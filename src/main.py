import asyncio
import uuid

import httpx
from agents import (
    Runner,
    SQLiteSession,
    set_default_openai_client,
    set_tracing_disabled,
    set_tracing_export_api_key,
    trace,
)
from agents.exceptions import AgentsException
from openai import APIError, AsyncOpenAI

from annotation import annotate
from configs import API_KEY, API_TRACE_KEY, API_URL, MAX_CONCURRENT_REQUESTS, MAX_INTAKE_TURNS
from intake import IntakeState, describe_query, get_intake_agent


async def ask(prompt: str) -> str | None:
    """Read one line from the user; None when input is closed."""
    try:
        return (await asyncio.to_thread(input, prompt)).strip()
    except (EOFError, KeyboardInterrupt):
        return None


async def main():
    http_client = httpx.AsyncClient(http2=False,
                                    limits=httpx.Limits(max_connections=MAX_CONCURRENT_REQUESTS,
                                                        max_keepalive_connections=MAX_CONCURRENT_REQUESTS,))

    client = AsyncOpenAI(base_url=API_URL, api_key=API_KEY, http_client=http_client,)
    set_default_openai_client(client=client, use_for_tracing=True)
    set_tracing_disabled(disabled=False)
    set_tracing_export_api_key(API_TRACE_KEY)

    agent = get_intake_agent()
    state = IntakeState()
    session = SQLiteSession(f"intake_{uuid.uuid4().hex}")

    print("CellHarness ready. Describe the .h5ad files to annotate, their species, tissue, "
          "health or disease state, and where to save results. Type 'exit' to quit.")

    # One trace for the whole session: every intake turn, decision, container run and
    # rationale appears under it.
    with trace("CellHarness session"):
        await chat(agent, state, session)
    print("\nSession closed.")


async def chat(agent, state, session):
    pending = None  # a change the user typed at the confirmation prompt
    while True:
        user_input, pending = pending or await ask("\nYou: "), None
        if user_input is None or user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        state.transcript.append(("user", user_input))
        try:
            result = await Runner.run(agent, user_input, session=session, context=state, max_turns=MAX_INTAKE_TURNS)
        except (AgentsException, APIError) as exc:
            print(f"\nError: {type(exc).__name__}: {exc}")
            continue

        if state.ready and state.plan is None:
            # The agent asked to start while its latest request was being rejected: nothing to start.
            state.ready = False
            reply = "That request was not valid, so there is no plan to start. Please tell me what to change."
        elif not state.ready:
            reply = str(result.final_output)  # no plan to start yet: the agent's question to the user
        else:
            reply = None
        if reply is not None:
            state.transcript.append(("assistant", reply))
            print(f"\nAgent: {reply}")
            continue

        state.ready = False
        query, plan = state.query, state.plan
        print(f"\n{describe_query(query, plan)}")
        answer = await ask("Start annotation? [y/N, or type what to change] ")
        if answer is None or answer.lower() not in ("y", "yes"):
            state.transcript.append(("assistant", "The plan was shown to the user, who did not confirm it; nothing was run."))
            if answer and answer.lower() not in ("n", "no"):
                pending = answer  # treat anything else as the user's next message
            else:
                print("\nNot started. Tell me what to change.")
            continue

        try:
            _, report, report_files = await annotate(query, plan)
        except Exception as exc:  # keep the session alive; tool failures are already inside the report
            print(f"\nAnnotation stopped: {type(exc).__name__}: {exc}")
            continue
        print(f"\n{report}")
        for path in report_files:
            print(f"Report saved: {path}")

        # Each annotation request starts from a clean conversation.
        state = IntakeState()
        session = SQLiteSession(f"intake_{uuid.uuid4().hex}")


if __name__ == "__main__":
    asyncio.run(main())
