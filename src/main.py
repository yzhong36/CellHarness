import argparse
import asyncio
import shutil
import sys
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

from . import __version__
from .annotation import annotate
from .configs import (
    API_TRACE_KEY, CELLTYPIST_IMAGE_NAME, CONTAINER_RUNTIME, DECISION_API_KEY, DECISION_API_URL, LLM_API_KEY,
    LLM_API_URL, MAX_CONCURRENT_REQUESTS, MAX_INTAKE_TURNS, PANHUMANPY_IMAGE_NAME,
)
from .container import pull_image
from .intake import IntakeState, describe_query, get_intake_agent


async def ask(prompt: str) -> str | None:
    """Read one line from the user; None when input is closed."""
    try:
        return (await asyncio.to_thread(input, prompt)).strip()
    except (EOFError, KeyboardInterrupt):
        return None


async def main(tracing: bool = False):
    http_client = httpx.AsyncClient(http2=False,
                                    limits=httpx.Limits(max_connections=MAX_CONCURRENT_REQUESTS,
                                                        max_keepalive_connections=MAX_CONCURRENT_REQUESTS,))

    client = AsyncOpenAI(base_url=LLM_API_URL, api_key=LLM_API_KEY, http_client=http_client,)
    # Traces go to the OpenAI dashboard only with --trace, and with the OpenAI key, never the LLM endpoint's key.
    set_default_openai_client(client=client, use_for_tracing=False)
    if tracing:
        set_tracing_export_api_key(API_TRACE_KEY)
    set_tracing_disabled(disabled=not tracing)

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


def setup_problems(session: bool = True, tracing: bool = False) -> list[str]:
    """What must be fixed first: the API keys (for a session only) and a container runtime."""
    problems = []
    if session and not LLM_API_URL:
        problems.append("No URL for the LLM endpoint. Set it with: export CELLHARNESS_LLM_API_URL=<endpoint URL>")
    if session and not LLM_API_KEY:
        problems.append("No API key for the LLM endpoint. Set it with: export CELLHARNESS_LLM_API_KEY=<your key>")
    if session and not DECISION_API_URL:
        problems.append("No URL for the decision model endpoint. "
                        "Set it with: export CELLHARNESS_DECISION_API_URL=<endpoint URL>")
    if session and not DECISION_API_KEY:
        problems.append("No API key for the decision model endpoint. "
                        "Set it with: export CELLHARNESS_DECISION_API_KEY=<your key>")
    if session and tracing and not API_TRACE_KEY:
        problems.append("--trace needs an OpenAI API key. Set it with: export OPENAI_API_KEY=<your key>")
    if not CONTAINER_RUNTIME:
        problems.append("Neither Apptainer nor Docker was found. Install one of them (on a cluster, "
                        "`module load apptainer` may provide Apptainer).")
    elif CONTAINER_RUNTIME not in ("apptainer", "docker"):
        problems.append(f"CELLHARNESS_CONTAINER_RUNTIME is '{CONTAINER_RUNTIME}'; use 'apptainer' or 'docker'.")
    elif not shutil.which(CONTAINER_RUNTIME):
        problems.append(f"{CONTAINER_RUNTIME} is not on PATH.")
    elif CONTAINER_RUNTIME == "docker":
        try:
            import docker
            docker.from_env().ping()
        except Exception as exc:
            problems.append(f"Docker is installed but not reachable; is it running? ({type(exc).__name__}: {exc})")
    return problems


def pull() -> None:
    """`cellharness pull`: get the container images once, so that no annotation has to wait for them."""
    for tool, image in (("CellTypist", CELLTYPIST_IMAGE_NAME), ("panhumanpy", PANHUMANPY_IMAGE_NAME)):
        try:
            where = pull_image(CONTAINER_RUNTIME, image)
        except Exception as exc:
            print(f"{tool} image could not be pulled: {exc}", file=sys.stderr)
            sys.exit(1)
        print(f"{tool} image ready: {where}")


def run() -> None:
    """The `cellharness` command."""
    parser = argparse.ArgumentParser(
        prog="cellharness",
        description="Agentic cell type annotation of .h5ad files. Without a command, starts a chat: describe "
                    "your files, confirm the plan, and the results and a report are written to your output folder.",
    )
    parser.add_argument("command", nargs="?", choices=["pull"],
                        help="pull: download the container images (about 1.3 GB) once, before the first annotation")
    parser.add_argument("--trace", action="store_true",
                        help="send a trace of the session to the OpenAI Traces dashboard (needs OPENAI_API_KEY)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args()
    session = args.command is None
    problems = setup_problems(session, args.trace)
    if problems:
        print("CellHarness cannot start:\n" + "\n".join(f"- {problem}" for problem in problems), file=sys.stderr)
        sys.exit(1)
    if session:
        asyncio.run(main(args.trace))
    else:
        pull()


if __name__ == "__main__":
    run()
