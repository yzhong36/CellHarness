from openai import AsyncOpenAI
import asyncio
import codecs
import os
import signal
from pathlib import Path
from typing import List, Optional

from agents import (
    Agent,
    SQLiteSession,
    ModelSettings,
    Runner,
    function_tool,
    set_tracing_disabled,
    set_default_openai_client,
    set_tracing_export_api_key
)
from openai.types.shared import Reasoning

from .configs import LLM_API_URL, LLM_API_KEY, API_TRACE_KEY, ORCHESTRATION_MODEL_NAME, ORCHESTRATION_MODEL_REASONING_LEVEL
from .utils import tool_error_handler

async def _run_command(command: str, timeout_ms: Optional[int], output_limit: dict) -> dict:
    """Run one non-interactive command, retaining partial output on timeout."""
    process = await asyncio.create_subprocess_shell(
        command,
        cwd=Path.cwd(),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    captured = {"stdout": [], "stderr": []}
    truncated = False

    async def capture(stream, name):
        nonlocal truncated
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            chunk = await stream.read(8192)
            text = decoder.decode(chunk, final=not chunk)
            remaining = output_limit["remaining"]
            if remaining is None:
                captured[name].append(text)
            elif remaining:
                captured[name].append(text[:remaining])
            if remaining is not None:
                output_limit["remaining"] -= min(len(text), remaining)
                if len(text) > remaining:
                    truncated = True
            if not chunk:
                break

    readers = [asyncio.create_task(capture(process.stdout, "stdout")),
               asyncio.create_task(capture(process.stderr, "stderr"))]
    timed_out = False
    completed = False
    try:
        await asyncio.wait_for(
            asyncio.gather(process.wait(), *readers),
            timeout_ms / 1000 if timeout_ms else None,
        )
        completed = True
    except asyncio.TimeoutError:
        timed_out = True
    finally:
        # Kill the group on timeout or cancellation, including children of the shell.
        if not completed:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for reader in readers:
            if not reader.done():
                reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
        await process.wait()

    outcome = ({"type": "timeout"} if timed_out else
               {"type": "exit", "exit_code": process.returncode})
    return {"stdout": "".join(captured["stdout"]),
            "stderr": "".join(captured["stderr"]),
            "outcome": outcome, "truncated": truncated}


@function_tool(needs_approval=True, failure_error_function=tool_error_handler)
async def execute_shell(
    commands: List[str],
    timeout_ms: Optional[int] = None,
    max_output_length: Optional[int] = None,
) -> dict:
    """Run shell commands in order on the application server.

    Each command runs in a separate non-interactive shell. Every tool call
    requires approval. timeout_ms applies per command; max_output_length limits
    combined captured output. A missing or zero timeout means no timeout;
    a missing output limit means output is not truncated.
    """
    if not commands or any(not isinstance(c, str) or not c.strip() for c in commands):
        raise ValueError("commands must contain at least one non-empty command")
    if timeout_ms is not None and timeout_ms < 0:
        raise ValueError("timeout_ms must be non-negative")
    if max_output_length is not None and max_output_length < 0:
        raise ValueError("max_output_length must be non-negative")
    output_limit = {"remaining": max_output_length}
    output = []
    for command in commands:
        output.append(await _run_command(command, timeout_ms, output_limit))
    return {"output": output, "max_output_length": max_output_length}


async def run_with_approvals(agent, user_input, approve, *, session=None):
    """Run any top-level agent, using approve(interruption) for each pending call."""
    result = await Runner.run(agent, user_input, session=session)
    while result.interruptions:
        state = result.to_state()
        for interruption in result.interruptions:
            if await approve(interruption):
                state.approve(interruption)
            else:
                state.reject(interruption)
        result = await Runner.run(agent, state, session=session)
    return result


async def prompt_for_approval(interruption):
    """CLI approval UI; applications may supply a different async callback."""
    print(f"\nApproval required: {interruption.name} {interruption.arguments}")
    try:
        answer = await asyncio.to_thread(input, "Approve this tool call? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in {"y", "yes"}

async def main():
    client = AsyncOpenAI(base_url=LLM_API_URL, api_key=LLM_API_KEY)
    set_default_openai_client(client=client, use_for_tracing=False)
    if API_TRACE_KEY:
        set_tracing_export_api_key(API_TRACE_KEY)
    set_tracing_disabled(disabled=not API_TRACE_KEY)

    agent = Agent(
        name="Shell Agent",
        instructions=(
            "You are a shell assistant. "
            "Use the execute_shell tool for shell commands."
        ),
        tools=[execute_shell],
        model=ORCHESTRATION_MODEL_NAME,
        model_settings=ModelSettings(reasoning=Reasoning(effort=ORCHESTRATION_MODEL_REASONING_LEVEL)),
    )

    # Parent agent conversation memory
    session = SQLiteSession("shell_cli_session")

    print("Shell Agent ready. Type 'exit' to quit.")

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
