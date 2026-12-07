"""Intake: turn a conversation with the user into a confirmed annotation plan.

The agent finds files and proposes the request. Code checks paths and required
fields, and the decision model checks that every piece of biological context
is supported by what the user wrote. A valid request comes back to the agent
as a plan (which reference each tool would use for each dataset), and the
agent decides whether to start or to ask the user for a detail that would
settle an uncertain choice.
"""

import asyncio
import fnmatch
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from agents import Agent, FunctionToolResult, ModelSettings, RunContextWrapper, function_tool
from agents.agent import ToolsToFinalOutputResult
from openai.types.shared import Reasoning
from pydantic import BaseModel

from .configs import (
    CONTEXT_SUPPORT_THRESHOLD,
    MAX_LISTED_FILES,
    ORCHESTRATION_MODEL_NAME,
    ORCHESTRATION_MODEL_REASONING_LEVEL,
)
from .annotation import expected_outputs, plan_dataset
from .decision import decide, noul
from .query_context_types import Dataset, Query
from .reference_based import Selection
from .utils import tool_error_handler

CONTEXT_FIELDS = {"species": "species", "tissue": "tissue", "health_state": "health or disease state"}


@dataclass
class IntakeState:
    """Shared between the chat loop and the intake tools."""
    transcript: list[tuple[str, str]] = field(default_factory=list)  # (role, text)
    query: Query | None = None  # the latest valid request
    plan: list[list[Selection]] | None = None  # per dataset, one selection per tool
    ready: bool = False  # the agent asked to start; the user still has to confirm


class DatasetRequest(BaseModel):
    """One input file as proposed by the agent; empty fields are reported back as missing."""
    input_path: str
    species: str | None = None
    tissue: str | None = None
    health_state: str | None = None
    notes: str | None = None
    output_dir: str | None = None


# ------------------------------------------------------------- file search

def _find(directory: Path, pattern: str, max_depth: int) -> list[Path]:
    found = []
    for root, folders, names in os.walk(directory):
        if len(Path(root).relative_to(directory).parts) >= max_depth:
            folders[:] = []
        found.extend(Path(root, name) for name in names if fnmatch.fnmatch(name.lower(), pattern.lower()))
    return sorted(found)


@function_tool(failure_error_function=tool_error_handler)
async def list_files(directory: str, pattern: str | None = None, max_depth: int | None = None) -> str:
    """Find files under a directory. Read-only.

    Args:
        directory: Directory to search.
        pattern: File name pattern, such as '*.h5ad' or '*lung*.h5ad'. Defaults to '*.h5ad'.
        max_depth: How many folder levels below the directory to search. Defaults to 3.
    """
    base = Path(directory).expanduser()
    if not base.is_dir():
        return f"Not a directory: {base}"
    files = await asyncio.to_thread(_find, base.resolve(), pattern or "*.h5ad", 3 if max_depth is None else max_depth)
    if not files:
        return f"No files matching {pattern or '*.h5ad'} under {base}"
    lines = []
    for path in files[:MAX_LISTED_FILES]:
        try:
            stat = path.stat()
        except OSError:  # a broken link or a file that vanished: not something to annotate
            continue
        modified = time.strftime("%Y-%m-%d", time.localtime(stat.st_mtime))
        lines.append(f"{path}\t{stat.st_size / 1e6:.0f} MB\tmodified {modified}")
    if len(files) > MAX_LISTED_FILES:
        lines.append(f"... {len(files) - MAX_LISTED_FILES} more not shown; narrow the pattern or directory")
    return "\n".join(lines)


# -------------------------------------------------------------- validation

def _filled(value: str | None) -> bool:
    return bool(value and value.strip())


def _check_output_dir(name: str) -> tuple[str | None, str | None]:
    """Resolved output directory, or the reason it cannot be used."""
    try:
        path = Path(name).expanduser().resolve()
        if path.exists() and not path.is_dir():
            return None, f"output path is not a directory: {path}"
        parent = path
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if not parent.is_dir():
            return None, f"output path has a non-directory parent: {parent}"
        return str(path), None
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"cannot inspect output path {name}: {exc}"


def check_requests(requests: list[DatasetRequest]) -> tuple[list[Dataset], list[str]]:
    """Check paths and required fields. Returns the complete datasets and every issue found."""
    datasets, issues = [], []
    if not requests:
        issues.append("no input file was given")
    for item in requests:
        source = Path(item.input_path.strip()).expanduser() if _filled(item.input_path) else None
        label = source.name if source else "input file"
        input_path = None
        try:
            if source is None:
                issues.append("an input file path is missing")
            elif source.is_dir():
                issues.append(f"{source} is a directory: use list_files and submit one record per .h5ad file")
            elif not source.is_file() or source.suffix.lower() != ".h5ad":
                issues.append(f"not an existing .h5ad file: {source}")
            else:
                input_path = str(source.resolve())
        except (OSError, RuntimeError, ValueError) as exc:
            issues.append(f"cannot inspect input path {source}: {exc}")

        missing = [text for name, text in CONTEXT_FIELDS.items() if not _filled(getattr(item, name))]
        if missing:
            issues.append(f"{label}: missing {', '.join(missing)}")

        output_dir = None
        if not _filled(item.output_dir):
            issues.append(f"{label}: output directory is missing")
        else:
            output_dir, error = _check_output_dir(item.output_dir.strip())
            if error:
                issues.append(error)

        if input_path and output_dir and not missing:
            datasets.append(Dataset(
                input_path=input_path, species=item.species.strip(), tissue=item.tissue.strip(),
                health_state=item.health_state.strip(), notes=(item.notes or "").strip(), output_dir=output_dir,
            ))

    seen = set()
    for dataset in datasets:
        if dataset.input_path in seen:
            issues.append(f"{dataset.name} is listed more than once")
        seen.add(dataset.input_path)
        for output in expected_outputs(dataset):
            if output.exists():
                issues.append(f"output already exists: {output}; choose another output directory")
    targets = [(dataset.output_dir, dataset.stem) for dataset in datasets]
    for target in {t for t in targets if targets.count(t) > 1}:
        issues.append(f"several inputs named {target[1]}.h5ad would overwrite each other in {target[0]}")
    return datasets, list(dict.fromkeys(issues))


async def unsupported_context(transcript: list[tuple[str, str]], datasets: list[Dataset]) -> list[str]:
    """Context values the decision model does not find supported by what the user wrote."""
    conversation = "\n".join(f"{role.capitalize()}: {text}" for role, text in transcript)
    rule = (
        "Answer yes only if the user's messages support the value: the user stated or confirmed it, or the "
        "user explicitly said it can be inferred from the file name and the file name indicates it. "
        "Answer no if the value is a guess, an assumption, or comes from a file name without the user's permission."
    )
    checks = {}
    for index, dataset in enumerate(datasets):
        fields = {**CONTEXT_FIELDS, **({"notes": "other details"} if dataset.notes else {})}
        for name, text in fields.items():
            checks[f"{index}.{name}"] = (dataset, text, getattr(dataset, name))
    state = ("You verify that information extracted for a single-cell annotation request is supported by "
             "what the user wrote.\nConversation:\n" + conversation)
    # One question per request: the decision model is sharpest when asked one thing at a time.
    answers = await asyncio.gather(*(
        decide(state, {"supported": noul(
            f'For the file `{dataset.name}`: do the user\'s messages support that its {text} is "{value}"? {rule}'
        )})
        for dataset, text, value in checks.values()
    ))
    return [
        f'{dataset.name}: the user has not clearly stated that the {text} is "{value}" '
        f"(support {answer['supported']['noul']:.2f}); ask the user to state or confirm it"
        for (dataset, text, value), answer in zip(checks.values(), answers)
        if answer["supported"]["noul"] < CONTEXT_SUPPORT_THRESHOLD
    ]


def describe_plan(query: Query, plan: list[list[Selection]]) -> str:
    """The plan in words: for each dataset, what each tool would do."""
    lines = []
    for dataset, selections in zip(query.datasets, plan):
        lines.append(f"  {dataset.input_path}\n      {dataset.context()}")
        for selection in selections:
            model = f" with {selection.model}" if selection.model else ""
            if selection.verdict == "not_suitable":
                text = f"will be skipped. {selection.reasons[0]}"
            else:
                text = f"will run{model}: {'; '.join(selection.reasons)}"
            if selection.alternatives:
                text = f"{text.rstrip('.')}. Also considered: {', '.join(selection.alternatives)}"
            lines.append(f"      - {selection.reference} {text}")
    return "\n".join(lines)


@function_tool(failure_error_function=tool_error_handler)
async def submit_query(wrapper: RunContextWrapper[IntakeState], datasets: list[DatasetRequest]) -> str:
    """Submit the annotation request, one record per .h5ad file.

    Returns REJECTED with the issues to fix or to ask the user about, or VALID
    with the plan: which reference each tool would use for each dataset.
    """
    state = wrapper.context
    state.query = state.plan = None  # an earlier plan no longer stands once a new request is submitted
    complete, issues = check_requests(datasets)
    if not issues:
        issues = await unsupported_context(state.transcript, complete)
    if issues:
        return ("REJECTED. Do not resubmit unchanged. Fix what the conversation already answers; "
                "otherwise ask the user about:\n" + "\n".join(f"- {issue}" for issue in issues))
    query = Query(datasets=complete)
    plan = list(await asyncio.gather(*(plan_dataset(dataset) for dataset in complete)))
    state.query, state.plan = query, plan
    return "VALID. Plan:\n" + describe_plan(query, plan)


@function_tool(failure_error_function=tool_error_handler)
async def start_annotation(wrapper: RunContextWrapper[IntakeState]) -> str:
    """Hand the latest valid plan to the user for confirmation. Call this when the plan is clear."""
    if wrapper.context.plan is None:
        return "There is no valid plan yet. Call submit_query first."
    wrapper.context.ready = True
    return "Plan handed to the user for confirmation."


def _stop_when_ready(
    context: RunContextWrapper[IntakeState], results: list[FunctionToolResult]
) -> ToolsToFinalOutputResult:
    """End the agent's turn once it asks to start; the application shows the plan and asks the user."""
    if context.context.ready:
        return ToolsToFinalOutputResult(is_final_output=True, final_output="Plan ready.")
    return ToolsToFinalOutputResult(is_final_output=False)


def get_intake_agent() -> Agent[IntakeState]:
    return Agent[IntakeState](
        name="CellHarness intake agent",
        instructions=(
            "You are the intake assistant for CellHarness, a cell-type annotation pipeline for single-cell "
            ".h5ad files. Your job is to assemble a complete request, look at the plan it produces, and "
            "start the annotation. For every dataset you need: the .h5ad file path, species, tissue, "
            "health or disease state, and an output directory.\n"
            "- Use list_files to find .h5ad files when the user gives a directory or describes files "
            "instead of giving exact paths. Never invent paths.\n"
            "- Take species, tissue, and health or disease state only from what the user wrote. Use a file "
            "name as a source only if the user explicitly allows it; then read the value from each file's "
            "own name. Never guess or assume.\n"
            "- Put any other biological detail the user gave about a dataset in notes; otherwise leave notes empty.\n"
            "- When you have everything, call submit_query with one record per file.\n"
            "- If something is missing or ambiguous, ask the user one short question that lists exactly "
            "what you need, naming the files concerned.\n"
            "- If submit_query rejects the request, fix what the conversation already answers and resubmit; "
            "otherwise ask the user about the listed issues.\n"
            "- If submit_query returns a plan, read it. The plan shows, for each dataset, which reference "
            "each tool would use or why a tool would be skipped. If the plan is clear, call "
            "start_annotation. A skipped tool is a clear outcome, not a problem to fix.\n"
            "- Ask the user before starting only if, for some dataset, the leading candidate references "
            "are close and differ in something the user would know, such as brain region, age group, or "
            "disease subtype. Name the candidates and ask for that detail. When the user answers, add "
            "the detail to that dataset's tissue, health state, or notes and resubmit. Ask about a plan "
            "at most once, and never when the user has said to go ahead.\n"
            "- Do not annotate data yourself and do not describe results."
        ),
        tools=[list_files, submit_query, start_annotation],
        tool_use_behavior=_stop_when_ready,
        model=ORCHESTRATION_MODEL_NAME,
        model_settings=ModelSettings(reasoning=Reasoning(effort=ORCHESTRATION_MODEL_REASONING_LEVEL)),
    )


def describe_query(query: Query, plan: list[list[Selection]]) -> str:
    """Summary shown to the user for the final confirmation."""
    lines = [f"{len(query.datasets)} dataset(s) to annotate:", describe_plan(query, plan)]
    for folder in sorted({dataset.output_dir for dataset in query.datasets}):
        lines.append(f"Output directory: {folder}" + ("" if Path(folder).is_dir() else "  (will be created)"))
    return "\n".join(lines)
