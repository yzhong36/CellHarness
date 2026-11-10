"""Collect and validate datasets and biological context for cell annotation."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from agents import (
    Agent,
    ModelSettings,
    Runner,
    TResponseInputItem,
    set_default_openai_client,
    set_tracing_disabled,
    set_tracing_export_api_key,
    trace,
)
from agents.exceptions import MaxTurnsExceeded
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI
from openai.types.shared import Reasoning
from pydantic import BaseModel

from configs import (
    API_KEY,
    API_TRACE_KEY,
    API_URL,
    DECISION_MODEL_NAME,
    DECISION_MODEL_REASONING_LEVEL,
)
from query_context_types import QueryFormat, QueryValidation


class DatasetRequest(BaseModel):
    """Information explicitly supplied for one input file or directory."""

    input_path: str | None = None
    species: str | None = None
    tissue: str | None = None
    health_state: str | None = None
    context: str | None = None
    output_path: str | None = None


class ExtractedRequest(BaseModel):
    datasets: list[DatasetRequest]
    ambiguities: list[str]


class Dataset(BaseModel):
    input_path: str
    context: str
    output_path: str


def get_query_validation_agent() -> Agent:
    return Agent(
        name="Cell annotation request extractor",
        instructions=(
            "Extract the user's cell annotation request into dataset requests. "
            "Make one record for each explicitly supplied input file or directory. "
            "Preserve paths exactly. Extract species, tissue, health or disease state, "
            "and output directory into separate fields; use null when not supplied. "
            "A stated disease such as cancer is a health or disease state. "
            "Also preserve the full biological context for each input in context, "
            "including any details beyond those required fields, without adding "
            "facts inferred from filenames or paths. "
            "The application's clarification messages list files discovered in "
            "directories. Use those paths to associate answers with individual files; "
            "when files have different contexts, return one record per file. "
            "Treat the listed files as the complete discovery result for that directory. "
            "Apply a value to multiple inputs only if the user says it is shared or "
            "the association is unambiguous. Never infer missing biological facts. "
            "List ambiguous associations in ambiguities. Later clarifications update "
            "earlier information. If no input is supplied, return an empty datasets list."
        ),
        output_type=ExtractedRequest,
        model=DECISION_MODEL_NAME,
        model_settings=ModelSettings(reasoning=Reasoning(effort=DECISION_MODEL_REASONING_LEVEL)),
    )


def inspect_input_path(name: str) -> tuple[list[str], str | None]:
    """Discover h5ad files without executing commands or modifying the filesystem."""
    source = Path(name).expanduser()
    try:
        if source.is_dir():
            # os.walk reports traversal errors, unlike Path.rglob on some Python versions.
            def fail(exc: OSError) -> None:
                raise exc

            files = sorted(
                str(Path(root, filename).resolve())
                for root, _, filenames in os.walk(source, onerror=fail)
                for filename in filenames
                if Path(filename).suffix.lower() == ".h5ad"
                and Path(root, filename).is_file()
            )
            if not files:
                return [], f"no .h5ad files found in: {source}"
            return files, None
        if source.is_file() and source.suffix.lower() == ".h5ad":
            return [str(source.resolve())], None
        return [], f"input path is not an .h5ad file or directory: {source}"
    except (OSError, RuntimeError, ValueError) as exc:
        return [], f"cannot inspect input path {source}: {exc}"


def validate_request(request: ExtractedRequest) -> QueryValidation:
    """Check required fields and paths, expanding each directory into datasets."""
    issues = [f"ambiguous: {item}" for item in request.ambiguities if item.strip()]
    datasets = []
    if not request.datasets:
        issues.append("input path is missing")

    for item in request.datasets:
        label = item.input_path if item.input_path and item.input_path.strip() else "input path"
        files = []
        if not item.input_path or not item.input_path.strip():
            issues.append("input path is missing")
        else:
            files, error = inspect_input_path(item.input_path)
            if error:
                issues.append(error)
        missing_context = []
        for field, description in (("species", "species"), ("tissue", "tissue"),
                                   ("health_state", "health or disease state")):
            value = getattr(item, field)
            if not value or not value.strip():
                missing_context.append(description)
        if missing_context:
            if files:
                issues.append("For each of these files, provide " + ", ".join(missing_context)
                              + ":\n" + "\n".join(f"- {path}" for path in files)
                              + "\nIf the context is shared, you can say so once.")
            else:
                issues.append(f"{label}: missing " + ", ".join(missing_context))
        if not item.output_path or not item.output_path.strip():
            issues.append(f"{label}: output directory is missing")

        output = ""
        if item.output_path and item.output_path.strip():
            try:
                path = Path(item.output_path).expanduser().resolve()
                if path.exists() and not path.is_dir():
                    issues.append(f"output path is not a directory: {path}")
                else:
                    parent = path
                    while not parent.exists() and parent != parent.parent:
                        parent = parent.parent
                    if not parent.is_dir():
                        issues.append(f"output path has a non-directory parent: {parent}")
                    else:
                        output = str(path)
            except (OSError, RuntimeError, ValueError) as exc:
                issues.append(f"cannot inspect output path {item.output_path}: {exc}")

        if not missing_context and output:
            context = (item.context or "").strip() or (
                f"Species: {item.species.strip()}; tissue: {item.tissue.strip()}; "
                f"health or disease state: {item.health_state.strip()}"
            )
            datasets.extend(
                Dataset(input_path=path, context=context, output_path=output)
                for path in files
            )

    issues = list(dict.fromkeys(issues))
    return QueryValidation(
        query=QueryFormat(
            input_path=[item.input_path for item in datasets],
            context=[item.context for item in datasets],
            output_path=[item.output_path for item in datasets],
        ),
        is_valid=not issues,
        missing_information=issues,
        clarification_question=("Please provide or correct:\n" + "\n".join(issues)) if issues else None,
    )


async def prepare_outputs(validation: QueryValidation) -> QueryValidation:
    """Create missing output directories after explicit user approval."""
    missing = sorted({path for path in validation.query.output_path if not Path(path).is_dir()})
    if not missing:
        return validation
    try:
        prompt = "Create these output directories?\n" + "\n".join(missing) + "\nProceed? [y/N] "
        answer = await asyncio.to_thread(input, prompt)
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().lower() not in {"y", "yes"}:
        issue = "output directory creation was not approved"
    else:
        try:
            for path in missing:
                Path(path).mkdir(parents=True, exist_ok=True)
            return validation
        except OSError as exc:
            issue = f"could not create output directory: {exc}"
    return QueryValidation(
        query=validation.query,
        is_valid=False,
        missing_information=[issue],
        clarification_question=issue,
    )


async def collect_query(agent: Agent, request: str) -> QueryValidation:
    conversation: list[TResponseInputItem] = [{"role": "user", "content": request}]
    while True:
        result = await Runner.run(agent, conversation)
        validation = validate_request(result.final_output_as(ExtractedRequest))
        if validation.is_valid:
            return await prepare_outputs(validation)
        try:
            answer = (await asyncio.to_thread(input, f"\n{validation.clarification_question}\n> ")).strip()
        except (EOFError, KeyboardInterrupt):
            return validation
        if not answer:
            return validation
        conversation.append({"role": "assistant", "content": validation.clarification_question or ""})
        conversation.append({"role": "user", "content": answer})


async def main() -> int:
    client = AsyncOpenAI(base_url=API_URL, api_key=API_KEY)
    set_default_openai_client(client=client, use_for_tracing=False)
    set_tracing_disabled(disabled=True)
    set_tracing_export_api_key(API_TRACE_KEY)
    prompt = "Provide the context and input/output paths for the automated cell-type annotation task:\n"
    with trace("Query validation"):
        try:
            print(await collect_query(get_query_validation_agent(), input(prompt)))
        except (MaxTurnsExceeded, APIConnectionError, APITimeoutError) as exc:
            print(f"Query validation failed: {type(exc).__name__}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    asyncio.run(main())
