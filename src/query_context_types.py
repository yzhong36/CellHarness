"""Shared query types used by validation and annotation."""

from pydantic import BaseModel


class QueryFormat(BaseModel):
    input_path: list[str]
    context: list[str]
    output_path: list[str]


class QueryValidation(BaseModel):
    query: QueryFormat
    is_valid: bool
    missing_information: list[str]
    clarification_question: str | None = None
