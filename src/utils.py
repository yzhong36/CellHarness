from typing import Any
from agents import RunContextWrapper

def tool_error_handler(
    context: RunContextWrapper[Any],
    error: Exception,
) -> str:
    return f"Tool failed: {type(error).__name__}: {error}"

def log(message: str) -> None:
    print(message, flush=True)
