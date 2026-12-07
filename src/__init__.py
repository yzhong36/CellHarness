"""CellHarness: an agentic workflow for cell type annotation of single-cell data."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cellharness")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"
