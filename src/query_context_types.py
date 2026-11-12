"""The validated annotation request passed from intake to the annotation pipeline."""

from pathlib import Path

from pydantic import BaseModel


class Dataset(BaseModel):
    input_path: str
    species: str
    tissue: str
    health_state: str
    notes: str = ""
    output_dir: str

    @property
    def name(self) -> str:
        return Path(self.input_path).name

    @property
    def stem(self) -> str:
        return Path(self.input_path).stem

    def context(self) -> str:
        text = f"species: {self.species}; tissue: {self.tissue}; health or disease state: {self.health_state}"
        return f"{text}; other details: {self.notes}" if self.notes else text


class Query(BaseModel):
    datasets: list[Dataset]
