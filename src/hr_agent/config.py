"""Settings from config/agent.yaml. Unknown or missing keys stop the start."""
import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "prompts"
CORPUS = ROOT / "data" / "corpus"


def corpus_files(holdout: bool | None = None) -> tuple[str, ...]:
    """The holdout documents are searched only in the final run (HR_HOLDOUT_DOCS=1)."""
    if holdout is None:
        holdout = os.environ.get("HR_HOLDOUT_DOCS") == "1"
    return ("chunks.jsonl", "added.jsonl") + (("holdout.jsonl",) if holdout else ())


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Limits(Strict):
    max_steps: int = Field(ge=1)
    max_tool_calls: int = Field(ge=0)
    max_calls_per_step: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    max_usd: float = Field(gt=0)
    max_seconds: float = Field(gt=0)
    max_repeats: int = Field(ge=1)
    max_output_tokens: int = Field(ge=1)
    final_output_tokens: int = Field(ge=1)
    final_seconds: float = Field(ge=0)
    max_result_chars: int = Field(ge=200)


class MemorySettings(Strict):
    history_tokens: int = Field(ge=1)
    keep_tokens: int = Field(ge=1)
    summary_tokens: int = Field(ge=1)
    long_term_tokens: int = Field(ge=1)
    preference_days: int = Field(ge=1)
    feedback_days: int = Field(ge=1)
    max_records: int = Field(ge=3)
    max_chars: int = Field(ge=20)


class Price(Strict):
    input: float = Field(ge=0)
    output: float = Field(ge=0)

    def usd(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.input + tokens_out * self.output) / 1_000_000


class Settings(Strict):
    model: str
    temperature: float
    reasoning: bool
    system_prompt: str
    search_tool: str
    hr_data_tools: str
    leave_tool: str
    summary_prompt: str
    today: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    prices: dict[str, Price]
    limits: Limits
    memory: MemorySettings

    @property
    def price(self) -> Price:
        return self.prices[self.model]      # a model without a price cannot run: its budget could not be checked


def load_settings(path: Path = ROOT / "config" / "agent.yaml") -> Settings:
    settings = Settings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if settings.model not in settings.prices:
        raise ValueError(f"config: no price for {settings.model}, the dollar budget cannot be checked")
    return settings


def load_system_prompt(version: str) -> str:
    return (PROMPTS / "system" / f"{version}.md").read_text(encoding="utf-8").strip()


def load_summary_prompt(version: str) -> str:
    return (PROMPTS / "summary" / f"{version}.md").read_text(encoding="utf-8").strip()
