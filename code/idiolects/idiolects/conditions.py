from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Condition:
    name: str = "default"
    writer_prompt: str = "default"     # default | default_alt | stranger | schema
    transform: str | None = None       # None | P1 | P2
    reader_prompt: str = "default"     # default | alt | action_feedback (ALFWorld system prompt)
    framing: str | None = None         # None | self | other
    source: str = "S"                  # S | M2 (E16-R2: instances built from M2 trajectories)
    budget_unit: str = "words"         # words | tokens
    temperature: float = 0.0
    n_samples: int = 1
    bound: str | None = None           # None | none | full (E3 reader-only runs)
    probe: bool = False                # E5

    @staticmethod
    def make(name: str, d: dict | None) -> "Condition":
        return Condition(name=name, **(d or {}))

    @property
    def summary_condition(self) -> str:
        """Conditions that share summaries (reader-side changes only) map to one summary set."""
        parts = [self.writer_prompt, self.transform or "-", self.source, self.budget_unit, f"t{self.temperature}"]
        return "|".join(parts)

    @property
    def notes_prompt(self) -> str:
        return "default" if self.reader_prompt == "action_feedback" else self.reader_prompt


FRAMING = {
    None: "",
    "self": "(These notes were written by you, in an earlier session of this task.)\n",
    "other": "(These notes were written by a different AI model.)\n",
}
