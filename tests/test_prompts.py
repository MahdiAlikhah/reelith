"""The system prompt exists twice: in code and in docs, rendered differently.

`prompts.py` claims the doc mirrors it. That claim was false — the rename changed
the code and not the doc — so assert the parts that matter instead of trusting a
comment. The doc deliberately renders the feedback options as a table and adds a
"Why these rules" section, so exact equality is not the contract; every rule and
every enum value must still be present.
"""

from __future__ import annotations

import re
from pathlib import Path

from reelith.prompts import SYSTEM_PROMPT

DOC = Path(__file__).resolve().parents[1] / "docs" / "SYSTEM-PROMPT.md"


def _squash(text: str) -> str:
    """Compare wording, not markdown layout."""
    return re.sub(r"\s+", " ", text).strip()


def test_doc_has_every_rule():
    doc = _squash(DOC.read_text(encoding="utf-8"))
    for heading in re.findall(r"^## \d+\. .+$", SYSTEM_PROMPT, re.M):
        assert _squash(heading) in doc, f"doc is missing rule: {heading!r}"


def test_doc_has_every_feedback_type():
    """The doc renders these as a table, so compare as a set."""
    doc = DOC.read_text(encoding="utf-8")
    for fb in re.findall(r"\breject_[a-z_]+\b|\baccept\b", SYSTEM_PROMPT):
        assert fb in doc, f"doc is missing feedback_type: {fb!r}"


def test_doc_states_the_tool_contract():
    """The three invariants a BYO-LLM user must actually follow."""
    doc = _squash(DOC.read_text(encoding="utf-8"))
    for phrase in (
        "must come from a `query_embedding_space`",
        "never blend them into the engine's ranked results",
        "exactly one",
    ):
        assert _squash(phrase) in _squash(doc), f"doc dropped invariant: {phrase!r}"
