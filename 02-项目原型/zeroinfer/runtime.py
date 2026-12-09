"""Runtime adapter for generated rule modules and an optional teacher fallback."""

from __future__ import annotations

from typing import Callable, Protocol


class Rules(Protocol):
    def predict(self, text: str) -> tuple[str | None, float, tuple[str, ...]]: ...


def predict(
    text: str,
    rules: Rules,
    fallback: Callable[[str], str] | None = None,
) -> tuple[str | None, float, str, tuple[str, ...]]:
    """Return ``(label, confidence, source, rule_ids)``.

    ``source`` is ``"rules"``, ``"fallback"`` or ``"abstain"``. The fallback
    callback is invoked only when the rule module abstains. Keeping the
    callback injectable lets applications control credentials, retries,
    logging, and privacy policy without adding dependencies to rules.py.
    """
    label, confidence, rule_ids = rules.predict(text)
    if label is not None:
        return label, confidence, "rules", rule_ids
    if fallback is None:
        return None, confidence, "abstain", rule_ids
    return fallback(text), confidence, "fallback", rule_ids
