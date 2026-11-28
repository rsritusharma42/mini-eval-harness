"""Rule-based graders.

Each problem carries a list of ``checks``. A response passes only if every
check passes. Checks either look at the model's final answer (the text after a
``Final answer:`` line) or at the raw reply, depending on the check type.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction

FINAL_ANSWER_RE = re.compile(r"final\s+answer\s*[:：]\s*(.+)", re.IGNORECASE)
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?")


@dataclass
class GradeResult:
    passed: bool
    final_answer: str | None
    notes: list[str] = field(default_factory=list)


def extract_final_answer(text: str) -> str | None:
    """Return the text after the last 'Final answer:' marker, cleaned up."""
    matches = FINAL_ANSWER_RE.findall(text)
    if not matches:
        return None
    return _strip_markup(matches[-1])


def _strip_markup(value: str) -> str:
    # Peel off **bold**, `code`, $math$, quotes and a trailing full stop, in any order.
    previous = None
    while value != previous:
        previous = value
        value = re.sub(r"^[*_`$\s\"']+|[*_`$\s\"'.]+$", "", value)
    return value


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", _strip_markup(value)).lower()


def parse_number(value: str) -> Fraction | None:
    """Parse '10', '3.5', '3/10', '1,500' or '40 km/h' into an exact Fraction."""
    cleaned = value.replace(",", "")
    match = NUMBER_RE.search(cleaned)
    if not match:
        return None
    token = match.group(0).replace(" ", "")
    try:
        if "/" in token:
            num, den = token.split("/")
            return Fraction(Fraction(num), Fraction(den))
        return Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def _last_number(text: str) -> Fraction | None:
    tokens = NUMBER_RE.findall(text.replace(",", ""))
    return parse_number(tokens[-1]) if tokens else None


def _flags(spec: str) -> int:
    table = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}
    flags = 0
    for char in spec:
        if char not in table:
            raise ValueError(f"unknown regex flag {char!r}")
        flags |= table[char]
    return flags


def _accepted(problem: dict) -> list[str]:
    return [problem["answer"], *problem.get("accept", [])]


def run_check(check: dict, problem: dict, text: str, final: str | None) -> tuple[bool, str]:
    kind = check["type"]

    if kind == "numeric":
        expected = parse_number(problem["answer"])
        got = parse_number(final) if final is not None else _last_number(text)
        if got is None:
            return False, "numeric: no number found in the reply"
        tolerance = Fraction(str(check.get("tolerance", "0.001")))
        ok = abs(got - expected) <= tolerance
        return ok, f"numeric: expected {problem['answer']}, got {final if final is not None else got}"

    if kind == "exact":
        if final is None:
            return False, "exact: no 'Final answer:' line in the reply"
        ok = normalize(final) in {normalize(a) for a in _accepted(problem)}
        return ok, f"exact: expected {problem['answer']!r}, got {final!r}"

    if kind == "exact_raw":
        ok = text.strip() == check["value"]
        return ok, f"exact_raw: expected the whole reply to be {check['value']!r}"

    if kind == "contains":
        lowered = text.lower()
        missing = [v for v in check["values"] if v.lower() not in lowered]
        return not missing, f"contains: missing {missing}" if missing else "contains: ok"

    if kind == "regex":
        ok = re.search(check["pattern"], text, _flags(check.get("flags", ""))) is not None
        return ok, f"regex: /{check['pattern']}/ {'matched' if ok else 'did not match'}"

    if kind == "not_regex":
        ok = re.search(check["pattern"], text, _flags(check.get("flags", ""))) is None
        return ok, f"not_regex: /{check['pattern']}/ {'absent' if ok else 'was found'}"

    if kind == "max_words":
        count = len(text.split())
        return count <= check["value"], f"max_words: {count} words (limit {check['value']})"

    if kind == "line_count":
        count = len([line for line in text.strip().splitlines() if line.strip()])
        return count == check["value"], f"line_count: {count} lines (expected {check['value']})"

    raise ValueError(f"unknown check type {kind!r} in problem {problem.get('id')}")


def grade(problem: dict, text: str) -> GradeResult:
    final = extract_final_answer(text) if problem.get("final_answer", True) else None
    notes: list[str] = []
    passed = True
    for check in problem["checks"]:
        ok, note = run_check(check, problem, text, final)
        notes.append(("PASS " if ok else "FAIL ") + note)
        passed = passed and ok
    return GradeResult(passed=passed, final_answer=final, notes=notes)
