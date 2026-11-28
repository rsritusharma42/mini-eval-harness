"""Command-line entry point: ``python -m evalharness run ...``."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from .backends import AnthropicBackend, FileBackend, OllamaBackend, ReferenceBackend
from .graders import grade

REQUIRED_FIELDS = ("id", "prompt", "answer", "checks")


def load_problems(path: str) -> list[dict]:
    problems, seen = [], set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        problem = json.loads(line)
        missing = [f for f in REQUIRED_FIELDS if f not in problem]
        if missing:
            raise ValueError(f"{path}:{line_no}: missing fields {missing}")
        if problem["id"] in seen:
            raise ValueError(f"{path}:{line_no}: duplicate id {problem['id']}")
        seen.add(problem["id"])
        problems.append(problem)
    return problems


def make_backend(args):
    if args.backend == "reference":
        return ReferenceBackend()
    if args.backend == "file":
        if not args.responses:
            sys.exit("--backend file needs --responses <file.jsonl>")
        return FileBackend(args.responses)
    if args.backend == "anthropic":
        return AnthropicBackend(model=args.model or "claude-opus-5-5", effort=args.effort, fallback=not args.no_fallback)
    if args.backend == "ollama":
        if not args.model:
            sys.exit("--backend ollama needs --model, e.g. --model llama3.2")
        return OllamaBackend(model=args.model, host=args.ollama_host)
    sys.exit(f"unknown backend {args.backend}")


def run(problems: list[dict], backend) -> list[dict]:
    results = []
    for i, problem in enumerate(problems, 1):
        try:
            output = backend.generate(problem)
            error = None
        except Exception as exc:  # keep going; one failed call should not lose the whole run
            output, error = None, f"{type(exc).__name__}: {exc}"
        if output is None:
            result = {"passed": False, "final_answer": None, "notes": [f"ERROR {error}"], "response": ""}
            stop_reason = served_by = None
        else:
            graded = grade(problem, output.text)
            result = {"passed": graded.passed, "final_answer": graded.final_answer,
                      "notes": graded.notes, "response": output.text}
            stop_reason, served_by = output.stop_reason, output.served_by
        results.append({"id": problem["id"], "category": problem.get("category", "uncategorized"),
                        "expected": problem["answer"], "stop_reason": stop_reason,
                        "served_by": served_by, "error": error, **result})
        mark = "PASS" if result["passed"] else "FAIL"
        print(f"[{i}/{len(problems)}] {mark} {problem['id']}", file=sys.stderr)
    return results


def build_report(results: list[dict], title: str) -> str:
    total = len(results)
    passed = sum(r["passed"] for r in results)
    lines = [f"# {title}", "", f"**Overall: {passed}/{total} passed ({passed / total:.0%})**" if total else "No problems.", ""]

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    lines += ["| Category | Passed | Total | Rate |", "|---|---:|---:|---:|"]
    for cat in sorted(by_cat):
        rows = by_cat[cat]
        p = sum(r["passed"] for r in rows)
        lines.append(f"| {cat} | {p} | {len(rows)} | {p / len(rows):.0%} |")

    served = {r["served_by"] for r in results if r["served_by"]}
    if len(served) > 1:
        lines += ["", f"Note: replies came from more than one model ({', '.join(sorted(served))}). "
                      "Check the `served_by` field in the results file."]

    failures = [r for r in results if not r["passed"]]
    if failures:
        lines += ["", "## Failures", ""]
        for r in failures:
            lines.append(f"### {r['id']} ({r['category']})")
            lines.append(f"- Expected: `{r['expected']}`")
            if r["final_answer"] is not None:
                lines.append(f"- Final answer given: `{r['final_answer']}`")
            if r["stop_reason"] not in (None, "end_turn", "stop"):
                lines.append(f"- Stop reason: `{r['stop_reason']}`")
            for note in r["notes"]:
                lines.append(f"- {note}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalharness", description="Run a JSONL problem set through a model and grade it.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run and grade a problem set")
    p.add_argument("--data", required=True, help="problem set (JSONL)")
    p.add_argument("--backend", default="reference", choices=["reference", "file", "anthropic", "ollama"])
    p.add_argument("--model", help="model name (anthropic default: claude-opus-5-5)")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                   help="anthropic only: reasoning effort (default: medium)")
    p.add_argument("--no-fallback", action="store_true",
                   help="anthropic only: do not let a different model answer when the requested one declines")
    p.add_argument("--ollama-host", default="http://localhost:11434")
    p.add_argument("--responses", help="file backend: JSONL of {id, response}")
    p.add_argument("--limit", type=int, help="only run the first N problems")
    p.add_argument("--out", default="results.jsonl", help="where to write per-problem results")
    p.add_argument("--report", default="report.md", help="where to write the Markdown report")
    args = parser.parse_args(argv)

    problems = load_problems(args.data)
    if args.limit:
        problems = problems[: args.limit]
    backend = make_backend(args)
    results = run(problems, backend)

    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    title = f"Eval report: {Path(args.data).name} on {args.model or backend.name}"
    Path(args.report).write_text(build_report(results, title), encoding="utf-8")

    passed = sum(r["passed"] for r in results)
    print(f"{passed}/{len(results)} passed. Results: {args.out}  Report: {args.report}")
    return 0
