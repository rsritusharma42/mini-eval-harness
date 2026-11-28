"""Model backends.

- ``reference``: answers every problem with its own reference answer. Use it to
  check that a problem set is internally consistent (it should score 100%).
- ``file``: grades replies you already have, from a JSONL file of
  ``{"id": ..., "response": ...}`` lines (for example, pasted from a chat UI).
- ``anthropic``: calls Claude through the official ``anthropic`` Python SDK.
- ``ollama``: calls a local model through Ollama's native HTTP API.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

FINAL_ANSWER_INSTRUCTION = (
    "Solve the problem. You may show your reasoning. "
    "End your reply with a single line of the form 'Final answer: <answer>'."
)


@dataclass
class ModelOutput:
    text: str
    stop_reason: str | None = None
    served_by: str | None = None


def system_prompt_for(problem: dict) -> str | None:
    return FINAL_ANSWER_INSTRUCTION if problem.get("final_answer", True) else None


class ReferenceBackend:
    name = "reference"

    def generate(self, problem: dict) -> ModelOutput:
        if problem.get("final_answer", True):
            return ModelOutput(f"Final answer: {problem['answer']}", "end_turn", "reference")
        return ModelOutput(problem["answer"], "end_turn", "reference")


class FileBackend:
    name = "file"

    def __init__(self, path: str):
        self.responses: dict[str, str] = {}
        for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "id" not in row or "response" not in row:
                raise ValueError(f"{path}:{line_no}: each line needs 'id' and 'response'")
            self.responses[row["id"]] = row["response"]

    def generate(self, problem: dict) -> ModelOutput:
        if problem["id"] not in self.responses:
            return ModelOutput("", "missing", None)
        return ModelOutput(self.responses[problem["id"]], "end_turn", "file")


class AnthropicBackend:
    """Calls Claude with the official SDK.

    Credentials come from the environment (ANTHROPIC_API_KEY, or a profile
    created with ``ant auth login``). By default the request opts in to
    server-side refusal fallbacks; the model that actually answered is recorded
    in ``served_by`` so a fallback never goes unnoticed in the results. Pass
    ``fallback=False`` to measure the requested model only.
    """

    name = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", fallback: bool = True):
        import anthropic  # imported here so the other backends work without it

        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.fallback = fallback

    def generate(self, problem: dict) -> ModelOutput:
        kwargs = {
            "model": self.model,
            "max_tokens": 16000,
            "messages": [{"role": "user", "content": problem["prompt"]}],
            "output_config": {"effort": self.effort},
        }
        system = system_prompt_for(problem)
        if system:
            kwargs["system"] = system

        if self.fallback:
            response = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            response = self.client.messages.create(**kwargs)

        text = "".join(block.text for block in response.content if block.type == "text")
        return ModelOutput(text, response.stop_reason, response.model)


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.model = model
        self.url = host.rstrip("/") + "/api/chat"

    def generate(self, problem: dict) -> ModelOutput:
        messages = []
        system = system_prompt_for(problem)
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": problem["prompt"]})
        body = json.dumps({"model": self.model, "messages": messages, "stream": False}).encode()
        request = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as resp:
            data = json.loads(resp.read())
        return ModelOutput(data["message"]["content"], data.get("done_reason"), self.model)
