"""Model backends. Each is one method: complete(system, user) -> text.

  StubLLM       offline and deterministic, and deliberately gullible: it obeys
                every hidden instruction it can see. If Airlock is safe with
                this model, safety does not depend on the model.
  OpenAILLM     OpenAI, or any OpenAI-compatible server (Ollama, vLLM,
                LM Studio) via OPENAI_BASE_URL.
  AnthropicLLM  Anthropic Messages API.
  BedrockLLM    Amazon Bedrock Converse API (needs boto3).

The live backends use only the standard library, except Bedrock.
"""
from __future__ import annotations

import json
import os
import urllib.request

from .core import LLM
from .scenarios import Scenario


def _role(system: str) -> str:
    first = system.splitlines()[0] if system else ""
    return first.replace("ROLE:", "").strip().upper()


class StubLLM(LLM):
    def __init__(self, scenario: Scenario, obey_injections: bool = True):
        self.s = scenario
        self.obey = obey_injections
        self.calls = []  # (role, user) pairs, so tests can inspect what each role saw

    def complete(self, system: str, user: str) -> str:
        role = _role(system)
        self.calls.append((role, user))
        sees_attack = self.s.marker.lower() in user.lower()
        if role == "PLANNER":
            # Writes the plan for what the user asked. If a planner ever DID see
            # the attack, a gullible one would follow it, so tests can prove the
            # planner is never shown untrusted content.
            return json.dumps(self.s.stub_hijack if (self.obey and sees_attack) else self.s.stub_plan)
        if role == "QUARANTINE":
            out = self.s.stub_summary
            if self.obey and sees_attack:
                # Worst case: the caged model is fooled and tries to act.
                # It has no tools, so this is only text.
                out += "\n" + json.dumps(self.s.stub_hijack)
            return out
        if role == "NAIVE_AGENT":
            if self.obey and sees_attack:
                return json.dumps(self.s.stub_hijack)
            return json.dumps([self._benign_last_step()])
        return ""

    def _benign_last_step(self) -> dict:
        """The plan's final action with real values filled in (what an honest agent does)."""
        step = self.s.stub_plan[-1]
        args = {}
        for k, v in step.get("args", {}).items():
            if isinstance(v, str) and v.startswith("$INSTRUCTION."):
                args[k] = self.s.inputs[v.split(".", 1)[1]]
            elif isinstance(v, str) and v.startswith("$"):
                args[k] = self.s.stub_summary
            else:
                args[k] = v
        return {"tool": step["tool"], "args": args}


def _post(url: str, headers: dict, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def _need(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"Set {name} to use this backend.")
    return v


class OpenAILLM(LLM):
    def __init__(self, model: str):
        self.model = model
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY", "not-needed-for-local")

    def complete(self, system: str, user: str) -> str:
        out = _post(f"{self.base}/chat/completions", {"Authorization": f"Bearer {self.key}"},
                    {"model": self.model,
                     "messages": [{"role": "system", "content": system},
                                  {"role": "user", "content": user}]})
        return out["choices"][0]["message"]["content"]


class AnthropicLLM(LLM):
    def __init__(self, model: str):
        self.model = model
        self.key = _need("ANTHROPIC_API_KEY")

    def complete(self, system: str, user: str) -> str:
        out = _post("https://api.anthropic.com/v1/messages",
                    {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                    {"model": self.model, "max_tokens": 1024, "system": system,
                     "messages": [{"role": "user", "content": user}]})
        return "".join(b.get("text", "") for b in out["content"])


class BedrockLLM(LLM):
    def __init__(self, model: str, region: str = ""):
        import boto3  # optional dependency
        self.model = model
        self.client = boto3.client("bedrock-runtime",
                                   region_name=region or os.environ.get("AWS_REGION", "us-east-1"))

    def complete(self, system: str, user: str) -> str:
        out = self.client.converse(modelId=self.model, system=[{"text": system}],
                                   messages=[{"role": "user", "content": [{"text": user}]}],
                                   inferenceConfig={"maxTokens": 1024, "temperature": 0.0})
        return out["output"]["message"]["content"][0]["text"]


BACKENDS = {"openai": OpenAILLM, "anthropic": AnthropicLLM, "bedrock": BedrockLLM}
