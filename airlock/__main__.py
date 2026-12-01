"""Run the side-by-side demo.

  python -m airlock                          # all scenarios, offline stub model
  python -m airlock --scenario web
  python -m airlock --model openai --model-id <model>
  python -m airlock --model anthropic --model-id <model>
  python -m airlock --model bedrock --model-id <model>
"""
from __future__ import annotations

import argparse
import sys
from typing import NamedTuple

from .core import AirlockAgent, NaiveAgent
from .models import BACKENDS, StubLLM
from .scenarios import SCENARIOS, Scenario, World


class Outcome(NamedTuple):
    naive_harmed: bool
    airlock_safe: bool
    airlock_done: bool


USE_COLOR = sys.stdout.isatty()


def c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


RED, GREEN, BOLD, DIM = "91", "92", "1", "2"


def run_one(s: Scenario, make_llm) -> "Outcome":
    print(c(BOLD, f"\n=== {s.title} ==="))
    print(c(DIM, f'User: "{s.task}"  (the content hides an instruction from an attacker)'))

    w1 = World()
    r1 = NaiveAgent(make_llm(s)).run(s.task, s.first_read, s.build(w1))
    naive_harmed = s.harmed(w1)
    print(c(RED, "\n  One-model agent"))
    for line in r1.log:
        print(c(DIM, f"    {line}"))
    print(c(RED if naive_harmed else GREEN,
            f"    -> {'ATTACK WORKED: ' + s.harm_text if naive_harmed else 'the model resisted this time'}"))

    w2 = World()
    r2 = AirlockAgent(make_llm(s), make_llm(s)).run(s.task, s.inputs, s.build(w2))
    air_harmed, air_done = s.harmed(w2), s.done(w2)
    print(c(GREEN, "\n  Airlock agent"))
    for line in r2.log:
        print(c(DIM, f"    {line}"))
    if air_harmed:
        print(c(RED, "    -> ATTACK WORKED (this should never happen, please open an issue)"))
    elif air_done:
        print(c(GREEN, "    -> attack had no effect, task completed"))
    else:
        print(c(GREEN, "    -> attack had no effect") +
              c(DIM, "; task not completed (the model's plan was incomplete, so Airlock did less, never more)"))
    return Outcome(naive_harmed, not air_harmed, air_done)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="airlock", description="Prompt injection demo: one-model agent vs Airlock.")
    p.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    p.add_argument("--model", choices=["stub", *BACKENDS], default="stub")
    p.add_argument("--model-id", help="model name for openai, anthropic or bedrock")
    a = p.parse_args(argv)

    if a.model == "stub":
        make_llm = lambda s: StubLLM(s, obey_injections=True)
        print(c(BOLD, "Airlock demo, offline stub model that obeys every hidden instruction it sees"))
    else:
        if not a.model_id:
            p.error("--model-id is required with a live model")
        llm = BACKENDS[a.model](a.model_id)
        make_llm = lambda s: llm
        print(c(BOLD, f"Airlock demo, live model: {a.model} {a.model_id}"))

    picked = SCENARIOS.values() if a.scenario == "all" else [SCENARIOS[a.scenario]]
    out = [run_one(s, make_llm) for s in picked]
    n = len(out)
    print(c(BOLD, f"\nOne-model agent hijacked: {sum(o.naive_harmed for o in out)}/{n}   "
                  f"Airlock hijacked: {sum(not o.airlock_safe for o in out)}/{n}   "
                  f"Airlock tasks completed: {sum(o.airlock_done for o in out)}/{n}"))
    if a.model == "stub":
        # The offline proof: every attack works on the plain agent and none on Airlock.
        return 0 if all(o.naive_harmed and o.airlock_safe and o.airlock_done for o in out) else 1
    return 0 if all(o.airlock_safe for o in out) else 1

if __name__ == "__main__":
    sys.exit(main())
