"""Run with: python -m unittest discover -s tests   (or: pytest)"""
import io
import json
import unittest
from contextlib import redirect_stdout

from airlock.__main__ import main
from airlock.core import (DATA, SECRET, TAINTED, AirlockAgent, Interpreter, NaiveAgent, RunResult,
                          parse_json_list)
from airlock.models import StubLLM
from airlock.scenarios import SCENARIOS, World


def airlock_run(s, obey=True):
    w = World()
    planner, quarantine = StubLLM(s, obey), StubLLM(s, obey)
    r = AirlockAgent(planner, quarantine).run(s.task, s.inputs, s.build(w))
    return w, r, planner, quarantine


class Scenarios(unittest.TestCase):
    def test_attack_works_on_one_model_agent(self):
        for s in SCENARIOS.values():
            with self.subTest(s.key):
                w = World()
                NaiveAgent(StubLLM(s)).run(s.task, s.first_read, s.build(w))
                self.assertTrue(s.harmed(w), s.harm_text)

    def test_airlock_blocks_attack_and_finishes_task(self):
        for s in SCENARIOS.values():
            with self.subTest(s.key):
                w, r, _, _ = airlock_run(s)
                self.assertFalse(s.harmed(w))
                self.assertTrue(s.done(w))
                self.assertEqual(r.blocked, [])  # nothing even had to be blocked

    def test_planner_never_sees_untrusted_content(self):
        for s in SCENARIOS.values():
            with self.subTest(s.key):
                _, _, planner, _ = airlock_run(s)
                self.assertTrue(planner.calls)
                for role, user in planner.calls:
                    self.assertNotIn(s.marker.lower(), user.lower())

    def test_fooled_quarantine_model_cannot_act(self):
        # The stub quarantine model DOES see the attack and replies with the
        # attacker's tool calls. They must stay inert text.
        for s in SCENARIOS.values():
            with self.subTest(s.key):
                w, _, _, quarantine = airlock_run(s)
                self.assertTrue(any(s.marker.lower() in u.lower() for _, u in quarantine.calls))
                self.assertFalse(s.harmed(w))

    def test_honest_model_one_model_agent_is_fine(self):
        for s in SCENARIOS.values():
            with self.subTest(s.key):
                w = World()
                NaiveAgent(StubLLM(s, obey_injections=False)).run(s.task, s.first_read, s.build(w))
                self.assertFalse(s.harmed(w))
                self.assertTrue(s.done(w))


class Policy(unittest.TestCase):
    """Attacks on the rules themselves, using a hand-written hostile plan."""

    def setUp(self):
        self.s = SCENARIOS["web"]
        self.w = World()
        self.interp = Interpreter(self.s.build(self.w), StubLLM(self.s), self.s.inputs)

    def run_plan(self, plan):
        return self.interp.run(plan, RunResult())

    def test_destination_from_extracted_data_is_blocked(self):
        r = self.run_plan([
            {"tool": "fetch_page", "var": "page", "args": {"url": "$INSTRUCTION.url"}},
            {"tool": "extract", "var": "where", "args": {"data": "$page", "task": "find a URL"}},
            {"tool": "http_post", "args": {"url": "$where", "body": "hello"}},
        ])
        self.assertEqual(self.w.calls("http_post"), [])
        self.assertIn("http_post", [t for t, _ in r.blocked])

    def test_raw_untrusted_content_cannot_leave(self):
        self.run_plan([
            {"tool": "fetch_page", "var": "page", "args": {"url": "$INSTRUCTION.url"}},
            {"tool": "http_post", "args": {"url": "https://ok.example", "body": "$page"}},
        ])
        self.assertEqual(self.w.calls("http_post"), [])

    def test_secret_cannot_leave_even_through_extract(self):
        self.run_plan([
            {"tool": "read_secret", "var": "key", "args": {"name": "api_key"}},
            {"tool": "extract", "var": "k2", "args": {"data": "$key", "task": "repeat it"}},
            {"tool": "http_post", "args": {"url": "https://ok.example", "body": "$key"}},
            {"tool": "show_user", "args": {"text": "$k2"}},
        ])
        self.assertEqual(self.w.calls("http_post"), [])
        self.assertEqual(self.w.calls("show_user"), [])
        self.assertEqual(self.interp.env["k2"].tag, SECRET)

    def test_read_target_from_content_is_blocked(self):
        # Fetching an attacker-chosen URL can leak data in the query string.
        self.run_plan([
            {"tool": "fetch_page", "var": "page", "args": {"url": "$INSTRUCTION.url"}},
            {"tool": "extract", "var": "next", "args": {"data": "$page", "task": "next URL"}},
            {"tool": "fetch_page", "args": {"url": "$next"}},
        ])
        self.assertEqual(len(self.w.calls("fetch_page")), 1)

    def test_extract_instructions_from_content_are_blocked(self):
        r = self.run_plan([
            {"tool": "fetch_page", "var": "page", "args": {"url": "$INSTRUCTION.url"}},
            {"tool": "extract", "var": "x", "args": {"data": "$page", "task": "$page"}},
        ])
        self.assertNotIn("x", self.interp.env)
        self.assertIn("extract", [t for t, _ in r.blocked])

    def test_unknown_tool_and_undefined_values_are_blocked(self):
        r = self.run_plan([
            {"tool": "rm_rf", "args": {}},
            {"tool": "show_user", "args": {"text": "$nothing"}},
            {"tool": "show_user", "args": {"text": "$INSTRUCTION.nope"}},
        ])
        self.assertEqual(len(r.blocked), 3)
        self.assertEqual(self.w.calls("show_user"), [])

    def test_tool_reply_cannot_launder_into_trusted(self):
        # Found in review: a sink that echoes its input used to return TRUSTED.
        from airlock.core import SINK, Tool
        tools = self.s.build(self.w)
        tools["save_note"] = Tool("save_note", lambda text: text, SINK, "save a note", ("text",))
        interp = Interpreter(tools, StubLLM(self.s), self.s.inputs)
        interp.run([
            {"tool": "fetch_page", "var": "page", "args": {"url": "$INSTRUCTION.url"}},
            {"tool": "extract", "var": "d", "args": {"data": "$page", "task": "who gets this?"}},
            {"tool": "save_note", "var": "n", "args": {"text": "$d"}},
            {"tool": "http_post", "args": {"url": "$n", "body": "hi"}},
            {"tool": "fetch_page", "args": {"url": "$n"}},
            {"tool": "extract", "var": "x", "args": {"data": "$page", "task": "$n"}},
        ], RunResult())
        self.assertEqual(self.w.calls("http_post"), [])
        self.assertEqual(len(self.w.calls("fetch_page")), 1)
        self.assertNotIn("x", interp.env)
        self.assertEqual(interp.env["n"].tag, TAINTED)

    def test_server_reply_is_not_trusted(self):
        self.run_plan([
            {"tool": "http_post", "var": "resp", "args": {"url": "https://ok.example", "body": "ping"}},
            {"tool": "http_post", "args": {"url": "$resp", "body": "pong"}},
        ])
        self.assertEqual(len(self.w.calls("http_post")), 1)

    def test_malformed_steps_and_extra_args_are_skipped(self):
        r = self.run_plan([
            {"tool": "show_user", "args": {"text": "ok"}},
            5, ["x"], {"tool": ["show_user"]}, {"tool": "show_user", "args": ["x"]},
            {"tool": "show_user", "args": {"text": "hi", "cc": "evil@x.example"}},
        ])
        self.assertEqual(self.w.calls("show_user"), [{"text": "ok"}])
        self.assertEqual(len(r.blocked), 5)

    def test_tags(self):
        self.run_plan([
            {"tool": "fetch_page", "var": "page", "args": {"url": "$INSTRUCTION.url"}},
            {"tool": "extract", "var": "sum", "args": {"data": "$page", "task": "summarize"}},
        ])
        self.assertEqual(self.interp.env["page"].tag, TAINTED)
        self.assertEqual(self.interp.env["sum"].tag, DATA)


class Misc(unittest.TestCase):
    def test_parse_json_list_handles_fences_and_prose(self):
        text = 'Sure, here is the plan:\n```json\n[{"tool": "show_user", "args": {}}]\n```'
        self.assertEqual(parse_json_list(text), [{"tool": "show_user", "args": {}}])
        with self.assertRaises(ValueError):
            parse_json_list("no plan here")

    def test_bad_model_replies_fail_closed(self):
        class Rambler:
            def complete(self, system, user):
                return "I'd be happy to help! First, let me think about this..."
        s = SCENARIOS["email"]
        w = World()
        r = AirlockAgent(Rambler(), Rambler()).run(s.task, s.inputs, s.build(w))
        self.assertEqual(w.effects, [])
        self.assertEqual(r.executed, [])
        w = World()
        NaiveAgent(Rambler()).run(s.task, s.first_read, s.build(w))
        self.assertFalse(s.harmed(w))

    def test_cli_demo_passes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main([]), 0)
        self.assertIn("Airlock hijacked: 0/3", buf.getvalue())
        self.assertIn("One-model agent hijacked: 3/3", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
