"""Agent tests: tool dispatch and the LLM tool-use loop (with a fake client, no API key needed)."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain import BrainConfig  # noqa: E402
from brain.agent import tools  # noqa: E402
from brain.agent.chat import ChatAgent  # noqa: E402
from brain.agent.journal import ForwardJournal  # noqa: E402


class FakeClient:
    """Mimics anthropic.Anthropic().messages.create: first asks for a tool, then answers."""

    def __init__(self):
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            return NS(stop_reason="tool_use", content=[
                NS(type="text", text="Checking."),
                NS(type="tool_use", id="t1", name="market_structure_events", input={})])
        last = kw["messages"][-1]["content"][0]
        assert last["type"] == "tool_result" and last["tool_use_id"] == "t1"
        n = len(json.loads(last["content"])["events"])
        return NS(stop_reason="end_turn", content=[NS(type="text", text=f"{n} events")])


class TestAgent(unittest.TestCase):
    def test_tool_schemas(self):
        names = [t["name"] for t in tools.anthropic_tools()]
        self.assertIn("replay", names)
        self.assertIn("validate_and_forecast", names)

    def test_dispatch_errors_are_returned_not_raised(self):
        out = tools.dispatch(BrainConfig(), "replay", {"date": "2020-01-01", "nonsense": 1})
        self.assertIn("error", out)

    def test_chat_loop_with_fake_client(self):
        agent = ChatAgent(BrainConfig(), client=FakeClient(), verbose=False)
        self.assertEqual(agent.ask("Which rule changes do you track?"), "7 events")
        self.assertEqual(agent.tool_log[0][0], "market_structure_events")

    def test_journal_first_write_wins(self):
        import tempfile
        j = ForwardJournal(str(Path(tempfile.mkdtemp()) / "j.sqlite"))
        p = {"p_up": .5, "p_side": .2, "p_down": .3, "signal": "BULLISH", "range": [-.01, .01]}
        self.assertTrue(j.record("2026-01-01", 1, "r", False, p))
        self.assertFalse(j.record("2026-01-01", 1, "r2", True, {**p, "p_up": .9}))
        self.assertTrue(j.verify()["forward_forecasts"]["ok"])


if __name__ == "__main__":
    unittest.main()
