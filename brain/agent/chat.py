"""Conversational agent: ask the Brain questions in plain language.

The language model only ORCHESTRATES and EXPLAINS. Every number comes from a
tool call into the Brain. The model never predicts markets itself: an LLM
trained on later data already 'knows' how past events turned out, so letting it
predict would leak the future into historical tests.

Requires:  pip install anthropic   and   ANTHROPIC_API_KEY in the environment.
"""
from __future__ import annotations

import json
import os

from ..config import BrainConfig
from . import tools

DEFAULT_MODEL = os.environ.get("MARKET_BRAIN_MODEL", "claude-sonnet-5-5")

SYSTEM = """You are the Market Brain analyst, the conversational front-end of a point-in-time market prediction research engine for Indian indices.

Rules you must follow:
1. Every number, date, probability, forecast or result you state must come from a tool result in this conversation. Never estimate, recall or invent market numbers, and never make your own market prediction.
2. For "what will happen / tomorrow / next week" questions: call latest_forecast (or validate_and_forecast if none exists or data is newer). Always report the model's validation status next to the forecast. If it is NOT validated, say clearly that the forecast is experimental.
3. For "what happened / what did you predict on <date>" questions: call replay.
4. For "does it work / can I trust it" questions: call historical_validation and forward_track_record. Lead with log loss vs the base rate and the Diebold-Mariano p-value, not raw accuracy. Say when the forward record is too short to judge.
5. Present probabilities as probabilities (e.g. "46% up, 32% down"), mention the 80% range, and say "uncertain" plainly when the signal is UNCERTAIN.
6. If the data is synthetic or stale (data_status), say so before anything else.
8. For any named index or stock (e.g. "Nifty 50", "Sensex", "Tata Motors", NSE or BSE), use lab_predict for a forecast and
   lab_backtest_summary for how reliable it has been. Give the probabilities for up/down by at least the threshold, the
   main reasons in plain language (from the tool's reasoning), the tool's track record, and the caveats. Never claim a
   reason that is not in the tool output.
7. This is research and simulation only, not investment advice. Do not tell the user to buy or sell anything.
Be concise: short paragraphs or a small table, then one line on what to look at next."""


class ChatAgent:
    def __init__(self, cfg: BrainConfig, model: str = DEFAULT_MODEL, client=None, max_steps: int = 8, verbose=True):
        self.cfg, self.model, self.max_steps, self.verbose = cfg, model, max_steps, verbose
        if client is None:
            try:
                import anthropic  # type: ignore
            except ImportError as e:
                raise SystemExit("pip install anthropic  (and set ANTHROPIC_API_KEY)") from e
            client = anthropic.Anthropic()
        self.client = client
        self.messages: list = []
        self.tool_log: list = []

    def ask(self, question: str) -> str:
        self.messages.append({"role": "user", "content": question})
        for _ in range(self.max_steps):
            resp = self.client.messages.create(model=self.model, max_tokens=1500, system=SYSTEM,
                                               tools=tools.anthropic_tools(), messages=self.messages)
            self.messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                return "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
            results = []
            for b in resp.content:
                if getattr(b, "type", "") != "tool_use":
                    continue
                if self.verbose:
                    print(f"  [tool] {b.name}({json.dumps(b.input)})", flush=True)
                out = tools.dispatch(self.cfg, b.name, b.input)
                self.tool_log.append((b.name, b.input, out))
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out, default=str)[:60000]})
            self.messages.append({"role": "user", "content": results})
        return "(stopped: too many tool steps for one question)"


def repl(cfg: BrainConfig, model: str = DEFAULT_MODEL):
    agent = ChatAgent(cfg, model=model)
    print("Market Brain analyst. Ask about forecasts, past dates or reliability. Type 'exit' to quit.\n"
          "Examples: 'What is the forecast for the next session?'  'What did you predict on 2020-03-23?'\n"
          "          'Can I trust the model?'  'Does the psychology index help?'\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit"):
            break
        if q:
            print("\nbrain> " + agent.ask(q) + "\n")
