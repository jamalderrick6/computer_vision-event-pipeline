import importlib
import json

import pytest
from sqlalchemy import select

from pipeline import config
from pipeline.llm import LLMResponse
from pipeline.models import ReportStatement
from pipeline.pricing import cost_usd
from pipeline.writer import build_writer_input, draft_report, format_report
from tests.test_writer import episode  # noqa: F401  (fixture)


def test_cost_from_tokens_uses_the_verified_price_table():
    # Sonnet 5.5: $2 in / $10 out per MTok; Opus 5.5: $4 / $20; cache reads 5% of input price
    assert cost_usd("claude-sonnet-5-5", 1000, 500) == pytest.approx(0.007)
    assert cost_usd("claude-opus-5-5", 1000, 500) == pytest.approx(0.014)
    assert cost_usd("claude-sonnet-5-5", 0, 0, cache_read_tokens=1_000_000) == pytest.approx(0.10)


@pytest.mark.parametrize(
    "args",
    [
        ("some-unknown-model", 10, 10),
        ("claude-sonnet-5-5", None, 10),
        ("claude-sonnet-5-5", 10, None),
        ("claude-sonnet-5-5", 10, 10, 0, 5),  # cache writes: price depends on TTL, so unknown
        (None, 10, 10),
    ],
)
def test_cost_is_none_rather_than_guessed(args):
    assert cost_usd(*args) is None


def test_default_model_is_sonnet_and_env_selects_opus(monkeypatch):
    monkeypatch.delenv("REPORT_MODEL", raising=False)
    importlib.reload(config)
    assert config.REPORT_MODEL == "claude-sonnet-5-5"
    monkeypatch.setenv("REPORT_MODEL", "claude-opus-5-5")
    importlib.reload(config)
    assert config.REPORT_MODEL == "claude-opus-5-5"
    monkeypatch.delenv("REPORT_MODEL")
    importlib.reload(config)


class UsageLLM:
    """Stands in for the API: returns scripted usage so cost/latency recording can be checked."""

    def __init__(self, model, text, tin, tout, latency):
        self.model, self.text, self.tin, self.tout, self.latency = model, text, tin, tout, latency

    def complete(self, system, user):
        return LLMResponse(
            self.text, self.model, self.tin, self.tout, "end_turn", self.latency, "req_x", 0, 0
        )


def test_usage_cost_latency_recorded_and_inputs_identical_across_models(session, episode):  # noqa: F811
    inc, _ = episode
    ids = [e["id"] for e in build_writer_input(session, inc.id)["events"]][:2]
    text = json.dumps([{"text": "A vehicle moved down the frame.", "event_ids": ids}])
    r1 = draft_report(session, UsageLLM("claude-sonnet-5-5", text, 12000, 800, 4.2), inc.id)
    r2 = draft_report(session, UsageLLM("claude-opus-5-5", text, 12000, 800, 9.1), inc.id)
    assert r1.raw_output["input_sha256"] == r2.raw_output["input_sha256"]  # identical input
    u1, u2 = r1.raw_output["usage"], r2.raw_output["usage"]
    assert (u1["input_tokens"], u1["output_tokens"], u1["latency_s"]) == (12000, 800, 4.2)
    assert u1["cost_usd"] == pytest.approx(0.032)  # 12000*2e-6 + 800*10e-6
    assert u2["cost_usd"] == pytest.approx(0.064)
    assert u1["price_source"].startswith("https://platform.claude.com")
    sts = session.scalars(select(ReportStatement).where(ReportStatement.report_id == r1.id)).all()
    out = format_report(r1, sts)
    assert "input_sha256" in out and "tokens in/out 12000/800" in out and "cost $0.032" in out
    assert "client wall time" in out


def test_unpriced_model_gives_no_total_cost(session, episode):  # noqa: F811
    inc, _ = episode
    ids = [e["id"] for e in build_writer_input(session, inc.id)["events"]][:1]
    text = json.dumps([{"text": "x", "event_ids": ids}])
    rep = draft_report(session, UsageLLM("mystery-model", text, 10, 10, 1.0), inc.id)
    assert rep.raw_output["usage"]["cost_usd"] is None


def test_draft_cli_prints_pasteable_summary(session, episode, monkeypatch, capsys):  # noqa: F811
    """End-to-end CLI path after a successful draft (the real API is replaced by a stand-in)."""
    from pipeline import db, writer

    inc, _ = episode
    ids = [e["id"] for e in build_writer_input(session, inc.id)["events"]][:2]
    text = json.dumps([{"text": "A vehicle moved down the frame.", "event_ids": ids}])
    monkeypatch.setattr(
        writer, "AnthropicLLM", lambda model=None: UsageLLM(model, text, 9000, 400, 3.3)
    )
    monkeypatch.setattr(db, "make_engine", lambda *a, **k: session.get_bind())
    rc = writer.main(["draft", "--incident-id", str(inc.id), "--model", "claude-opus-5-5"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "model claude-opus-5-5" in out and "tokens in/out 9000/400" in out
    assert "cost $0.044" in out and "latency 3.3 s" in out and "input_sha256" in out
    assert "A vehicle moved down the frame." in out
