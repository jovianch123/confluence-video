"""ClaudeAgent diuji dengan client palsu (tanpa panggilan API sungguhan)."""
import json
from types import SimpleNamespace

from xaubt import BacktestConfig, ClaudeAgent, get_strategy, run_backtest, synthetic_xauusd


class FakeMessages:
    def __init__(self):
        self.calls = 0
        self.last_kwargs = None

    def create(self, **kw):
        self.calls += 1
        self.last_kwargs = kw
        take = self.calls % 2 == 1  # ambil setengah kandidat
        body = {"action": "take" if take else "skip", "confidence": 0.8, "sl_atr": 2.0, "rr": 2.5, "reason": "test"}
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(body))])


def _agent(tmp_path, fake):
    a = ClaudeAgent(get_strategy("ema_cross"), cache_dir=tmp_path, max_calls=1000)
    a._client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    return a


def test_claude_agent_filters_and_caches(tmp_path):
    df = synthetic_xauusd(n_bars=3000, seed=5)
    fake = FakeMessages()
    res = run_backtest(df, _agent(tmp_path, fake), BacktestConfig())
    assert fake.calls > 0
    assert 0 < len(res.trades) <= fake.calls
    kw = fake.last_kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "thinking" not in kw and "temperature" not in kw

    # run kedua: semua dari cache, tidak ada panggilan API baru
    fake2 = FakeMessages()
    a2 = _agent(tmp_path, fake2)
    res2 = run_backtest(df, a2, BacktestConfig())
    assert fake2.calls == 0 and a2.cache_hits == fake.calls
    assert len(res2.trades) == len(res.trades)
