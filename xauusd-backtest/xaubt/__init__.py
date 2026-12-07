"""xaubt - framework backtest metode trading XAUUSD untuk AI trading agent."""
from .agent import Agent, ClaudeAgent, Decision, RuleAgent
from .data import fetch_yfinance, load_csv, resample, synthetic_xauusd
from .engine import BacktestConfig, BacktestResult, run_backtest
from .metrics import compute_metrics, summary_table
from .strategies import STRATEGIES, Strategy, get_strategy

__all__ = [
    "Agent", "ClaudeAgent", "Decision", "RuleAgent",
    "fetch_yfinance", "load_csv", "resample", "synthetic_xauusd",
    "BacktestConfig", "BacktestResult", "run_backtest",
    "compute_metrics", "summary_table", "STRATEGIES", "Strategy", "get_strategy",
]
