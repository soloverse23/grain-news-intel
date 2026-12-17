"""Decision registry.

A decision is a binary question a grain trader answers repeatedly. It is made
learnable by linking it to an observable market outcome over a horizon:

    label_w = 1  if  outcome(w, w+h)  <op>  threshold

outcome = "return"     : log price change from end of week w to end of week w+h (in %)
outcome = "volatility" : annualised realised volatility of daily returns in weeks w+1..w+h;
                         the threshold is a percentile computed on the training window only.

Core decisions are predefined; custom decisions are stored in the workspace and are
trained and evaluated with exactly the same protocol.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from .config import WORKSPACE

CUSTOM_FILE = WORKSPACE / "custom_decisions.json"


@dataclass
class Decision:
    key: str
    name: str
    question: str
    area: str
    outcome: str          # "return" | "volatility"
    op: str               # "<" | ">"
    threshold: float      # % for return; percentile (0-100) for volatility
    horizon: int          # number of periods
    action_if_true: str
    action_if_false: str
    rationale: str
    custom: bool = False
    freq: str = "W"       # "W" weekly decisions, "D" daily (business days)

    @property
    def unit(self) -> str:
        return "weeks" if self.freq == "W" else "trading days"

    def describe_label(self) -> str:
        if self.outcome == "return":
            return f"price change over next {self.horizon} {self.unit} {self.op} {self.threshold:+.1f}%"
        return (f"realised volatility over next {self.horizon} {self.unit} {self.op} "
                f"its {self.threshold:.0f}th percentile (training window)")


CORE = [
    # short horizons: where news acts on prices
    Decision("sell_week", "Sell this week", "Sell this week, or wait one more week?", "Sales",
             "return", "<", 0.0, 1, "Sell this week", "Wait a week",
             "Selling now is right when the price is lower one week later."),
    Decision("buy_week", "Buy ahead of a rise", "Buy from farmers this week, ahead of a rise of more than 1%?",
             "Procurement", "return", ">", 1.0, 1, "Buy this week", "No rush",
             "Buying now pays off when the price rises by more than 1% within one week."),
    Decision("hedge_2w", "Two-week hedge", "Add a hedge on unsold stock for the next two weeks?", "Risk management",
             "return", "<", -2.0, 2, "Add hedge", "No extra hedge",
             "The hedge pays off when the price falls by more than 2% within two weeks."),
    Decision("raise_offer", "Raise export offers", "Raise export (FOB) offer prices now?", "Export",
             "return", ">", 2.0, 2, "Raise offers", "Keep offers",
             "Raising offers is right when the market rises by more than 2% within two weeks."),
    # longer horizons
    Decision("sell_timing", "Sell this month", "Sell physical stock now, or defer sales for a month?", "Sales",
             "return", "<", 0.0, 4, "Sell now", "Defer sales",
             "Selling now is right when the price is lower four weeks later."),
    Decision("carry", "Store or ship", "Store the grain (carry) or ship and sell now?", "Storage",
             "return", ">", 2.0, 8, "Store", "Ship / sell",
             "Storing is justified when the price gain over eight weeks exceeds an assumed 2% "
             "cost of carry (storage, financing, quality risk)."),
    Decision("volatility", "Volatility risk", "Expect a high-volatility month?",
             "Transport and margins", "volatility", ">", 75.0, 4,
             "Secure freight and port capacity early; widen offer margins", "Normal operations",
             "High-volatility periods coincide with logistics and geopolitical disruptions; acting "
             "early on capacity and margins is then valuable."),
    # daily
    Decision("tactical_hedge", "Five-day hedge", "Hedge open positions for the next five trading days?",
             "Risk management", "return", "<", -1.0, 5, "Hedge now", "No additional hedge",
             "A short-term hedge pays off when the price falls by more than 1% within five trading days.",
             freq="D"),
    Decision("position_5d", "Five-day position", "Go long for the next five trading days?", "Trading",
             "return", ">", 0.0, 5, "Go long", "Stay flat",
             "A long position is right when the price is higher five trading days later.", freq="D"),
]


def load_all() -> list[Decision]:
    custom = []
    if CUSTOM_FILE.exists():
        for d in json.loads(CUSTOM_FILE.read_text()):
            if "horizon_weeks" in d:
                d["horizon"] = d.pop("horizon_weeks")
            custom.append(Decision(**d))
    return CORE + custom


def save_custom(d: Decision) -> None:
    d.custom = True
    cur = [x for x in load_all() if x.custom and x.key != d.key] + [d]
    CUSTOM_FILE.write_text(json.dumps([asdict(x) for x in cur], indent=2))


def delete_custom(key: str) -> None:
    cur = [x for x in load_all() if x.custom and x.key != key]
    CUSTOM_FILE.write_text(json.dumps([asdict(x) for x in cur], indent=2))
