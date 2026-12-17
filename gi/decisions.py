"""Decision registry.

A decision is a question a grain trader answers repeatedly, with two or more possible
actions. It is made learnable by tying every action to a band of an observable market
outcome over a horizon h:

    class_t = k   if   cuts[k-1] <= outcome(t, t+h) < cuts[k]

Options are ordered from the lowest outcome band to the highest, e.g. for
"this week: sell, wait or buy?" with cuts (-1%, +1%): sell if the price falls more than 1%,
wait if it moves less, buy if it rises more. One model chooses among all options at once,
so the probabilities shown for the options are the model's own and sum to 100%.

outcome = "return"     : log price change from the end of period t to t+h (in %)
outcome = "volatility" : annualised realised volatility over t+1..t+h; cuts are percentiles
                         computed on the training window only.

Custom decisions may be defined in the older binary form (condition op threshold ->
action if true / otherwise); they are converted to two options.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from .config import WORKSPACE

CUSTOM_FILE = WORKSPACE / "custom_decisions.json"


@dataclass
class Decision:
    key: str
    name: str
    question: str
    area: str
    outcome: str                      # "return" | "volatility"
    horizon: int                      # number of periods
    rationale: str
    options: list = field(default_factory=list)   # actions, lowest outcome band first
    cuts: list = field(default_factory=list)      # band boundaries (% or percentiles)
    custom: bool = False
    freq: str = "W"                   # "W" weekly, "D" business days
    op: str | None = None             # legacy binary form
    threshold: float | None = None
    action_if_true: str | None = None
    action_if_false: str | None = None

    def __post_init__(self):
        if not self.options and self.op:
            self.cuts = [float(self.threshold)]
            t, f = self.action_if_true, self.action_if_false
            self.options = [t, f] if self.op == "<" else [f, t]

    @property
    def K(self) -> int:
        return len(self.options)

    @property
    def unit(self) -> str:
        return "weeks" if self.freq == "W" else "trading days"

    @property
    def span(self) -> str:
        n = self.horizon
        if self.freq == "W":
            return "1 week" if n == 1 else f"{n} weeks"
        return "1 trading day" if n == 1 else f"{n} trading days"

    def bands(self) -> list[str]:
        """When each option is the right one, in words."""
        c, out = self.cuts, []
        for k in range(self.K):
            lo, hi = (c[k - 1] if k > 0 else None), (c[k] if k < len(c) else None)
            if self.outcome == "return":
                if lo is None:
                    out.append(f"price falls more than {abs(hi):g}%" if hi < 0 else f"price change below {hi:+g}%")
                elif hi is None:
                    out.append(f"price rises more than {lo:g}%" if lo > 0 else f"price change above {lo:+g}%")
                elif lo == -hi:
                    out.append(f"price moves less than {hi:g}% either way")
                else:
                    out.append(f"price change between {lo:+g}% and {hi:+g}%")
            else:
                if lo is None:
                    out.append(f"volatility below its {hi:g}th percentile")
                elif hi is None:
                    out.append(f"volatility above its {lo:g}th percentile")
                else:
                    out.append(f"volatility between its {lo:g}th and {hi:g}th percentiles")
        return [f"{b} within {self.span}" for b in out]

    def describe(self) -> str:
        return "; ".join(f"{o} if {b}" for o, b in zip(self.options, self.bands()))


CORE = [
    Decision("week_trade", "This week", "This week: sell, wait or buy?", "Trading", "return", 1,
             "Selling now is right when the price falls more than 1% over the next week, buying now when it "
             "rises more than 1%; otherwise there is no reason to act.",
             ["Sell now", "Wait", "Buy now"], [-1.0, 1.0]),
    Decision("two_week", "Next two weeks", "Next two weeks: hedge, keep as is, or raise export offers?",
             "Risk and export", "return", 2,
             "A hedge on unsold stock pays off when the price falls more than 2% within two weeks; raising "
             "export offers is right when it rises more than 2%.",
             ["Hedge unsold stock", "Keep as is", "Raise offers"], [-2.0, 2.0]),
    Decision("month_sales", "This month", "This month: sell now, wait, or defer sales?", "Sales", "return", 4,
             "Selling now is right when the price falls more than 2% within four weeks; deferring sales when "
             "it rises more than 2%.",
             ["Sell now", "Wait", "Defer sales"], [-2.0, 2.0]),
    Decision("carry", "Store or ship", "Store the grain for two months, or ship and sell now?", "Storage",
             "return", 8,
             "Storing is justified when the price gain over eight weeks exceeds an assumed 2% cost of carry "
             "(storage, financing, quality risk).",
             ["Ship and sell now", "Store"], [2.0]),
    Decision("volatility", "Turbulent month", "Is a turbulent month ahead?", "Transport and margins",
             "volatility", 4,
             "High-volatility periods coincide with logistics and geopolitical disruptions; acting early on "
             "capacity and margins is then valuable.",
             ["Normal operations", "Secure freight early, widen margins"], [75.0]),
    Decision("five_day", "Next five days", "Next five trading days: hedge, stay flat, or go long?", "Trading",
             "return", 5,
             "A hedge pays off when the price falls more than 1% within five trading days, a long position "
             "when it rises more than 1%.",
             ["Hedge", "Stay flat", "Go long"], [-1.0, 1.0], freq="D"),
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
