"""Central configuration: paths, taxonomy, lexicons, model settings."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = Path(os.environ.get("GI_WORKSPACE", ROOT / "workspace"))
INBOX = WORKSPACE / "inbox"
CACHE_DIR = WORKSPACE / "llm_cache"
REPORT_DIR = WORKSPACE / "reports"

# Datasets: each has its own knowledge store, source scores, engine results and models.
#   crawl : automatically collected corpus (GDELT); grows in the background
#   demo  : synthetic positive control with a planted news effect
DATASETS = {"crawl": "Collected news (GDELT)", "demo": "Synthetic demo"}
_dataset = [os.environ.get("GI_DATASET", "crawl")]


def dataset() -> str:
    return _dataset[0]


def set_dataset(name: str) -> None:
    _dataset[0] = name


def ds_dir() -> Path:
    d = WORKSPACE / "datasets" / _dataset[0]
    (d / "models").mkdir(parents=True, exist_ok=True)
    return d


def model_dir() -> Path:
    return ds_dir() / "models"


for _p in (WORKSPACE, CACHE_DIR, REPORT_DIR, INBOX):
    _p.mkdir(parents=True, exist_ok=True)

# --- LLM settings -----------------------------------------------------------
# Both stages default to Claude Opus 5.5. Relevance screening runs at low effort;
# set GI_RELEVANCE_MODEL=claude-haiku-5-5 to reduce cost on very large corpora.
EXTRACTION_MODEL = os.environ.get("GI_EXTRACTION_MODEL", "claude-opus-5-5")
RELEVANCE_MODEL = os.environ.get("GI_RELEVANCE_MODEL", "claude-opus-5-5")
EXTRACTION_EFFORT = os.environ.get("GI_EXTRACTION_EFFORT", "medium")
RELEVANCE_EFFORT = os.environ.get("GI_RELEVANCE_EFFORT", "low")
LLM_WORKERS = int(os.environ.get("GI_LLM_WORKERS", "6"))
MAX_ARTICLE_CHARS = 24000  # articles longer than this are sent in full but flagged

# --- Study design -------------------------------------------------------------
# Corpus window (archive kept for model training) and study window (reported indicators).
CORPUS_START = os.environ.get("GI_CORPUS_START", "2016-01-01")
STUDY_START = os.environ.get("GI_STUDY_START", "2022-02-01")
STUDY_END = os.environ.get("GI_STUDY_END", "2026-12-31")

# Bulk processing
CHUNK = 20000                 # articles per processing chunk
BATCH_THRESHOLD = 300         # use the Message Batches API above this many LLM requests
SEED_LABELS = 1500            # LLM-labelled articles used to train the relevance classifier
UNCERTAIN_BAND = (0.2, 0.8)   # classifier probabilities sent to the LLM
AUDIT_SHARE = 0.02            # share of confident classifier decisions re-checked by the LLM
# USD per million tokens (input, output); batch requests cost 50%.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}

CATEGORIES = {
    "production": "Agricultural production and climatic conditions",
    "trade": "International trade and demand",
    "geopolitics": "Geopolitical developments",
    "logistics": "Logistics and infrastructure",
    "policy": "Legislation and trade policies",
    "opportunity": "Commercial opportunities",
}

EVENT_TYPES = [
    "export_restriction", "import_restriction", "production_disruption",
    "crop_forecast_change", "weather_event", "logistics_disruption",
    "port_or_corridor_change", "infrastructure_investment", "policy_change",
    "demand_change", "trade_agreement", "military_or_security_incident",
    "price_report", "other",
]

COMMODITIES = ["wheat", "corn", "barley", "rapeseed", "sunflower", "general"]

ORIGINS = ["romanian", "ukrainian_transit", "both", "other", "not_applicable"]

# Instruments the market module expects (user may import any symbol).
# Primary instruments carry the commodity's news signal (MSI_WHEAT, ...). With real data they are
# Romanian physical prices (weekly, European Commission); see prices.REAL_SERIES.
INSTRUMENT_FOR_COMMODITY = {
    "wheat": "WHEAT", "corn": "CORN", "barley": "WHEAT", "rapeseed": "RAPESEED",
    "sunflower": "RAPESEED", "general": "WHEAT",
}
# Further traded instruments analysed with the signal of a primary instrument (daily futures).
SIGNAL_OF = {"CBOT_WHEAT": "WHEAT", "CBOT_CORN": "CORN"}
# World-market context for an instrument: price inputs only (also given to the no-news baseline).
CONTEXT_OF = {"WHEAT": "CBOT_WHEAT", "CORN": "CBOT_CORN", "RAPESEED": "CBOT_SOYBEANS"}
INSTRUMENT_NAMES = {"WHEAT": "Wheat · Romania", "CORN": "Maize · Romania", "RAPESEED": "Rapeseed · Romania",
                    "CBOT_WHEAT": "Wheat · CBOT futures", "CBOT_CORN": "Corn · CBOT futures",
                    "CBOT_SOYBEANS": "Soybeans · CBOT futures"}


def signal_of(instrument: str) -> str:
    """The primary instrument whose news signal applies to `instrument`."""
    return SIGNAL_OF.get(instrument, instrument)


def instrument_name(instrument: str) -> str:
    return INSTRUMENT_NAMES.get(instrument, instrument)

# --- Lexicons (used by the transparent offline baseline and by the screen) ----
# English terms plus Romanian equivalents (written without diacritics: text is folded
# to ASCII before matching). Terms of 5+ letters also match inflected forms (up to four
# extra letters); shorter terms match only with -s/-es/-ed/-ned/-ing endings.
LEX_ROMANIA = ["romania", "romanian", "constanta", "constanța", "danube", "galati",
               "galați", "braila", "brăila", "sulina", "bucharest", "agerpres",
               "romaniei", "romanesc", "romanesti", "romani", "bucuresti", "dunare", "dunarea"]
LEX_REGION = ["black sea", "ukraine", "ukrainian", "odesa", "odessa", "izmail",
              "reni", "bulgaria", "moldova", "grain corridor", "grain initiative"]
# Agri-market words: on their own they do not make a headline about grain, but in a headline
# whose article body is known to mention grain (GDELT query match) they mark it as on topic.
LEX_AGRI_MARKET = ["export", "import", "price", "prices", "farm", "farmer", "farmers", "agricultur", "drought",
                   "frost", "flood", "fertiliser", "fertilizer", "food", "port", "shipment", "shipping", "tariff",
                   "export ban", "quota", "subsid", "yield", "sowing", "planting", "silo", "storage", "trader", "commodit",
                   "exportur", "importur", "pret", "preturi", "agricol", "agricultura", "seceta", "cultur", "culturi",
                   "ingrasamint", "alimentar", "portul", "subventi", "productie", "semanat", "siloz", "comert"]
# Lifestyle / food pages that mention a grain word but are not market news (headline rule only)
LEX_OFFTOPIC = ["recipe", "recipes", "reteta", "retete", "delicios", "cum se pregateste", "fiert", "copt", "sirop",
                "syrup", "bebelus", "nutritional", "nutritionale", "beneficiile", "portret", "restaurant",
                "salata", "prajitura", "biscuit", "bar de cereale", "horoscop"]
LEX_GRAIN = ["wheat", "corn", "maize", "barley", "rapeseed", "sunflower", "grain",
             "cereal", "oilseed", "harvest", "crop", "sunoil", "sunflower oil",
             "grau", "graul", "porumb", "orz", "rapita", "floarea-soarelui", "floarea soarelui",
             "cereale", "grane", "recolta", "oleaginoase", "agricultor", "fermier"]

COMMODITY_TERMS = {
    "wheat": ["wheat", "grau", "graul"], "corn": ["corn", "maize", "porumb"], "barley": ["barley", "orz"],
    "rapeseed": ["rapeseed", "canola", "rapita"],
    "sunflower": ["sunflower", "sunseed", "sunoil", "floarea-soarelui", "floarea soarelui"],
}

CATEGORY_TERMS = {
    "production": ["harvest", "crop", "yield", "drought", "rain", "frost", "heat", "sowing",
                   "planting", "output", "production", "weather", "dry",
                   "seceta", "recolt", "productia", "productie", "ploi", "inghet", "insamant", "randament", "vreme"],
    "trade": ["export", "import", "shipment", "tender", "demand", "buyer", "sales",
              "purchase", "fob", "cargo", "exporturi", "importuri", "livrari", "cererea", "vanzari", "achizitii"],
    "geopolitics": ["war", "invasion", "attack", "drone", "missile", "russia", "sanction",
                    "military", "security", "blockade", "conflict",
                    "razboi", "rusia", "atacul", "drona", "drone", "sanctiuni", "invazie"],
    "logistics": ["port", "freight", "vessel", "ship", "rail", "barge", "corridor",
                  "terminal", "congestion", "storage", "silo", "transit", "danube",
                  "portul", "porturi", "transportul", "nave", "vagoane", "coridor", "silozuri", "depozitare", "tranzit"],
    "policy": ["ban", "quota", "licen", "regulation", "law", "decree", "tariff", "duty",
               "commission", "ministry", "government", "subsid", "measure",
               "interdictie", "guvernul", "ministerul", "ordonanta", "legea", "taxe", "subventii", "masuri", "comisia"],
    "opportunity": ["investment", "expand", "new terminal", "contract", "deal",
                    "agreement", "record", "opportunit", "capacity", "upgrade",
                    "investitie", "investitii", "contractul", "acordul", "capacitate", "extindere"],
}

BULLISH_TERMS = ["ban", "halt", "suspend", "attack", "drone", "drought", "frost", "cut",
                 "lower", "downgrade", "shortage", "restrict", "blockade", "damage",
                 "collapse", "terminate", "quota", "disrupt", "heatwave", "closure",
                 "strong demand", "surge", "firm", "tighten", "premium",
                 "interzice", "interdictie", "seceta", "scumpire", "scumpiri", "cresc preturile", "pretul creste",
                 "lipsa", "restrictii", "inghet", "afectat", "pierderi"]
BEARISH_TERMS = ["record", "bumper", "resume", "reopen", "surge in exports", "glut",
                 "oversupply", "ample", "raise forecast", "upgrade", "ease", "lift",
                 "increase output", "strong harvest", "abundant", "lifted",
                 "weak demand", "lowered", "improved", "fell",
                 "recolta record", "productie record", "ieftin", "scad preturile", "pretul scade", "scaderea",
                 "abundent", "excedent", "reluare", "redeschide", "productie mare"]
# Magnitude cues: how strongly a report signals the size of the development.
STRONG_CUES = ["major", "severe", "dramatic", "shock", "massive", "sharp", "sharply", "significant",
               "marked", "plunge", "soar", "collapse",
               "puternic", "semnificativ", "brusc", "masiv"]
WEAK_CUES = ["limited", "modest", "slight", "slightly", "minor", "small", "marginal", "little",
             "usor", "moderat", "limitat", "mic"]
RISK_EVENT_TYPES = {"logistics_disruption", "military_or_security_incident",
                    "export_restriction", "import_restriction", "production_disruption",
                    "weather_event"}

AGENCY_PATTERNS = {
    "Reuters": [r"\(Reuters\)", r"\bReuters\b\s*[-–—]", r"Thomson Reuters"],
    "Dow Jones": [r"Dow Jones Newswires", r"\(Dow Jones\)", r"MarketWatch"],
    "Bloomberg": [r"\bBloomberg\b"],
    "AP": [r"\(AP\)", r"Associated Press"],
    "AFP": [r"\bAFP\b", r"Agence France-Presse"],
    "Agerpres": [r"\bAgerpres\b"],
    "Interfax": [r"\bInterfax\b"],
}

# --- Decision matrix: (category, direction) -> decision area, action -----------
DECISION_MATRIX = {
    ("logistics", "bullish"): ("Transport", "Secure freight and port capacity early; consider holding stock."),
    ("logistics", "bearish"): ("Transport", "Logistics easing: normal shipment scheduling; review storage costs."),
    ("geopolitics", "bullish"): ("Hedging", "Raise hedge ratio; risk premium likely; defer forward sales."),
    ("geopolitics", "bearish"): ("Hedging", "Risk premium may fade; consider forward sales at current levels."),
    ("production", "bullish"): ("Procurement", "Supply tightening: accelerate procurement from farmers."),
    ("production", "bearish"): ("Sales", "Larger supply expected: accelerate sales, avoid long inventory."),
    ("policy", "bullish"): ("Export", "Restrictions elsewhere: evaluate export opportunities, hold stock."),
    ("policy", "bearish"): ("Sales", "Policy easing adds supply: price exposure downward; hedge inventory."),
    ("trade", "bullish"): ("Export", "Demand firming: prioritise export tenders and FOB offers."),
    ("trade", "bearish"): ("Sales", "Weak demand: reduce inventory exposure, hedge unsold stock."),
    ("opportunity", "bullish"): ("Strategy", "Monitor commercial opening; evaluate contracts/capacity."),
    ("opportunity", "bearish"): ("Strategy", "Competitive capacity added: review margin assumptions."),
}

USER_AGENT = "GrainIntel-ResearchPrototype/0.1 (academic research)"


import functools as _ft
import re as _re
import unicodedata as _ud


def fold(text: str) -> str:
    """Lower-case and strip diacritics (ș/ş -> s, ț/ţ -> t, ă/â -> a, î -> i)."""
    t = _ud.normalize("NFKD", text or "")
    return "".join(ch for ch in t if not _ud.combining(ch)).lower()


@_ft.lru_cache(maxsize=256)
def _pattern(terms: tuple) -> "_re.Pattern":
    parts = []
    for w in terms:
        w = fold(w)
        e = _re.escape(w)
        parts.append(e + (r"\w{0,4}" if len(w) >= 5 else r"(?:s|es|ed|ned|ning|ing)?"))
    return _re.compile(r"\b(?:" + "|".join(sorted(parts, key=len, reverse=True)) + r")\b")


def count_terms(folded_text: str, terms) -> int:
    """Occurrences of any of `terms` in already-folded text (word-boundary aware)."""
    return len(_pattern(tuple(terms)).findall(folded_text)) if terms else 0
