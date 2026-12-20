"""Symbol resolution for NSE and BSE (Yahoo Finance tickers) and known corporate actions."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

INDEX_ALIASES = {
    "nifty": ("^NSEI", "NSE", "Nifty 50"), "nifty50": ("^NSEI", "NSE", "Nifty 50"),
    "nifty 50": ("^NSEI", "NSE", "Nifty 50"), "^nsei": ("^NSEI", "NSE", "Nifty 50"),
    "sensex": ("^BSESN", "BSE", "BSE Sensex"), "bse sensex": ("^BSESN", "BSE", "BSE Sensex"),
    "^bsesn": ("^BSESN", "BSE", "BSE Sensex"),
    "banknifty": ("^NSEBANK", "NSE", "Nifty Bank"), "bank nifty": ("^NSEBANK", "NSE", "Nifty Bank"),
    "nifty bank": ("^NSEBANK", "NSE", "Nifty Bank"), "^nsebank": ("^NSEBANK", "NSE", "Nifty Bank"),
    # sector indices (NSE)
    "nifty it": ("^CNXIT", "NSE", "Nifty IT"), "^cnxit": ("^CNXIT", "NSE", "Nifty IT"),
    "nifty pharma": ("^CNXPHARMA", "NSE", "Nifty Pharma"), "^cnxpharma": ("^CNXPHARMA", "NSE", "Nifty Pharma"),
    "nifty auto": ("^CNXAUTO", "NSE", "Nifty Auto"), "^cnxauto": ("^CNXAUTO", "NSE", "Nifty Auto"),
    "nifty fmcg": ("^CNXFMCG", "NSE", "Nifty FMCG"), "^cnxfmcg": ("^CNXFMCG", "NSE", "Nifty FMCG"),
    "nifty metal": ("^CNXMETAL", "NSE", "Nifty Metal"), "^cnxmetal": ("^CNXMETAL", "NSE", "Nifty Metal"),
    "nifty psu bank": ("^CNXPSUBANK", "NSE", "Nifty PSU Bank"), "^cnxpsubank": ("^CNXPSUBANK", "NSE", "Nifty PSU Bank"),
}
STOCK_ALIASES = {   # common names -> exchange symbol (without suffix)
    "tata motors": "TMPV", "tatamotors": "TMPV", "tata motors pv": "TMPV", "tmpv": "TMPV",
    "tata motors passenger vehicles": "TMPV",
    "tata motors cv": "TMCV", "tmcv": "TMCV", "tata motors commercial vehicles": "TMCV",
    "reliance": "RELIANCE", "reliance industries": "RELIANCE",
    "infosys": "INFY", "tcs": "TCS", "hdfc bank": "HDFCBANK", "icici bank": "ICICIBANK", "sbi": "SBIN",
    "state bank of india": "SBIN", "bharti airtel": "BHARTIARTL", "airtel": "BHARTIARTL", "l&t": "LT",
    "larsen": "LT", "larsen & toubro": "LT", "itc": "ITC", "hul": "HINDUNILVR", "hindustan unilever": "HINDUNILVR",
    "tata consultancy services": "TCS", "hdfc": "HDFCBANK", "icici": "ICICIBANK",
}
DISPLAY = {"TMPV": "Tata Motors PV (TMPV)", "TMCV": "Tata Motors CV (TMCV)", "RELIANCE": "Reliance Industries",
           "INFY": "Infosys", "HDFCBANK": "HDFC Bank", "ICICIBANK": "ICICI Bank", "SBIN": "State Bank of India",
           "TCS": "TCS", "BHARTIARTL": "Bharti Airtel", "LT": "Larsen & Toubro", "ITC": "ITC", "HINDUNILVR": "Hindustan Unilever"}
BENCHMARK = {"NSE": ("^NSEI", "Nifty 50"), "BSE": ("^BSESN", "BSE Sensex")}

# Known corporate actions that break the raw price series (date = first session at the new price basis)
CORPORATE_ACTIONS = {
    "TMPV": [("2025-10-14", "Demerger of the commercial-vehicle business (record date 14 Oct 2025); "
                            "TATAMOTORS renamed TMPV from 24 Oct 2025")],
}
NOTES = {
    "TMPV": "Tata Motors was split in Oct 2025. TMPV (passenger vehicles + JLR) carries the old TATAMOTORS "
            "history; the CV business listed separately as TMCV on 12 Nov 2025 (too little history for a "
            "10-year test).",
    "TMCV": "Listed 12 Nov 2025 - only about one year of history, so a 10-year test is not possible.",
}


@dataclass
class Instrument:
    key: str                  # file-safe id, e.g. NIFTY50, TMPV_NSE
    ticker: str               # Yahoo ticker
    name: str
    exchange: str             # NSE | BSE
    kind: str                 # index | stock
    benchmark: str | None     # Yahoo ticker of benchmark index (stocks only)
    benchmark_name: str | None
    corporate_actions: list = field(default_factory=list)
    note: str = ""


def resolve(query: str, exchange: str = "NSE") -> Instrument:
    q = query.strip().lower()
    exchange = exchange.upper()
    if q in INDEX_ALIASES:
        t, ex, name = INDEX_ALIASES[q]
        key = re.sub(r"[^A-Z0-9]", "", name.upper())
        return Instrument(key, t, name, ex, "index", None, None)
    sym = STOCK_ALIASES.get(q, query.strip().upper())
    if sym.endswith(".NS"):
        sym, exchange = sym[:-3], "NSE"
    elif sym.endswith(".BO"):
        sym, exchange = sym[:-3], "BSE"
    suffix = ".NS" if exchange == "NSE" else ".BO"
    bench, bname = BENCHMARK[exchange]
    return Instrument(f"{sym}_{exchange}", sym + suffix, DISPLAY.get(sym, sym), exchange, "stock", bench, bname,
                      CORPORATE_ACTIONS.get(sym, []), NOTES.get(sym, ""))
