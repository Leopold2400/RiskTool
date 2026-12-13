"""SEC Company Facts API ingestion of annual US GAAP statements."""

import json
import re
from collections import defaultdict
from datetime import date
from decimal import Decimal
from threading import Lock
from time import monotonic, sleep

import requests

from .model import BALANCE, TAGS, Fact

_lock = Lock()
_last = 0.0


def download(cik: str, contact: str) -> bytes:
    """Identify the requester and serialize requests within this process."""
    if not re.fullmatch(r"[0-9]{1,10}", cik) or not int(cik):
        raise ValueError("Enter a numeric SEC CIK.")
    if (
        not re.fullmatch(r"[ -~]+ [^\s@]+@[^\s@]+\.[^\s@]+", contact)
        or not contact.isascii()
    ):
        raise ValueError(
            "Enter an identifying name and contact email for SEC requests."
        )
    global _last
    with _lock:
        sleep(max(0.0, _last + 0.25 - monotonic()))
        _last = monotonic()
        response = requests.get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json",
            headers={"User-Agent": f"FinancialStatementIntelligence {contact}"},
            timeout=30,
        )
        response.raise_for_status()
        return response.content


def company_facts(content: bytes, years: int = 5) -> list[Fact]:
    """Anchor filings to the most recent annual duration in each accession."""
    if years < 1:
        raise ValueError("Provide at least one year.")
    doc = json.loads(content, parse_float=Decimal)
    cik = str(doc["cik"]).zfill(10)
    gaap = doc["facts"]["us-gaap"]
    grouped = defaultdict(list)
    ends = {}
    for concept, tags in TAGS.items():
        for tag in tags:
            for unit, items in gaap.get(tag, {}).get("units", {}).items():
                if not re.fullmatch("[A-Z]{3}", unit):
                    continue
                for item in items:
                    if (
                        item.get("form") not in {"10-K", "10-K/A"}
                        or item.get("fp") != "FY"
                    ):
                        continue
                    end = date.fromisoformat(item["end"])
                    start = (
                        date.fromisoformat(item["start"]) if item.get("start") else None
                    )
                    acc = item["accn"]
                    if concept in BALANCE:
                        if start:
                            continue
                    elif start and 330 <= (end - start).days + 1 <= 380:
                        ends[acc] = max(ends.get(acc, end), end)
                    else:
                        continue
                    grouped[acc].append((concept, tag, unit, item, start, end))
    selected = sorted(set(ends.values()))[-years:]
    candidates = defaultdict(list)
    for acc, end in ends.items():
        if end not in selected:
            continue
        for concept, tag, unit, item, start, reported in grouped[acc]:
            if reported != end:
                continue
            fact = Fact(
                company=doc["entityName"],
                cik=cik,
                concept=concept,
                start=start,
                end=end,
                currency=unit,
                unit=unit,
                raw=item["val"],
                origin="SEC",
                reference=tag,
                source=f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{acc}-index.html",
                accession=acc,
                form=item["form"],
                filed=item["filed"],
                fiscal_year=item["fy"],
                status="reported",
            )
            candidates[end, unit, concept].append(fact)
    output = []
    for (_, _, concept), items in candidates.items():
        # A newer amendment wins. Resolve aliases by explicit taxonomy preference.
        latest = max(f.filed for f in items)
        current = [f for f in items if f.filed == latest]
        tag = next(t for t in TAGS[concept] if any(f.reference == t for f in current))
        output.extend(dict.fromkeys(f for f in current if f.reference == tag))
    if not output:
        raise ValueError(
            "No matching annual US GAAP 10-K facts. Check the filing type and taxonomy."
        )
    return output
