"""Deterministic calendar, monetary, and response-verification fact extractor (< 0.5 ms CPU).

Completely task-agnostic and domain-general:
- Extracts ISO, natural-language, and MM/DD/YYYY dates with weekdays, exact calendar/business-day intervals,
  and explicit +/- N day offsets when mentioned in text.
- Computes count, sum, min, max, and deltas for monetary amounts in a shared currency.
- Computes exact sentence/word/list/line-item/citation counts when a structured `{request, response}` dict is passed.
- Returns `None` when nothing numeric/temporal/verifiable is detected to avoid adding noise to simple routing tasks.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
MON_PAT = "|".join(sorted(MONTHS, key=len, reverse=True))
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

RE_ISO = re.compile(r"\b(19\d{2}|20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
RE_MDY_TEXT = re.compile(rf"\b({MON_PAT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(19\d{{2}}|20\d{{2}})\b", re.I)
RE_DMY_TEXT = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MON_PAT})\.?,?\s+(19\d{{2}}|20\d{{2}})\b", re.I)
RE_SLASH = re.compile(r"\b(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/(19\d{2}|20\d{2})\b")
RE_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")
RE_MD_NOYEAR = re.compile(rf"\b({MON_PAT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*,?\s*(?:19|20)\d{{2}})", re.I)
RE_DM_NOYEAR = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MON_PAT})\.?\b(?!\s*,?\s*(?:19|20)\d{{2}})", re.I)
RE_TS_ISO = re.compile(
    r"\b(19\d{2}|20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])[T\s]"
    r"([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?"
    r"(?:\s*(Z|UTC\s*[+-]\d{1,2}(?::\d{2})?|[+-]\d{2}:?\d{2}))?\b",
    re.I,
)
RE_TS_TIME_TZ = re.compile(
    r"\b([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\s*(Z|UTC\s*[+-]\d{1,2}(?::\d{2})?)\b",
    re.I,
)
RE_OFFSET = re.compile(
    r"\b(?:within|after|before|prior to|net|at least|up to|for|plus|minus)?\s*(\d{1,3})\s+"
    r"(calendar\s+days?|business\s+days?|working\s+days?|days?)\b",
    re.I,
)
RE_CURRENCY = re.compile(
    r"(?:([$€£¥])\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?))"
    r"|(?:(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s*(USD|EUR|GBP|CAD|AUD|CHF)\b)"
)

AMOUNT_LINE = re.compile(
    r"(?:[$€£¥]\s*([\d,]+(?:\.\d{1,2})?)|([\d,]+(?:\.\d{1,2})?)\s*(?:EUR|USD|GBP|CAD|AUD|CHF)\b)"
)
CONTRACTION = re.compile(r"\b\w+n't\b|\b\w+'(?:re|ll|ve|d)\b|\b(?:it|he|she|that|there|what)'s\b")
NUMBERED = re.compile(r"^\d+\. ")
DASHED = re.compile(r"^- ")
QUOTED = re.compile(r"\"([^\"\n]{3,200})\"")


def _safe_date(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def _num_or_none(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _fmt_num(v: float) -> str:
    return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.2f}"


def _int_or_none(s: str) -> int | None:
    try:
        return int(s.replace(",", ""))
    except ValueError:
        return None


def _overlaps(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    s0, e0 = span
    return any(s0 < e1 and s1 < e0 for s1, e1 in spans)


def extract_dates(text: str, *, anchor_year: int | None = None) -> list[dt.date]:
    found: list[tuple[int, dt.date]] = []
    used_spans: list[tuple[int, int]] = []
    for m in RE_ISO.finditer(text):
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            found.append((m.start(), d))
            used_spans.append(m.span())
    for m in RE_MDY_TEXT.finditer(text):
        d = _safe_date(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2)))
        if d:
            found.append((m.start(), d))
            used_spans.append(m.span())
    for m in RE_DMY_TEXT.finditer(text):
        d = _safe_date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
        if d:
            found.append((m.start(), d))
            used_spans.append(m.span())
    for m in RE_SLASH.finditer(text):
        d = _safe_date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
        if d:
            found.append((m.start(), d))
            used_spans.append(m.span())

    # Resolve yearless Month DD / DD Month only when an unambiguous single anchor year exists
    years = {int(y) for y in RE_YEAR.findall(text)}
    eff_year = next(iter(years)) if len(years) == 1 else (anchor_year if not years else None)
    if eff_year is not None:
        for m in RE_MD_NOYEAR.finditer(text):
            if _overlaps(m.span(), used_spans):
                continue
            mon_raw = m.group(1)
            if mon_raw.lower() == "may" and mon_raw != "May":
                continue
            d = _safe_date(eff_year, MONTHS[mon_raw.lower()], int(m.group(2)))
            if d:
                found.append((m.start(), d))
                used_spans.append(m.span())
        for m in RE_DM_NOYEAR.finditer(text):
            if _overlaps(m.span(), used_spans):
                continue
            mon_raw = m.group(2)
            if mon_raw.lower() == "may" and mon_raw != "May":
                continue
            d = _safe_date(eff_year, MONTHS[mon_raw.lower()], int(m.group(1)))
            if d:
                found.append((m.start(), d))
                used_spans.append(m.span())

    found.sort(key=lambda x: x[0])
    seen: set[dt.date] = set()
    out: list[dt.date] = []
    for _, d in found:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _parse_tz_offset(tz_str: str | None) -> dt.timezone | None:
    if not tz_str:
        return None
    s = tz_str.strip().upper().replace(" ", "")
    if s == "Z":
        return dt.timezone.utc
    if s.startswith("UTC"):
        s = s[3:]
    sign = 1 if s.startswith("+") else -1
    s = s[1:]
    if ":" in s:
        h_s, m_s = s.split(":", 1)
        hh, mm = int(h_s), int(m_s)
    elif len(s) == 4:
        hh, mm = int(s[:2]), int(s[2:])
    else:
        hh, mm = int(s), 0
    if hh > 14 or mm > 59:
        return None
    return dt.timezone(dt.timedelta(hours=sign * hh, minutes=sign * mm))


def extract_timestamps(text: str) -> list[tuple[str, dt.datetime]]:
    """Extract explicit ISO/UTC timestamps; returns list of (label, datetime)."""
    raw: list[tuple[int, str, dt.datetime]] = []
    used_spans: list[tuple[int, int]] = []
    for m in RE_TS_ISO.finditer(text):
        y, mo, da = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6) or 0)
        tz = _parse_tz_offset(m.group(7))
        try:
            ts = dt.datetime(y, mo, da, hh, mm, ss, tzinfo=tz)
        except ValueError:
            continue
        raw.append((m.start(), m.group(0).strip(), ts))
        used_spans.append(m.span())

    if not raw:
        for m in RE_TS_TIME_TZ.finditer(text):
            if _overlaps(m.span(), used_spans):
                continue
            hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
            tz = _parse_tz_offset(m.group(4))
            if tz is None:
                continue
            try:
                ts = dt.datetime(2000, 1, 1, hh, mm, ss, tzinfo=tz)
            except ValueError:
                continue
            raw.append((m.start(), m.group(0).strip(), ts))
            used_spans.append(m.span())

    if len(raw) < 2:
        return []
    # Require consistent timezone awareness (all aware or all naive)
    aware = [r[2].tzinfo is not None for r in raw]
    if any(aware) and not all(aware):
        raw = [r for r in raw if r[2].tzinfo is not None]
    if len(raw) < 2:
        return []
    raw.sort(key=lambda x: x[0])
    seen: set[dt.datetime] = set()
    out: list[tuple[str, dt.datetime]] = []
    for _, lbl, ts in raw:
        norm = ts.astimezone(dt.timezone.utc) if ts.tzinfo is not None else ts
        if norm not in seen:
            seen.add(norm)
            out.append((lbl, norm))
    return out[:6]


def business_days_between(a: dt.date, b: dt.date) -> int:
    """Signed Mon-Fri business days from `a` to `b`."""
    if a == b:
        return 0
    sign = 1 if b > a else -1
    lo, hi = (a, b) if b > a else (b, a)
    full_weeks, rem = divmod((hi - lo).days, 7)
    bd = full_weeks * 5
    wd = lo.weekday()
    for i in range(1, rem + 1):
        if (wd + i) % 7 < 5:
            bd += 1
    return sign * bd


def add_business_days(d: dt.date, n: int) -> dt.date:
    step = 1 if n >= 0 else -1
    left = abs(n)
    cur = d
    while left > 0:
        cur += dt.timedelta(days=step)
        if cur.weekday() < 5:
            left -= 1
    return cur


def extract_currencies(text: str) -> dict[str, list[float]]:
    by_cur: dict[str, list[float]] = {}
    for m in RE_CURRENCY.finditer(text):
        if m.group(1):
            cur = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}[m.group(1)]
            raw = m.group(2)
        else:
            raw, cur = m.group(3), m.group(4).upper()
        try:
            by_cur.setdefault(cur, []).append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return by_cur


def _fmt_money(v: float) -> str:
    return f"{v:,.0f}" if abs(v - round(v)) < 1e-6 else f"{v:,.2f}"


def response_verification_facts(request: str, response: str) -> str:
    lines = [l for l in response.split("\n") if l.strip()]
    special = [i for i, l in enumerate(lines) if l.startswith(("Line items:", "Total:")) or NUMBERED.match(l) or DASHED.match(l)]
    quoted = {q.strip() for q in QUOTED.findall(request)}
    prose = [
        l for i, l in enumerate(lines)
        if i not in special and l not in quoted
        and not (i == 0 and len(lines) > 1 and len(l.split()) <= 8 and not re.search(r"[.!?]$", l))
    ]
    sentences = sum(len([s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", l.strip()) if s.strip()]) for l in prose)
    words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", " ".join(prose)))
    first = lines[0] if lines else ""
    first_words = re.findall(r"[A-Za-z][A-Za-z']*", first)
    lower = [w for w in first_words if w[0].islower()]
    li = next((l for l in lines if l.startswith("Line items:")), "")
    amounts = [a for a in (_num_or_none(m.group(1) or m.group(2)) for m in AMOUNT_LINE.finditer(li)) if a is not None]
    total = next((l for l in lines if l.startswith("Total:")), "")
    m = re.search(r"([\d,]+(?:\.\d{1,2})?)", total)
    stated = _num_or_none(m.group(1)) if m else None

    f = [
        f"lines of text: {len(lines)}",
        f"sentences (prose lines only): {sentences}",
        f"words (prose lines only): {words}",
        f"numbered list entries: {sum(bool(NUMBERED.match(l)) for l in lines)}",
        f"dash list entries: {sum(bool(DASHED.match(l)) for l in lines)}",
        f"first line: {'yes' if first else 'no'} | words in it: {len(first_words)} | words not capitalised: {len(lower)}",
        f"line-item amounts found: {len(amounts)} | their sum: {_fmt_num(sum(amounts)) if amounts else '—'}",
        f"'Total:' line present: {'yes' if total else 'no'} | amount stated: {_fmt_num(stated) if stated is not None else '—'}",
    ]
    if amounts and stated is not None:
        f.append(f"sum of amounts minus stated total: {_fmt_num(sum(amounts) - stated)}")
    long_dates = len(re.findall(r"\b\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4}\b", response))
    f.append(f"ISO dates (YYYY-MM-DD): {len(RE_ISO.findall(response))} | long dates (D Month YYYY): {long_dates}")
    f.append(f"contractions: {len(CONTRACTION.findall(response))}")
    quotes = [q.strip() for q in QUOTED.findall(request)]
    last = lines[-1] if lines else ""
    if quotes:
        f.append(f"last line equals a quoted line of the request: {'yes' if last in quotes else 'no'}")
        for q in quotes:
            f.append(f"quoted text found verbatim in response ({q[:40]}{'…' if len(q) > 40 else ''}): {'yes' if q in response else 'no'}")
    for w in sorted(set(re.findall(r"(?<![A-Za-z'])[A-Z][a-z]+(?: [A-Z][a-z]+)+", request))):
        f.append(f"named term from the request present in response ({w}): {'yes' if w in response else 'no'}")
    return "Exact facts computed from the response:\n" + "\n".join("- " + x for x in f)


def extract_facts(state: Any, universal: bool = True) -> str | None:
    """Return a compact deterministic facts block for `state`, or `None` when not applicable."""
    if isinstance(state, dict) and isinstance(state.get("request"), str) and isinstance(state.get("response"), str):
        return response_verification_facts(state["request"], state["response"])
    if not universal:
        return None

    text = state if isinstance(state, str) else "\n".join(f"{k}: {v}" for k, v in state.items()) if isinstance(state, dict) else str(state)
    if len(text) < 40:
        return None

    lines: list[str] = []
    dates = extract_dates(text)
    offsets: list[tuple[int, bool]] = []
    seen_off: set[tuple[int, bool]] = set()
    for m in RE_OFFSET.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= 366:
            is_biz = "business" in m.group(2).lower() or "working" in m.group(2).lower()
            if (n, is_biz) not in seen_off:
                seen_off.add((n, is_biz))
                offsets.append((n, is_biz))

    if len(dates) >= 2 or (len(dates) == 1 and offsets):
        s_dates = sorted(dates[:8])
        lines.append("Dates (chronological): " + ", ".join(f"{d.isoformat()} ({WEEKDAYS[d.weekday()]})" for d in s_dates))
        for a, b in zip(s_dates, s_dates[1:]):
            lines.append(f"Interval {a.isoformat()} -> {b.isoformat()}: {(b - a).days} calendar days ({business_days_between(a, b)} business days)")
            if len(lines) >= 8:
                break
        if len(s_dates) >= 3 and len(lines) < 9:
            a, b = s_dates[0], s_dates[-1]
            lines.append(f"Total span {a.isoformat()} -> {b.isoformat()}: {(b - a).days} calendar days ({business_days_between(a, b)} business days)")
        if offsets and len(s_dates) <= 4 and len(lines) < 11:
            n, is_biz = offsets[0]
            kind = "business" if is_biz else "calendar"
            for d in s_dates[:3]:
                fwd = add_business_days(d, n) if is_biz else d + dt.timedelta(days=n)
                bwd = add_business_days(d, -n) if is_biz else d - dt.timedelta(days=n)
                lines.append(f"{d.isoformat()} +/- {n} {kind} days: {bwd.isoformat()} / {fwd.isoformat()}")

    for cur, vals in list(extract_currencies(text).items())[:2]:
        if 2 <= len(vals) <= 12 and len(lines) < 14:
            lines.append(
                f"Monetary amounts ({cur}, n={len(vals)}): sum={_fmt_money(sum(vals))} | "
                f"min={_fmt_money(min(vals))} | max={_fmt_money(max(vals))}"
            )
            if len(vals) == 2:
                diff = vals[1] - vals[0]
                pct = (diff / vals[0] * 100.0) if vals[0] != 0 else 0.0
                lines.append(f"Difference ({cur}): {_fmt_money(vals[1])} - {_fmt_money(vals[0])} = {_fmt_money(diff)} ({pct:+.2f}%)")

    ts_list = extract_timestamps(text)
    if len(ts_list) >= 2 and len(lines) < 16:
        for (lbl_a, ts_a), (lbl_b, ts_b) in zip(ts_list, ts_list[1:]):
            hrs = (ts_b - ts_a).total_seconds() / 3600.0
            total_min = int(round(abs(hrs) * 60))
            hh_part, mm_part = divmod(total_min, 60)
            sign_s = "-" if hrs < 0 else ""
            lines.append(f"Time interval {lbl_a} -> {lbl_b}: {hrs:.2f} hours ({sign_s}{hh_part}h {mm_part}m)")
            if len(lines) >= 16:
                break

    if not lines:
        return None
    return "Computed calendar & numeric facts:\n" + "\n".join("- " + l for l in lines[:16])


def extract_question_facts(state: Any, instructions: str, universal: bool = True) -> str | None:
    """Emit compact supplemental date facts ONLY when `instructions` introduces a new date or day-offset against `state`."""
    if not universal or not instructions:
        return None
    if isinstance(state, dict) and isinstance(state.get("request"), str) and isinstance(state.get("response"), str):
        return None

    state_text = state if isinstance(state, str) else "\n".join(f"{k}: {v}" for k, v in state.items()) if isinstance(state, dict) else str(state)
    state_dates = extract_dates(state_text)
    if not state_dates:
        return None

    state_years = {int(y) for y in RE_YEAR.findall(state_text)}
    anchor_year = next(iter(state_years)) if len(state_years) == 1 else None
    q_dates = extract_dates(instructions, anchor_year=anchor_year)
    new_q_dates = [d for d in q_dates if d not in state_dates]

    state_offsets: set[tuple[int, bool]] = set()
    for m in RE_OFFSET.finditer(state_text):
        n = int(m.group(1))
        if 1 <= n <= 366:
            state_offsets.add((n, "business" in m.group(2).lower() or "working" in m.group(2).lower()))

    new_q_offsets: list[tuple[int, bool]] = []
    for m in RE_OFFSET.finditer(instructions):
        n = int(m.group(1))
        if 1 <= n <= 366:
            key = (n, "business" in m.group(2).lower() or "working" in m.group(2).lower())
            if key not in state_offsets and key not in new_q_offsets:
                new_q_offsets.append(key)

    lines: list[str] = []
    for qd in new_q_dates[:2]:
        for sd in sorted(state_dates[:4]):
            lines.append(
                f"Interval {sd.isoformat()} ({WEEKDAYS[sd.weekday()]}) -> {qd.isoformat()} ({WEEKDAYS[qd.weekday()]}): "
                f"{(qd - sd).days} calendar days ({business_days_between(sd, qd)} business days)"
            )
            if len(lines) >= 4:
                break
        if len(lines) >= 4:
            break

    if new_q_offsets and len(state_dates) <= 4 and len(lines) < 6:
        n, is_biz = new_q_offsets[0]
        kind = "business" if is_biz else "calendar"
        for sd in sorted(state_dates[:3]):
            fwd = add_business_days(sd, n) if is_biz else sd + dt.timedelta(days=n)
            bwd = add_business_days(sd, -n) if is_biz else sd - dt.timedelta(days=n)
            lines.append(f"{sd.isoformat()} +/- {n} {kind} days: {bwd.isoformat()} / {fwd.isoformat()}")
            if len(lines) >= 6:
                break

    if not lines:
        return None
    return "Additional date facts from question:\n" + "\n".join("- " + l for l in lines[:6])
