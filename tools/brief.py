"""Morning brief: weather, today's agenda, reminders left today and three headlines.

PDF p.14 ("weather today", "morning brief"). One short, speakable paragraph built from the existing tools'
own functions (``tools.weather_news``, ``tools.calendar``, ``scheduler``); nothing here goes through
``safety.execute`` again, because ``morning_brief`` itself is the gated call.

* The four parts run in parallel on daemon threads with one time budget (``brief.budget_s``, default 6 s).
  A part that fails, is offline or is still running when the budget ends says "... unavailable" and the rest
  of the brief is still delivered. A late network call is simply abandoned (weather_news caches what it gets).
* Private: event titles and reminder names are in ``local_view`` only. ``cloud_view`` is counts only.
* Headlines are untrusted text from the internet, so the tool taints the task (``taints=True``).
"""
from __future__ import annotations

import logging
import re
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.brief")

BUDGET_S = 6.0                  # whole brief, all parts together (brief.budget_s overrides)
HEADLINES = 3
MAX_EVENTS = 5                  # spoken; the rest is "and N more"
MAX_REMINDERS = 3
HEADLINE_CHARS = 90
TITLE_CHARS = 60
_DROP_WEATHER = ("feels like", "humidity", "wind")          # keeps the spoken weather line short
_NEWS_LINE = re.compile(r"^\s*\d+\.\s+(?P<title>.+?)(?:\s+\((?P<src>[^()]{1,60})\))?\s*$")
_UNAVAILABLE = object()


def _now() -> datetime:
    return datetime.now()


def _settings() -> tuple[float, int]:
    try:
        cfg = config.load_config().get("brief") or {}
        budget = float(cfg.get("budget_s", BUDGET_S))
        n = int(cfg.get("headlines", HEADLINES))
    except Exception:
        budget, n = BUDGET_S, HEADLINES
    return max(0.5, min(budget, 30.0)), max(0, min(n, 5))


def _trim(text: str, limit: int) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(t) <= limit:
        return t
    cut = t[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or t[:limit]) + "..."


def _clock(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


# ------------------------------------------------------------------ the four parts (each may raise)

def weather_part() -> Optional[str]:
    """Short weather line for the default city, or None when the weather tool could not get it."""
    from tools import weather_news

    res = weather_news.get_weather("")
    if not res.ok:
        return None
    parts = [p.strip() for p in res.cloud_view.strip().rstrip(".").split(", ")]
    keep = [p for p in parts if p and not p.lower().startswith(_DROP_WEATHER)]
    return ", ".join(keep or parts) + "."


def agenda_part() -> list[str]:
    """Today's events as 'time title' strings: all-day events first, then by start time."""
    from tools import calendar as cal

    d = datetime.combine(cal._today(), datetime.min.time())
    occ = cal._events_between(d, d + timedelta(days=1))
    items = []
    for start, _end, row in sorted(occ, key=lambda o: (not o[2]["all_day"], o[0], o[2]["id"])):
        when = "all day" if row["all_day"] else _clock(start)
        items.append(f"{when} {_trim(row['title'], TITLE_CHARS)}")
    return items


def reminders_part(now: Optional[datetime] = None) -> Optional[list[str]]:
    """Reminders, timers and alarms still due today, or None when the scheduler is not running.

    Never starts the scheduler (``scheduler.list_jobs`` would): main starts it at launch."""
    import scheduler

    if not scheduler.is_running():
        return None
    now = now or _now()
    end = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    items = []
    for job in scheduler.list_jobs():
        nxt = job.get("next_run")
        if nxt is None or not (now <= nxt < end):
            continue
        items.append(f"{_clock(nxt)} {_trim(job.get('name') or 'reminder', TITLE_CHARS)}")
    return items


def news_part(n: int = HEADLINES) -> Optional[list[str]]:
    """Up to n headline titles (source names dropped), or None when the news could not be fetched."""
    if n <= 0:
        return []
    from tools import weather_news

    res = weather_news.get_news(None, n)
    if not res.ok:
        return None
    out = []
    for line in res.cloud_view.splitlines():
        m = _NEWS_LINE.match(line)
        if not m:
            continue                                    # the "untrusted text" banner line
        title, src = m.group("title").strip(), (m.group("src") or "").strip()
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3].rstrip()     # Google News titles end in " - Source"
        if title:
            out.append(_trim(title, HEADLINE_CHARS))
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------------ parallel gather with one budget

def gather(parts: dict[str, Callable[[], Any]], budget_s: float) -> dict[str, Any]:
    """Run each part on its own daemon thread; whatever has not finished (or raised) by the deadline is
    ``_UNAVAILABLE``. Daemon threads: a hung network call can never keep the app from quitting."""
    results: dict[str, Any] = {}
    lock = threading.Lock()

    def runner(key: str, fn: Callable[[], Any]) -> None:
        try:
            value = fn()
        except Exception as e:                          # one broken part never breaks the brief
            log.warning("morning brief: %s failed (%s)", key, type(e).__name__)
            value = _UNAVAILABLE
        with lock:
            results[key] = value

    threads = [threading.Thread(target=runner, args=(k, f), name=f"zynx-brief-{k}", daemon=True)
               for k, f in parts.items()]
    deadline = time.monotonic() + budget_s
    for t in threads:
        t.start()
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
    with lock:
        snap = dict(results)
    late = [k for k in parts if k not in snap]
    if late:
        log.info("morning brief: %s not ready within %.1f s", ", ".join(late), budget_s)
    return {k: snap.get(k, _UNAVAILABLE) for k in parts}


# ------------------------------------------------------------------ wording

def _greeting(now: datetime) -> str:
    return "Good morning." if now.hour < 12 else "Good afternoon." if now.hour < 17 else "Good evening."


def _list(items: list[str], limit: int) -> str:
    shown = items[:limit]
    more = len(items) - len(shown)
    return ", ".join(shown) + (f", and {more} more" if more > 0 else "")


def compose(now: datetime, weather: Any, agenda: Any, reminders: Any, news: Any) -> tuple[str, str]:
    """(local_view, cloud_view). local_view is one speakable paragraph; cloud_view is counts only."""
    def ok(v: Any) -> bool:
        return v is not _UNAVAILABLE and v is not None

    s = [_greeting(now)]
    s.append(weather if ok(weather) else "Weather unavailable.")
    if not ok(agenda):
        s.append("Calendar unavailable.")
    elif not agenda:
        s.append("Nothing on your calendar today.")
    else:
        s.append(f"Today: {_list(agenda, MAX_EVENTS)}.")
    if not ok(reminders):
        s.append("Reminders unavailable.")
    elif not reminders:
        s.append("No reminders left today.")
    else:
        s.append(f"Reminders: {_list(reminders, MAX_REMINDERS)}.")
    if not ok(news):
        s.append("Headlines unavailable.")
    elif news:
        s.append("Headlines: " + "; ".join(h if h.endswith("...") else h.rstrip(".") for h in news) + ".")
    local = " ".join(s)

    def count(v: Any, word: str, tail: str, missing: str) -> str:
        if not ok(v):
            return f"{missing} unavailable"
        return f"{len(v)} {word}{'s' if len(v) != 1 else ''}{tail}"

    cloud = (f"Morning brief ready: weather {'ok' if ok(weather) else 'unavailable'}, "
             f"{count(agenda, 'event', ' today', 'calendar')}, "
             f"{count(reminders, 'reminder', ' left today', 'reminders')}, {count(news, 'headline', '', 'headlines')}.")
    return local, cloud


def spoken_parts(text: str, limit: int = 200) -> list[str]:
    """The brief as separate sentences for TTS (tts.py cuts one utterance at about 200 characters), so a speaker
    can queue them one by one. A sentence longer than ``limit`` is cut at a word boundary."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z])", str(text or "")) if p.strip()]
    return [_trim(p, limit) for p in parts]


# ------------------------------------------------------------------ the tool

def build(now: Optional[datetime] = None) -> tuple[bool, str, str]:
    """(ok, local_view, cloud_view). ok is False only when every part was unavailable."""
    budget, n = _settings()
    now = now or _now()
    got = gather({
        "weather": weather_part,
        "agenda": agenda_part,
        "reminders": lambda: reminders_part(now),
        "news": lambda: news_part(n),
    }, budget)
    local, cloud = compose(now, got["weather"], got["agenda"], got["reminders"], got["news"])
    any_ok = any(v is not _UNAVAILABLE and v is not None for v in got.values())
    return any_ok, local, cloud


@tool("morning_brief", tier=Tier.SAFE, group="brief", private=True, taints=True)
def morning_brief() -> ToolResult:
    """Morning brief: weather, today's agenda, reminders left today and three headlines."""
    ok, local, cloud = build()
    if not ok:
        return ToolResult(False, "I couldn't put the brief together (calendar, reminders, weather and news "
                                 "were all unavailable).", local_view=local)
    return ToolResult(True, cloud, local_view=local)
