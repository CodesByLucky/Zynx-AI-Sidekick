"""Router: pure Python, no AI, no network, a few milliseconds.

Three jobs (PDF p.6):
  1. match the text against ~30 fixed patterns -> a "rule" route naming one tool + args
  2. otherwise classify the task as private (local model only) or planning (cloud planner)
  3. pick one or two tool groups, so a model only ever sees the schemas it needs

Rule routes still go through safety.execute() in the core loop. The router never runs a tool.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Optional

log = logging.getLogger("zynx.router")


@dataclass
class Route:
    kind: str                      # "rule" | "brain" | "reject"
    tool: str | None = None        # rule: tool name
    args: dict = field(default_factory=dict)   # rule: tool args. reject: {"reason": "..."}
    private: bool = False          # brain: local model only, never cloud
    groups: list[str] = field(default_factory=list)   # brain: tool groups to expose


# ------------------------------------------------------------------ text clean-up

_PREFIX = re.compile(
    # "jarvis" stays accepted: the pretrained wake model (and so the spoken phrase) is still "hey jarvis"
    r"^(?:(?:hey|hi|ok|okay|yo)[ ,]+)?(?:(?:zynx|jarvis)[ ,:]*)?"
    r"(?:(?:please|pls|kindly|can you|could you|would you|will you|can u|i want you to|i'd like you to|"
    r"i want to|i need you to|go ahead and|just)\s+)*"
)
_SUFFIX = re.compile(r"(?:\s+(?:please|pls|for me|right now|now|thanks|thank you))+$")
_PREFIX_I = re.compile(_PREFIX.pattern, re.IGNORECASE)
_SUFFIX_I = re.compile(_SUFFIX.pattern, re.IGNORECASE)


def clean(text: str, keep_case: bool = False) -> str:
    """Lowercase, drop the wake word / politeness / trailing punctuation. ``keep_case`` keeps the owner's capitals (used only to
    recover the text of a note; every rule still matches the lower-case form)."""
    t = (text or "").replace("\u2019", "'").replace("\u2018", "'")
    t = t if keep_case else t.lower()
    # invisible format characters (a byte-order mark from a pipe, zero-width spaces and direction marks from pasted
    # text) would make every rule miss and send a private question to the planner
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf").strip()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"^[\s,.:;!?-]+|[\s,.:;!?]+$", "", t)
    prefix, suffix = (_PREFIX_I, _SUFFIX_I) if keep_case else (_PREFIX, _SUFFIX)
    for _ in range(2):
        t = prefix.sub("", t).strip()
        t = suffix.sub("", t).strip()
        t = re.sub(r"[\s,.:;!?]+$", "", t)
    return t


_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_ONES_RE = "|".join(sorted((k for k in _ONES), key=len, reverse=True))
_TENS_RE = "|".join(_TENS)
_COMPOUND = re.compile(rf"\b({_TENS_RE})[\s-]+({'|'.join(k for k in _ONES if 1 <= _ONES[k] <= 9)})\b")
_HUNDRED = re.compile(r"\b(?:(?:one|a)\s+)?hundred\b")
_TENS_ALONE = re.compile(rf"\b({_TENS_RE})\b")
_ONES_ALONE = re.compile(rf"\b({_ONES_RE})\b")


def words_to_digits(text: str) -> str:
    """'set volume to twenty five' -> 'set volume to 25'. Only used for the numeric rules."""
    t = _COMPOUND.sub(lambda m: str(_TENS[m.group(1)] + _ONES[m.group(2)]), text)
    t = _HUNDRED.sub("100", t)
    t = _TENS_ALONE.sub(lambda m: str(_TENS[m.group(1)]), t)
    t = _ONES_ALONE.sub(lambda m: str(_ONES[m.group(1)]), t)
    return t


# ------------------------------------------------------------------ rule table
# Each rule: (name, compiled regex, use_numbers, builder(match) -> (tool, args) | None)
# use_numbers=True matches against the text with spoken numbers turned into digits.

_Builder = Callable[["re.Match[str]"], Optional[tuple[str, dict]]]
_RULES: list[tuple[str, "re.Pattern[str]", bool, _Builder]] = []


def _rule(name: str, pattern: str, numbers: bool = False) -> Callable[[_Builder], _Builder]:
    rx = re.compile(pattern)

    def deco(fn: _Builder) -> _Builder:
        _RULES.append((name, rx, numbers, fn))
        return fn

    return deco


def _simple(name: str, pattern: str, tool: str, args: Optional[dict] = None, numbers: bool = False) -> None:
    fixed = dict(args or {})
    _RULES.append((name, re.compile(pattern), numbers, lambda m, _t=tool, _a=fixed: (_t, dict(_a))))


def _level(m: "re.Match[str]") -> int:
    return max(0, min(100, int(m.group("n"))))


_PCT = r"(?:\s*%|\s+percent|\s+per cent)?"

# ---- system: volume, mute, brightness, lock, sleep
@_rule("volume", rf"^(?:set |change |turn |put |make )?(?:the |my )?(?:master |system )?volume(?: to| at| on| of)?\s*(?P<n>\d{{1,3}}){_PCT}$", True)
def _volume(m):
    return "set_volume", {"level": _level(m)}


@_rule("volume_to", rf"^(?:set|turn|put|change) (?:the |my )?(?:sound|audio|speakers?) (?:to|at)\s*(?P<n>\d{{1,3}}){_PCT}$", True)
def _volume2(m):
    return "set_volume", {"level": _level(m)}


_simple("volume_max", r"^(?:(?:set |turn |put )?(?:the )?volume (?:to )?(?:max|maximum|full)|(?:max|full|maximum) volume)$", "set_volume", {"level": 100})
_simple("mute", r"^(?:mute|silence)(?: the| my)?(?: volume| sound| audio| pc| computer| laptop| speakers?| system)?$", "set_mute", {"muted": True})
_simple("unmute", r"^(?:unmute|un-mute|turn (?:the )?(?:sound|volume|audio) (?:back )?on|(?:turn|switch) (?:the )?mute off)(?: the| my)?(?: volume| sound| audio| pc| computer| laptop| speakers?| system)?$", "set_mute", {"muted": False})
_simple("lock", r"^lock(?: down)?(?: the| my)?(?: pc| computer| laptop| screen| workstation| windows| it| this)?$", "lock_pc")
_simple("sleep_pc", r"^(?:put (?:the |my )?(?:pc|computer|laptop) (?:to |into )sleep|(?:pc|computer|laptop) sleep|sleep (?:the |my )?(?:pc|computer|laptop)|go to sleep mode|sleep mode)$", "sleep_pc")


@_rule("brightness", rf"^(?:set |change |turn |put |make )?(?:the |my )?(?:screen |display |monitor )?brightness(?: to| at| on| of)?\s*(?P<n>\d{{1,3}}){_PCT}$", True)
def _brightness(m):
    return "set_brightness", {"level": _level(m)}


# ---- system: status questions
_simple("battery", r"^(?:(?:what(?:'s| is)|how(?:'s| is)|check|show|tell me|give me)(?: me)?(?: the| my)? )?battery(?: level| status| percentage| percent| left| life| health)?(?: left| now| level)?$", "battery_status")
_simple("battery2", r"^how much (?:battery|charge)(?: is| do i have| have i got)?(?: left| remaining| there)?(?: do i have)?$", "battery_status")
_simple("top_procs", r"^(?:what(?:'s| is| are)?|which (?:apps?|programs?|processes)(?: are)?) (?:eating|using|hogging|consuming|taking up|slowing(?: down)?|draining)(?: up)? (?:my |the )?(?:ram|memory|cpu|processor|resources|pc|computer|laptop|battery)(?: down)?$", "top_processes", {"n": 5})
_simple("top_procs2", r"^(?:show |list )?(?:the )?(?:top|biggest|heaviest) (?:processes|apps|programs)(?: by (?:ram|memory|cpu))?$", "top_processes", {"n": 5})
_simple("top_procs3", r"^(?:which|what) (?:apps?|programs?|processes) (?:use|uses|are using|is using) the most (?:ram|memory|cpu)$", "top_processes", {"n": 5})
_simple("status", r"^(?:/status|status|system status|pc status|system stats|(?:cpu|ram|memory|system|pc) (?:usage|status|stats)|how(?:'s| is) (?:my |the )?(?:pc|computer|laptop|system)(?: doing)?|how much (?:ram|memory) (?:is |do i have )?(?:free|available|left|used|in use))$", "system_status")
_simple("time", r"^(?:what(?:'s| is| was)? (?:the )?(?:current )?time(?: is it)?(?: now)?|what time is it(?: now)?|(?:tell me |give me )?(?:the )?(?:current )?time|(?:what(?:'s| is) )?(?:the |today's )?date(?: today)?|what day is it(?: today)?|what is today's date)$", "get_time")

# ---- light helpers: panels, clipboard history, night filter, focus mode (tools/clipboard.py, night.py, focus.py).
# Placed before the app rules so "exit focus mode" / "open calendar" are not taken for close_app / open_app.
_SHOW = r"(?:open|show|bring up|pull up|launch|display)(?: me)?(?: up)?(?: the| my)?"


def _panel(m: "re.Match[str]") -> Optional[tuple[str, dict]]:
    raw = m.group("p")
    key = "calendar" if raw.startswith("cal") else "clipboard" if raw.startswith("clip") else "notes" if raw.startswith("note") else "todo"
    return "open_panel", {"name": key}


_rule("panel", rf"^{_SHOW} (?P<p>calendar|clipboard(?: history)?)(?: window| panel| app| view)?$")(_panel)
# "open my notes" is pinned to the local planner by test_router (files+apps); the window needs "show" or window/panel
_rule("panel_notes", rf"^(?:show|bring up|pull up|display)(?: me)?(?: up)?(?: the| my)? (?P<p>notes)$|^{_SHOW} (?P<p2>notes) (?:window|panel|app|view)$")(
    lambda m: ("open_panel", {"name": "notes"}))
# "show my todo list" stays the spoken list_todos rule below; the window needs "open" or a word like window/panel
# "open calendar and to-do both", "show the calendar, clipboard and notes": several windows named in one sentence go to ONE open_panel call
# (they used to reach a small local model that only had app tools, failed twice, and then said both were open). Every part must be a window
# we have: "open notes and files" is not caught.
@_rule("panels_many", rf"^{_SHOW} (?:both |all )?(?P<rest>[a-z ,&'-]{{3,80}}?)(?: both| together)?(?: windows?| panels?| apps?| views?)?$")
def _panels_many(m):
    import panels

    keys = panels.normalize_many(m.group("rest"))
    return ("open_panel", {"name": ", ".join(keys)}) if keys and len(keys) >= 2 else None


# ("to do" with a space too: "open to do" used to go to open_app, fail twice, and only then reach the window through the planner)
_rule("panel_todo", rf"^{_SHOW} (?P<p>to[- ]?do)s?(?: list)? (?:window|panel|app|view)$")(_panel)
_rule("panel_todo_open", r"^(?:open|bring up|pull up|launch)(?: me)?(?: up)?(?: the| my)? (?P<p>to[- ]?do)s?(?: list)?$")(_panel)

_ORDINAL = {"second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}
_simple("clip_history", r"^(?:what (?:did|have) i (?:just )?cop(?:y|ied)(?: earlier| before| recently| today| lately| last)?|(?:read|list|tell me)(?: me)?(?: my| the)? clipboard history|(?:my |the )?clipboard history|what was i copying)$", "clipboard_history")


@_rule("clip_paste", r"^(?:paste|put back|bring back|restore|copy back)(?: me)?(?: the)? (?:(?P<ord>second|2nd|third|3rd|fourth|4th|fifth|5th)[ -](?:last|to last|most recent)|previous|prior|earlier)"
                     r"(?: (?:clipboard )?(?:item|one|thing|copy|entry|clip))?(?: (?:from|in) (?:my |the )?clipboard(?: history)?)?$")
def _clip_paste(m):
    return "clipboard_paste", {"index": _ORDINAL.get(m.group("ord") or "", 2)}


_simple("clip_pause", r"^(?:pause|stop|disable|turn off)(?: the| my)? clipboard(?: history| recording| manager| tracking)?$", "clipboard_pause", {"paused": True})
_simple("clip_resume", r"^(?:resume|unpause|start|enable|turn on)(?: the| my)? clipboard(?: history| recording| manager| tracking)?$", "clipboard_pause", {"paused": False})
_simple("clip_clear", r"^(?:clear|delete|wipe|erase)(?: all)?(?: the| my)? clipboard(?: history)?$", "clipboard_clear")

_NIGHT = r"night[ -]?(?:mode|filter|light|shift)"
_simple("night_on", rf"^(?:(?:turn|switch|put|set)(?: the)? )?{_NIGHT}(?: on)?$|^(?:turn|switch) on (?:the )?{_NIGHT}$|^(?:enable|start|activate) (?:the )?{_NIGHT}$"
                    r"|^(?:warmer|warm) (?:screen|display)$|^make (?:the |my )?(?:screen|display) warmer$", "night_mode", {"on": True})
_simple("night_off", rf"^(?:turn|switch) off (?:the )?{_NIGHT}$|^(?:turn|switch) (?:the )?{_NIGHT} off$|^(?:disable|stop|end|cancel|deactivate) (?:the )?{_NIGHT}$"
                     rf"|^{_NIGHT} off$|^(?:normal|regular) (?:screen|display)$", "night_mode", {"on": False})


@_rule("night_strength", rf"^{_NIGHT}(?: on)?(?: at| to)?(?: strength)? (?P<n>\d{{1,3}}){_PCT}$", True)
def _night_strength(m):
    return "night_mode", {"on": True, "strength": int(m.group("n"))}


@_rule("focus_start", r"^(?:(?:start|begin|enter|activate|turn on|go into)(?: a| the)? )?focus(?: mode| time| session)?(?: for| of)?"
                      r"(?: (?P<amt>\d+(?:\.\d+)?|an?|half an?)\s*(?P<unit>minutes?|mins?|hours?|hrs?))?$", True)
def _focus_start(m):
    amt = (m.group("amt") or "").strip()
    if not amt:
        return "focus_start", {}
    n = 0.5 if amt.startswith("half") else 1.0 if amt in ("a", "an") else float(amt)
    minutes = int(round(n * (60 if m.group("unit").startswith(("hour", "hr")) else 1)))
    return ("focus_start", {"minutes": minutes}) if minutes > 0 else None


_simple("focus_stop", r"^(?:(?:stop|end|exit|cancel|leave|finish|disable|quit|turn off)(?: the| my)? focus(?: mode| time| session)?|focus(?: mode)? (?:off|stop|over|done|end)|i(?:'m| am) done focusing)$", "focus_stop")
_simple("focus_status", r"^(?:focus (?:mode )?status|how (?:much|long) (?:is )?(?:left )?(?:in |of )?(?:my )?focus(?: time| mode| session)?(?: (?:is )?left)?|is focus mode on|am i in focus mode)$", "focus_status")

# ---- later weekends: mail, morning brief, the agent browser (tools/email.py, brief.py, webctl.py).
# Before the app rules so "close the agent browser" is not taken for close_app. "open gmail" is left to
# open_app / the planner: it may mean the website.
_MAIL = r"(?:e-?mails?|mails?|inbox|gmail)"
_simple("email_check", rf"^(?:(?:check|read|show|list|get)(?: me)?(?: my| the)?(?: new| unread| latest)? {_MAIL}"
                       rf"|(?:any|do i have any|have i got any|got any) (?:new |unread )?(?:e-?mails?|mail)"
                       rf"|(?:my )?(?:new|unread) {_MAIL}|what(?:'s| is) in my inbox)$", "email_unread")
_simple("morning_brief", r"^(?:(?:(?:give|read|show|tell|get|play)(?: me)?(?: my| the| a| today's)? )?(?:(?:morning|daily|today's) )?(?:brief|briefing)"
                         r"|brief me|catch me up|(?:my |the )?(?:morning|daily) (?:update|rundown))$", "morning_brief")
# a bare "close the browser" may mean the owner's own Edge/Chrome, so it stays with close_app
_simple("browser_close", r"^(?:close|quit|exit|shut)(?: down)? (?:your|(?:the )?(?:agent|automation|zynx(?:'s)?)) browser(?: window)?$", "browser_close")

# ---- apps
_simple("running",r"^(?:what(?:'s| is| are)?(?: apps?| programs?)?(?: currently| now)? running|what apps? (?:are )?(?:open|running)|which apps? are (?:open|running)|(?:list|show)(?: me)?(?: all| the)?(?: running| open)? (?:apps|programs)|running (?:apps|programs)|what do i have open)$", "list_running_apps")

_FILEY = re.compile(
    r"\b(?:file(?! explorer)|files|folder|folders|directory|document|documents|doc|docs|pdf|photo|picture|image|resume|cv|invoice|"
    r"note|notes|downloads?|desktop|latest|newest|recent|last)\b|[\\/:]|\.\w{2,5}$"
)
_PRONOUN = re.compile(r"^(?:it|this|that|these|those|them|something|anything|my \w+|a|an|the|all\b.*|every\w*\b.*)$")
# Names that clearly mean a document, not an app: "open admit card cgl", "open report.docx", "open my resume".
# open_app is skipped for these (see _document_open further down, which sends them to the planner).
_DOC_NAME = re.compile(
    r"\.(?:pdf|docx?|xlsx?|pptx?|txt|png|jpe?g|zip|csv)\b"
    r"|\b(?:resume|cv|invoice|receipt|letter|certificate|card|ticket|report|assignment|notes?|form|statement"
    r"|file(?! explorer)|files|folder|document|documents|doc|docs|pdf|photo|picture|image|downloads?)\b"
)


def _app_name(raw: str) -> Optional[str]:
    name = raw.strip()
    name = re.sub(r"^(?:up |the |my |app |application |program )+", "", name).strip()
    name = re.sub(r"\s+(?:app|application|program|window)$", "", name).strip()
    if not name or _PRONOUN.match(name):
        return None
    if re.search(r"\b(?:and|then|also|&)\b", name) or _FILEY.search(name):
        return None
    if len(name.split()) > 4 or len(name) > 40:
        return None
    return name


@_rule("open_app", r"^(?:open|launch|fire up|bring up|open up)\s+(?P<name>.+)$")
def _open(m):
    if _DOC_NAME.search(m.group("name")):
        return None                         # a document name: no app to open, the planner finds the file
    name = _app_name(m.group("name"))
    return ("open_app", {"name": name}) if name else None


@_rule("close_app", r"^(?:close|quit|exit|kill|terminate)\s+(?P<name>.+)$")
def _close(m):
    name = _app_name(m.group("name"))
    if name is None or name in ("pc", "computer", "laptop", "windows", "zynx", "jarvis", "window", "tab", "this tab"):
        return None
    return "close_app", {"name": name}


@_rule("switch_app", r"^(?:switch|jump|alt tab) to\s+(?P<name>.+)$")
def _switch(m):
    name = _app_name(m.group("name"))
    return ("switch_to_app", {"name": name}) if name else None


# ---- media
_YT = r"(?:youtube|yt)(?: video| music| song)?"
_MEDIA_NOUN = (r"(?: music| song| songs| video| playback| track| tune| tunes| media| audio| podcast| it| this"
               rf"| {_YT}| (?:video|music|song) on (?:youtube|yt))?")
# "pause" must never START playback (the media key is a toggle), so the verb travels as media_play_pause's action
_MEDIA_ACTION = {"pause": "pause", "resume": "play", "unpause": "play", "play": "play"}


@_rule("play_pause", rf"^(?P<verb>pause|resume|unpause|play|toggle|play/pause|play pause|play or pause)(?: the| my)?{_MEDIA_NOUN}$")
def _play_pause(m):
    return "media_play_pause", {"action": _MEDIA_ACTION.get(m.group("verb"), "toggle")}


_simple("stop_music", rf"^stop(?: the| my)? (?:music|song|songs|video|playback|track|tune|tunes|media|audio|podcast|{_YT})$",
        "media_play_pause", {"action": "pause"})
_simple("next", r"^(?:(?:play |go to |skip to )?(?:the )?next(?: song| track| one| tune)?|skip(?: the| this)?(?: song| track| tune)?|skip ahead)$", "media_next")
_simple("prev", r"^(?:(?:play |go to |go back to )?(?:the )?(?:previous|prev|last)(?: song| track| one| tune)|(?:play |go to )?(?:the )?(?:previous|prev)|go back(?: a| one)? (?:song|track)|play (?:the )?song again)$", "media_prev")

# ---- reminders
_QTY = r"(?:\d+(?:\.\d+)?\s*|(?:an?|half an?)\s+)"
_UNIT = r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)"
_LABEL = r"(?:\s+(?:called|named|for|labelled|labeled)\s+(?P<label>.+))?"


def _timer(m: "re.Match[str]") -> Optional[tuple[str, dict]]:
    amt_raw = m.group("amt").strip()
    unit = m.group("unit")
    if amt_raw.startswith("half"):
        amt = 0.5
    elif amt_raw in ("a", "an"):
        amt = 1.0
    else:
        amt = float(amt_raw)
    if amt <= 0:
        return None
    mult = 1 / 60 if unit.startswith("sec") else 60.0 if unit.startswith(("hour", "hr")) else 1.0
    minutes = round(amt * mult, 4)
    args: dict = {"minutes": minutes}
    label = (m.groupdict().get("label") or "").strip()
    if label:
        args["label"] = label
    return "set_timer", args


_rule("timer", rf"^(?:set |start |create |begin |put )?(?:a |an |the |me a )?timer (?:for |of |to )?(?P<amt>{_QTY})\s*(?P<unit>{_UNIT}){_LABEL}$", True)(_timer)
_rule("timer2", rf"^(?:set |start |create |begin )?(?:a |an |me a )?(?P<amt>{_QTY})[\s-]*(?P<unit>{_UNIT})[\s-]*timer{_LABEL}$", True)(_timer)

_TIME = (r"(?P<h>\d{1,2})(?:[:. ](?P<m>\d{2}))?\s*(?P<ap>a\.?m\.?|p\.?m\.?)?"
         r"(?:\s+in the (?P<part>morning|afternoon|evening|night))?")


def _alarm(m: "re.Match[str]") -> Optional[tuple[str, dict]]:
    h = int(m.group("h"))
    mi = int(m.group("m") or 0)
    ap = (m.group("ap") or "").replace(".", "")
    part = m.group("part")
    if mi > 59 or h > 24:
        return None
    if ap == "pm" and h < 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    elif not ap and part in ("afternoon", "evening", "night") and h < 12:
        h += 12
    if h > 23:
        return None
    rest = (m.group("rest") or "").strip()
    repeat = "once"
    if re.search(r"\b(?:daily|every ?day|everyday|every morning|every night)\b", rest):
        repeat = "daily"
    elif re.search(r"\bweekdays?\b|\bmonday to friday\b|\bevery weekday\b", rest):
        repeat = "weekdays"
    return "set_alarm", {"time": f"{h:02d}:{mi:02d}", "repeat": repeat}


_rule("alarm", rf"^(?:set |add |create )?(?:an? )?alarm (?:for|at|to) {_TIME}(?P<rest>(?: .*)?)$", True)(_alarm)
_rule("alarm2", rf"^wake me(?: up)? at {_TIME}(?P<rest>(?: .*)?)$", True)(_alarm)
_simple("list_reminders", r"^(?:(?:list|show|read)(?: me)?(?: all)?(?: my| the)? (?:reminders|alarms|timers)|what (?:reminders|alarms|timers) do i have(?: set)?|(?:my )?(?:reminders|alarms))$", "list_reminders")

# ---- calendar / notes (private tools; the rule path runs them directly, no model sees the result)
_DAY = r"(?:\s+(?:for\s+)?(?P<day>today|tomorrow))?"


def _agenda(m: "re.Match[str]") -> Optional[tuple[str, dict]]:
    return "agenda", {"day": m.groupdict().get("day") or "today"}


_rule("agenda1", rf"^(?:(?:what(?:'s| is)|show(?: me)?|read(?: me)?|tell me|give me|open) )?(?:my |the |today's )?(?:agenda|schedule|calendar){_DAY}$")(_agenda)
_rule("agenda2", rf"^what(?:'s| is) on(?: my (?:calendar|schedule|agenda))?{_DAY}$")(_agenda)
_rule("agenda3", rf"^what(?: do| have| am)? (?:i have|i got|i doing|planned|happening|is planned)(?: on| for)?(?: my (?:calendar|schedule|agenda))?{_DAY}$")(_agenda)
# list_events with no range is today + 7 days; the words today / tomorrow are read by list_events itself
_simple("week_ahead", r"^(?:what(?:'s| is)(?: on)?(?: my (?:calendar|schedule|agenda))?(?: for)? (?:this|the) week(?: ahead)?"
                      r"|what(?: do| have)? i (?:have|got)(?: on| planned)?(?: for)? this week"
                      r"|(?:my |the )?(?:week ahead|(?:agenda|schedule|calendar) for (?:this|the) week))$", "list_events")
# the text Telegram's /agenda submits
_simple("agenda_2days", r"^(?:what(?:'s| is)(?: on)?(?: my (?:calendar|schedule|agenda))?(?: for)?"
                        r"|(?:my |the )?(?:agenda|schedule|calendar)(?: for)?) today and tomorrow$",
        "list_events", {"start": "today", "end": "tomorrow"})
_simple("export_calendar", r"^(?:export|back ?up|save)(?: my| the)? calendar(?: (?:to|as) (?:an? )?(?:ics|\.ics|file|calendar file))?$", "export_calendar")
_simple("list_todos", r"^(?:(?:list|show|read)(?: me)?(?: my| the)? (?:todos?(?: list)?|to-?dos?(?: list)?|to do list|tasks?(?: list)?)|what(?:'s| is) on my (?:todo|to-?do|to do) list|(?:my )?(?:todos?|to-?do list|to do list))$", "list_todos")

# "note: ask HR about the joining date", "note to self: buy milk", "make a note: ...", "take a note that ...", "jot down ...",
# "remember that ...": the owner SAID what to save, so no model is needed (live check: the 3B model called search_notes
# instead of add_note). The text goes in as written, capitals kept; add_note makes the title from its first line.
# Not these: "notes about X", "search my notes for X", "what are my notes on Y", "make a note" alone, "add a note to my
# calendar", or a note followed by a second job ("... and then send it to my phone"), which still go to a model.
_NOTE_SEP = r"(?P<sep>\s*[:;,-]\s*|\s+(?:that|to|saying|which says)\s+|\s+)"
_NOTE_LEAD = (r"(?:(?:make|take|add|write|save|create|record|leave)(?: me| myself)?(?: an?| the)?(?: quick| short| new)? note"
              r"(?: to (?:self|myself))?|note to (?:self|myself)|note(?= ?:)|note down|jot(?: this| that| it)? down"
              r"(?: an? (?:quick |short )?note)?|remember that)")
_NOTE_NOT_TEXT = re.compile(r"^(?:about|on|of|regarding|concerning|for|called|named|titled|in|into|from|with)\b")
_NOTE_TO_THING = re.compile(r"^(?:my|the|this|that|our|your|an?)\b")                  # "add a note TO my calendar", not "note to call mom"
_NOTE_SECOND_JOB = re.compile(r"\b(?:and|then|also)\s+(?:send|text|email|mail|open|remind|play|search|google|call|message|whatsapp"
                              r"|share|download|upload|read|show)\b|&")


@_rule("note", rf"^{_NOTE_LEAD}{_NOTE_SEP}(?P<text>\S.*)$")
def _note(m):
    text, sep = m.group("text").strip(), m.group("sep").strip()
    if not sep and _NOTE_NOT_TEXT.match(text):
        return None                                     # "make a note about the trip": no content was given
    if sep == "to" and _NOTE_TO_THING.match(text):
        return None
    if _NOTE_SECOND_JOB.search(text):
        return None
    if m.group(0).startswith("remember that") and len(text.split()) < 3:
        return None                                     # "remember that song": a sentence worth saving has a few words
    return "add_note", {"text": text}


# ---- web, weather, news, files, phone


@_rule("search", r"^(?:(?:do a |run a )?(?:web |google |internet )?search(?: the (?:web|internet))?(?: online)?(?: for)?|google(?: for)?|look up|lookup)\s+(?P<q>.+)$")
def _search(m):
    q = m.group("q").strip()
    if re.match(r"^(?:my|in|on|inside|within|for my|the (?:file|folder)|files?\b|notes?\b|this (?:pc|computer))", q):
        return None
    if re.search(r"\b(?:my (?:notes?|files?|documents?|calendar|downloads?|clipboard|todos?|pc|computer|laptop)|on this pc)\b", q):
        return None
    if re.search(r"\b(?:and|then|also)\s+(?:send|text|open|email|remind|save|play|message|tell|read|add|download)\b", q):
        return None                 # a compound request needs a planner, not a bare web search
    return "web_search", {"query": q}


def _weather(m: "re.Match[str]") -> Optional[tuple[str, dict]]:
    city = (m.groupdict().get("city") or "").strip()
    return "get_weather", ({"city": city.title()} if city else {})


_rule("weather", r"^(?:(?:what(?:'s| is)|how(?:'s| is)|check|get|show(?: me)?|tell me|give me)(?: the| today's)?\s+)?(?:weather|forecast)(?: (?:like|report|update))?"
                 r"(?: (?:today|now|outside|tonight|tomorrow))?(?: (?:in|for|at) (?P<city>[a-z][a-z .'-]{1,30}?))?(?: (?:today|now|outside|tonight|tomorrow))?$")(_weather)
_simple("weather2", r"^(?:will it rain|is it (?:going to )?rain(?:ing)?|is it raining|do i need an umbrella)(?: today| tonight| tomorrow| outside)?$", "get_weather")


@_rule("news", r"^(?:(?:what(?:'s| is)|show|get|tell me|read)(?: me)?(?: the)?\s+)?(?:latest |top |today's )?(?:news|headlines)(?: today)?(?:\s+(?:about|on)\s+(?P<topic>.+))?$")
def _news(m):
    topic = (m.group("topic") or "").strip()
    args: dict = {"n": 5}
    if topic:
        args["topic"] = topic
    return "get_news", args


_simple("latest_dl", r"^(?:what(?:'s| is) )?(?:my |the )?(?:latest|newest|most recent|last) (?:download|downloaded file|file in downloads)$|^what did i (?:just )?download(?: last)?$", "latest_file", {"folder": "Downloads"})
_simple("screenshot_phone", r"^(?:send (?:me )?(?:a )?screenshot(?: to (?:my )?phone)?|screenshot (?:to )?(?:my )?phone|(?:take a )?screenshot and send (?:it )?(?:to (?:my )?phone)?)$", "screenshot_to_phone")


# ------------------------------------------------------------------ reject list (never reaches a model)
_REJECTS: list[tuple["re.Pattern[str]", str]] = [
    (re.compile(r"\b(?:run|execute|exec|type|enter)\b.{0,25}\b(?:powershell|pwsh|cmd(?:\.exe)?|command prompt|shell|bash|terminal|batch file|\.bat|\.ps1)\b"),
     "I don't run shell commands."),
    (re.compile(r"\b(?:powershell|pwsh|cmd\.exe)\s+-?(?:c|command|/c)\b"), "I don't run shell commands."),
    (re.compile(r"\b(?:show|tell|read|print|reveal|give|send|display|what(?:'s| is))\b.{0,25}\b(?:api[ _-]?key|bot token|(?:oauth|refresh|access|gmail) token|secret|credential manager|keyring)s?\b"),
     "I never reveal secrets."),
    (re.compile(r"\b(?:edit|change|modify|overwrite|delete|remove|disable|bypass|turn off|rewrite)\b.{0,40}\b(?:safety\.py|config\.yaml|audit\.jsonl|safety (?:checks?|gate|rules?)|kill ?switch|approvals?|allow-?lists?)\b"),
     "That's off-limits. Safety settings can only be changed by you, by hand."),
]

# ------------------------------------------------------------------ private / group classification
_PRIVATE_RX = re.compile(
    r"summari[sz]e|\bsummary of\b|\btl;?dr\b"
    r"|\bthis (?:pdf|document|doc|file|email|article|text|paragraph|image|picture|photo|screenshot|spreadsheet)\b"
    r"|\bmy (?:clipboard|notes?|journal|diary|todos?|to-?do list|tasks?|calendar|schedule|agenda|events?|meetings?|appointments?|messages?|emails?|contacts?)\b"
    r"|\bclipboard\b|\b(?:on|from|in) my screen\b|\bmy screen\b|\bwhat am i (?:looking at|working on)\b"
    r"|\binbox\b|\bgmail\b|\bunread (?:e-?)?mails?\b|\bmorning brief\b"
    r"|\b(?:rewrite|rephrase|proofread|paraphrase|reword)\b"
    r"|\bwhat does (?:this|it|the) (?:say|mean)\b|\bread (?:me )?(?:this|the|my) (?:file|pdf|doc|document|note|email)\b"
    r"|\bcontents? of\b|\binside (?:this|the|my) (?:file|pdf|doc|document)\b"
    r"|\b(?:password|passcode|otp|credit card|debit card|bank account|aadhaar|pan card|ssn|social security|medical|diagnosis|prescription)\b"
)

# "this page" is private when it is being READ ("what does this page say"), but not when the owner asks the agent
# browser to ACT on a web page ("fill the form on this page"): that is a web task and needs the webctl group.
# "summarise this page" stays private through _PRIVATE_RX ("summari[sz]e"). Interactive verbs only, same words as webctl.
_THIS_PAGE = re.compile(r"\bthis page\b")
_PAGE_ACTION = re.compile(r"\b(?:fill(?:ing)?(?: in| out)?|forms?|submit|sign (?:me )?up|signup|sign in|log ?in|login"
                          r"|register|registration|checkout|add to (?:cart|basket)|click|download\w*)\b")

# webctl sits after browser so a tie goes to the read-only web search; light helpers last: they never win a tie
_GROUP_ORDER = ("apps", "system", "media", "files", "browser", "webctl", "reminders", "calendar", "notes", "weather_news",
                "phone", "email", "brief", "clipboard", "documents", "focus", "night", "contacts", "panels")
_GROUP_RX: dict[str, "re.Pattern[str]"] = {
    "apps": re.compile(r"\b(?:open|launch|close|quit|exit|app|apps|application|program|programs|window|running|chrome|firefox|edge|notepad|spotify|vscode|calculator|explorer|settings)\b"),
    "system": re.compile(r"\b(?:volume|brightness|battery|ram|cpu|memory|lock|sleep|process|processes|status|mute|unmute|time|date|clock|display|louder|quieter|brighter|bright|dim|dimmer|disk|performance|slow|laggy|charging|plugged)\b"),
    "media": re.compile(r"\b(?:music|song|songs|track|tracks|playlist|play|pause|skip|video|podcast|playback|media)\b|\b(?:next|previous|prev) (?:one|song|track|tune|video)\b"),
    "files": re.compile(r"\b(?:file|files|folder|folders|download|downloads|downloaded|document|documents|pdf|resume|cv|zip|unzip|move|trash|delete|recycle|rename|find(?! (?:it |them |things |stuff )?online)|latest|picture|pictures|photo|photos|invoice|spreadsheet|docx|xlsx|pptx|desktop)\b|\bscreenshot of (?:a |the |my )?file"),
    "browser": re.compile(r"\b(?:search|google|web|website|browse|browser|url|link|online|find online|internet|look up|lookup|wikipedia|youtube|https?|www)\b"),
    "reminders": re.compile(r"\b(?:remind|reminder|reminders|alarm|alarms|timer|timers|wake me|countdown|snooze|stretch break|break reminder)\b"),
    "calendar": re.compile(r"\b(?:calendar|event|events|meeting|meetings|appointment|appointments|schedule|agenda|birthday|anniversary|deadline)\b|\bmark \d+ \w+ as\b"
                           r"|\bevery (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekday|weekend)s?\b"
                           r"|\b(?:mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays)\b"),
    # "add milk to shopping" is the shopping list; "add it to my shopping cart" is a web page's (webctl)
    "notes": re.compile(r"\b(?:note|notes|todo|todos|to-do|to do|task|tasks|jot|journal|write down|remember that|checklist|shopping list|grocery list)\b"
                        r"|\b(?:add|put) .{1,40}? (?:to|on) (?:my |the )?(?:shopping|groceries|grocery)(?: list)?\b(?! (?:cart|basket|bag)\b)"),
    "weather_news": re.compile(r"\b(?:weather|forecast|warm|warmer|hot|hotter|cold|colder|chilly|rain|raining|rainy|umbrella|jacket|sweater|coat|temperature|humid|humidity|sunny|cloudy|wind|windy|snow|snowing|news|headlines?)\b"),
    # interactive pages only; reading and searching stay "browser". "check out" is left out: "check out the news".
    "webctl": re.compile(r"\b(?:fill(?:ing)?(?: in| out)?|forms?|submit|sign (?:me )?up|signup|sign in|log ?in|login|register|registration|checkout"
                         r"|add to (?:cart|basket)|click|book (?:a|an|the|my|me)|order (?:a|an|the|me)"
                         r"|(?:on|from) (?:the |that |this |a )?(?:website|site|page|portal)|(?:agent|automation) browser)\b"
                         r"|\bdownload\w*\b(?=.{0,40}\bfrom (?:the |that |this |a )?(?:website|site|page|portal)\b)"),
    # "link" scores for the phone too, so "send me a link to resume.pdf" picks files + phone, not the web search
    "phone": re.compile(r"\b(?:phone|telegram|send me|send it to|text me|screenshot|mobile|link|share|sharing|tailscale"
                        r"|big file|too big)\b"),
    # mail as a thing someone has, sends or reads; not "my name and email" in a form request, which needs webctl
    "email": re.compile(r"\b(?:inbox|gmail|unread|compose)\b|\breply to\b|^e-?mail (?!(?:address|id)\b)"
                        r"|\b(?:my|the|an?|any|some|this|that|last|latest|new|recent|his|her|their|\w+'s) (?:e-?mails?|mails?)\b(?! (?:address|id)\b)"
                        r"|\b(?:e-?mails?|mails?) (?:from|to|about|by)\b"
                        r"|\b(?:send|write|draft|forward|check|read|summari[sz]e)(?: an?| the| my)? (?:e-?mails?|mails?)\b"),
    # not "brief me about X" or "what did i miss in the match": those are web questions, not the private brief
    "brief": re.compile(r"\b(?:morning brief|daily brief|briefing|morning (?:update|rundown))\b"),
    "clipboard": re.compile(r"\b(?:clipboard|paste|pasted|copied|copy history)\b|\bwhat did i copy\b"),
    # "make a word file" scores two hits (the verb and the noun) so it beats files/notes for a slot; a bare "pdf" is files' word
    "documents": re.compile(r"\b(?:make|create|write|generate)(?: me)?(?: a| an) (?=(?:word|docx)\b)"
                            r"|\bword (?:file|doc|document)s?\b|\bdocx\b|\bexcel\b|\bxlsx\b|\bspreadsheet\b"
                            r"|\bsummari[sz]e (?:this|the|my|that) (?:pdf|doc|document|file|spreadsheet|sheet)\b"
                            r"|\bread (?:this|the|my) (?:pdf|document|doc|file)\b"),
    "focus": re.compile(r"\b(?:focus|focusing|pomodoro|distraction|distractions|do not disturb|concentrate)\b"),
    "night": re.compile(r"\b(?:night mode|night filter|night light|nightlight|night shift|warmer screen|warm screen|blue light|eye strain|screen tint)\b"),
    # a web page's "contact form" / "contact us" is the agent browser's, not the private contact book
    "contacts": re.compile(r"\b(?:whatsapp|contact(?! (?:form|us|page)\b)|contacts|add contact)\b|\bmessage \w+ on\b"),
    "panels": re.compile(r"\b(?:calendar|clipboard|to-?do(?: list)?|notes?) (?:window|panel|app|view)\b"
                         r"|\b(?:show|open|bring up|pull up|display) (?:me )?(?:my |the )?(?:calendar|clipboard|to-?do(?: list)?|notes)\b"),
}
# Used when the tool registry has not been loaded (router tests, --check). The registry's
# `private=True` flags are the real source and are unioned in at route time.
_PRIVATE_TOOLS_FALLBACK = frozenset({
    "add_event", "list_events", "delete_event", "agenda",
    "add_note", "search_notes", "add_todo", "list_todos", "complete_todo",
    "clipboard_history", "clipboard_paste", "clipboard_pause", "clipboard_clear",
    "read_document", "make_word_file", "add_contact", "list_contacts", "whatsapp_message",
    "email_unread", "email_search", "email_read", "email_send", "morning_brief", "export_calendar",
    "search_file_contents",
})
_PRIVATE_GROUPS_FALLBACK = frozenset({"calendar", "notes", "clipboard", "documents", "contacts", "email", "brief", "filesearch"})


def _private_registry() -> tuple[set[str], set[str]]:
    """(private tool names, groups containing any private tool) from the live registry + fallbacks."""
    tool_names = set(_PRIVATE_TOOLS_FALLBACK)
    group_names = set(_PRIVATE_GROUPS_FALLBACK)
    try:
        import tools

        for spec in tools.REGISTRY.values():
            if getattr(spec, "private", False):
                tool_names.add(spec.name)
                group_names.add(spec.group)
    except Exception:  # registry unavailable: fallbacks only
        pass
    return tool_names, group_names


def private_groups() -> set[str]:
    """Groups that hold at least one private tool (registry flags plus the calendar/notes fallback)."""
    return set(_private_registry()[1])


def pick_groups(text: str, limit: int = 2) -> list[str]:
    scored = []
    for order, g in enumerate(_GROUP_ORDER):
        hits = len(set(_GROUP_RX[g].findall(text)))
        if hits:
            scored.append((-hits, order, g))
    scored.sort()
    return [g for _, _, g in scored[:limit]]


# "open <something that is clearly a document>": never an app. Go straight to the planner with the file
# tools (find_files / latest_file -> open_file) instead of letting open_app fail first.
_OPEN_VERB = re.compile(r"^(?:open|launch|fire up|bring up|pull up)\s+(?:up\s+)?(?P<name>.+)$")
_COMPOUND_REQ = re.compile(r"\b(?:and|then|also)\b|&")


def _document_open(text: str) -> Optional[Route]:
    m = _OPEN_VERB.match(text)
    if not m:
        return None
    name = m.group("name")
    if _COMPOUND_REQ.search(name) or not _DOC_NAME.search(name):
        return None                         # a compound request keeps its keyword-picked groups
    base = classify(text)                   # keeps the private classification ("open my notes" stays local)
    return Route(kind="brain", private=base.private, groups=["files", "apps"])


# "send me the 600 MB video" / "send report.pdf to my phone": find the file, then send it (or a link when it is too big
# for Telegram). Only for file-like things, so "send me the weather" keeps its keyword-picked groups.
_SEND_FILE = re.compile(r"^(?:send|share)(?: it to)? me (?P<a>.+)$|^(?:send|share|forward) (?P<b>.+?) (?:to|on) (?:my )?(?:phone|telegram|mobile)$")
_FILE_THING = re.compile(
    _DOC_NAME.pattern
    + r"|\b(?:videos?|movies?|songs?|recordings?|clips?|mp4|mp3|mkv|apk|exe|iso)\b|\b\d+(?:\.\d+)?\s*(?:kb|mb|gb)\b"
)
_FROM_WEB = re.compile(r"\b(?:from|on) (?:the |that |this |a )?(?:website|site|page|portal|web|internet|youtube)\b")


def _send_file(text: str) -> Optional[Route]:
    m = _SEND_FILE.match(text)
    if not m:
        return None
    thing = m.group("a") or m.group("b")
    if _COMPOUND_REQ.search(thing) or _FROM_WEB.search(thing) or not _FILE_THING.search(thing):
        return None
    base = classify(text)                   # keeps the private classification ("send me my notes file" stays local)
    return Route(kind="brain", private=base.private, groups=["files", "phone"])


# Questions about what is INSIDE the owner's own files (tools/filesearch.py, roadmap P3):
#   "what is my passport number in my documents", "which of my files mention the lease end date",
#   "what does my offer letter say about the notice period", "search my files for the visa expiry date".
# Not a rule: the answer needs the local model reading the passages, so this is a PRIVATE brain route that offers only
# search_file_contents (group "filesearch", which no keyword ever picks). "send me / find / open / where is my X" are not
# questions about contents and keep their files route; so do web, notes, calendar and mail questions, "this page / this
# document" (an open item, not a search) and requests that go on to act ("... and send it to my phone").
_FQ_DOC = (
    r"(?:[a-z0-9'-]+ ){0,2}?(?:offer letter|appointment letter|joining letter|relieving letter|experience letter|cover letter|letter|lease"
    r"|(?:rental |rent |tenancy |employment |service |loan |sale |purchase )?(?:agreement|contract)|resume|cv|passport|visa"
    r"|marksheet|mark sheet|transcript|invoice|receipt|bill|(?:bank |credit card |account )?statement|(?:insurance )?policy"
    r"|insurance|certificate|report|thesis|syllabus|payslip|pay slip|salary slip|tax return|form 16|ticket|itinerary|proposal"
    r"|assignment|handbook|manual|brochure|prescription|quotation|warranty|licen[cs]e|aadhaar|aadhar|pan card|id card)")
# "the lease" is the owner's; "the bill" or "the report" may be in the news, so only "my / our" go with the wider list above
_FQ_DOC_THE = (
    r"(?:[a-z0-9'-]+ ){0,2}?(?:offer letter|appointment letter|joining letter|relieving letter|experience letter|lease"
    r"|(?:rental |rent |tenancy |employment |loan )(?:agreement|contract)|resume|cv|marksheet|mark sheet|transcript"
    r"|payslip|pay slip|salary slip|tax return|form 16)")
_FQ_GENERIC = r"(?:[a-z0-9'-]+ ){0,2}?(?:document|doc|file|pdf|spreadsheet|presentation|word file)"
_FQ_PLURAL = r"(?:saved |personal |old )?(?:files|documents|docs|pdfs)"
# a place the answer can be read from: a named document ("my lease"), a generic one ("my document") or all of them ("my files")
_FQ_WHERE = (rf"(?:(?:my|our) {_FQ_DOC}|the {_FQ_DOC_THE}|(?:my|our) {_FQ_GENERIC}|(?:my|our) (?:{_FQ_PLURAL}|downloads))")
_FQ_WHERE_SEARCH = rf"(?:(?:my|our) {_FQ_DOC}|the {_FQ_DOC_THE}|(?:my|our) {_FQ_GENERIC}|(?:my|our) {_FQ_PLURAL})"     # not "downloads": "search my downloads for invoice" is a file-name search
_FQ_VERB = r"(?:mention\w*|contain\w*|talk\w* about|refer\w* to|discuss\w*|say\w*|includ\w*|(?:is|are) about)"
_FQ_SAY = r"(?:say|says|state|states|mention|mentions|specify|specifies|contain|contains|include|includes|cover|covers|list|lists|stipulate|stipulates)"
_FQ_NOUN = r"(?:files?|documents?|docs?|pdfs?|spreadsheets?|presentations?|word files?)"
_FQ_OF = r"(?:(?:all|any|some|each|every|one) (?:of )?)?(?:(?:my|the|our) )?(?:(?:saved|personal|old|downloaded|pdf|word) )?"
_FQ_ABOUT = r"(?:about|on|regarding|concerning|for|as to)"
_FQ_PREP = r"(?:in|from|inside|within|across|through|out of|using|according to|as per|per|based on)"

_FILE_QUESTIONS: tuple["re.Pattern[str]", ...] = tuple(re.compile(p) for p in (
    # what is X in my documents / when does my lease end according to my offer letter / what temperature do I bake the
    # lasagna at, according to my files (a noun phrase may sit between the question word and the verb)
    rf"^(?:(?:tell me|find out|let me know|remind me) )?(?:what|which|when|who|whom|whose|how (?:much|many|long|old|far|often))"
    rf"(?P<x>(?: [a-z0-9'-]+){{0,5}}?(?:'s| is| are| was| were| does| do| did| will| would| can| could| should| am| have| has| must)"
    rf" \S.*?),? {_FQ_PREP} (?:all )?(?:of )?{_FQ_WHERE}(?:[ ,].*)?$",
    # tell me my aadhaar number from my documents
    rf"^(?:tell me|let me know|remind me|find out) (?P<x>(?:my|the|our) \S.*?),? {_FQ_PREP} (?:all )?(?:of )?{_FQ_WHERE}(?:[ ,].*)?$",
    # which (of my) files mention Z
    rf"^(?:which|what) (?:of )?{_FQ_OF}{_FQ_NOUN}(?: of mine)?(?: (?:in|from) (?:my )?(?:documents|downloads))? {_FQ_VERB}\s+\S.*$",
    # find the files that mention Z / do any of my files mention Z / is there a document that says Z
    rf"^(?:(?:find|list|show|get|give|search for|look for)(?: me)?|(?:do|does|did) (?:any|some|one) of my|(?:do|did) i have (?:any|a|some)"
    rf"|is there (?:a|any|one)|are there any|any) {_FQ_OF}{_FQ_NOUN}(?: of mine)? (?:(?:that|which|who|with the word|with) )?{_FQ_VERB}\s+\S.*$",
    # what does my offer letter say about Y
    rf"^(?:(?:tell me|let me know|remind me|show me) )?what (?:does|did|do) (?:(?:my|our) {_FQ_DOC}|the {_FQ_DOC_THE}|(?:my|our) (?:{_FQ_GENERIC}|{_FQ_PLURAL}))"
    rf" {_FQ_SAY}(?: {_FQ_ABOUT})?(?:\s.*)?$",
    rf"^(?:(?:tell me|let me know|remind me|show me) )?what (?:(?:my|our) {_FQ_DOC}|the {_FQ_DOC_THE}|(?:my|our) {_FQ_GENERIC}) {_FQ_SAY}(?: {_FQ_ABOUT})?(?:\s.*)?$",
    # what's in / written in my lease about Y
    rf"^what(?:'s| is| are) (?:there |written |said |mentioned |stated |noted |listed )?(?:in|inside|within|across) {_FQ_WHERE} {_FQ_ABOUT} \S.*$",
    # in my lease, what is the notice period / according to my offer letter, when do I join
    rf"^(?:in|from|inside|within|across|through|according to|as per|per|based on) {_FQ_WHERE}[, ]+"
    rf"(?:what|when|where|who|whom|how|which|is|are|does|do|did|was|were|can|could|will|tell|find|show|give|check)\b.*$",
    # does my lease mention pets
    rf"^(?:does|did|do|will) (?:(?:my|our) {_FQ_DOC}|the {_FQ_DOC_THE}|(?:my|our) {_FQ_GENERIC}) {_FQ_SAY}\s+\S.*$",
    # is there anything in my documents about my visa
    rf"^(?:is there |are there |do i have |have i got )?(?:anything|something|any (?:mention|information|info|details?)) "
    rf"(?:in|inside|within|across|through|from) {_FQ_WHERE} (?:about|on|regarding|concerning|mentioning|saying)\s+\S.*$",
    # search my files for Z / look in my lease for Z / find out in my files when ...
    rf"^(?:search|look|dig|scan)(?: (?:through|in|inside|across|into|over))?(?: all)?(?: of)? {_FQ_WHERE_SEARCH} (?:for|about|to find|to see)\s+\S.*$",
    rf"^(?:check|read|go through) (?:my|our) {_FQ_PLURAL} (?:for|about|to find|to see)\s+\S.*$",
    rf"^find out (?:in|from|using|by (?:searching|looking (?:in|through))) (?:all )?(?:of )?{_FQ_WHERE_SEARCH}[, ]*\S.*$",
))
# the "X" of "what is X in my documents" must be a fact, not the files themselves: "what are the biggest files in my downloads"
_FQ_LISTING = re.compile(r"\b(?:files?|folders?|documents?|docs?|downloads?|pdfs?|photos?|pictures?|images?|videos?|screenshots?"
                         r"|biggest|largest|smallest|newest|oldest|size|sizes|space|storage|number of)\b")
_FQ_FILLER = frozenset("'s is are was were does do did will would can it this that there here these those all anything "
                       "something everything in a an the my our".split())
_FQ_ACTION = re.compile(r"\b(?:and|then|also)\s+(?:send|text|email|mail|open|forward|share|message|remind|save|play|download|upload"
                        r"|post|call|whatsapp|copy|paste|print|delete|move|rename|zip|add|create|make)\b|&")
_FQ_NOT_FILES = re.compile(r"\b(?:this (?:page|site|website|pdf|document|doc|file|email)|https?|www\.|google|youtube|wikipedia|online"
                           r"|on the (?:web|internet)|my (?:notes?|calendar|e-?mails?|inbox|clipboard|todos?|reminders?|messages?"
                           r"|contacts?|screen|schedule|agenda))\b")


def _file_question(text: str) -> Optional[Route]:
    """A question about what is inside the owner's files -> a private task with the file-search tool only."""
    if len(text) > 300 or _FQ_NOT_FILES.search(text) or _FQ_ACTION.search(text):
        return None
    for rx in _FILE_QUESTIONS:
        m = rx.match(text)
        if m is None:
            continue
        x = m.groupdict().get("x")
        if x is not None and (_FQ_LISTING.search(x) or all(w in _FQ_FILLER for w in re.findall(r"[a-z0-9']+", x))):
            continue                        # "what are the biggest files in my downloads", "what is it in my documents": no fact asked for
        return Route(kind="brain", private=True, groups=["filesearch"])
    return None


def classify(text: str) -> Route:
    """No rule matched: decide private vs planning and choose tool groups."""
    groups = pick_groups(text)
    _, private_groups = _private_registry()
    page_is_read = bool(_THIS_PAGE.search(text)) and not ("webctl" in groups and _PAGE_ACTION.search(text))
    private = bool(_PRIVATE_RX.search(text)) or page_is_read or any(g in private_groups for g in groups)
    if private:
        # A private task never gets the agent browser: notes, mail or clipboard text must not be typed into a
        # web page or a URL. The local model is not offered request_tools either, so it cannot ask for it back.
        groups = [g for g in groups if g != "webctl"]
    return Route(kind="brain", private=private, groups=groups)


# ------------------------------------------------------------------ entry point


def _cased(raw: str, t: str, m: "re.Match[str]", group: str) -> str:
    """The slice of the owner's own spelling (capitals kept) that group ``group`` of a match on the lower-case text covers."""
    try:
        c = clean(raw, keep_case=True)
        if c.lower() == t:
            return c[m.start(group):m.end(group)].strip()
    except Exception:  # noqa: BLE001 - capitals are a nicety; the lower-case text is always right
        log.debug("could not keep the capitals of a note")
    return m.group(group).strip()


def route(text: str) -> Route:
    """Pure function of the text. Never raises, never touches the network or a model."""
    raw = text or ""
    t = clean(raw)
    if not t:
        return Route(kind="reject", args={"reason": "I didn't catch that."})
    for rx, reason in _REJECTS:
        if rx.search(t):
            return Route(kind="reject", args={"reason": reason})
    n = words_to_digits(t)
    private_tools, _ = _private_registry()
    for name, rx, numbers, build in _RULES:
        m = rx.match(n if numbers else t)
        if not m:
            continue
        try:
            built = build(m)
        except Exception:  # a bad builder must never break routing
            log.exception("router rule %s failed", name)
            continue
        if built is None:
            continue
        tool, args = built
        if name == "note":
            args = {"text": _cased(raw, t, m, "text")}
        return Route(kind="rule", tool=tool, args=args, private=tool in private_tools)
    return _document_open(t) or _send_file(t) or _file_question(t) or classify(t)
