"""Router tests: every rule pattern (positive and negative), spoken numbers, private classification,
group selection, reject list and the <50 ms timing assertion."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import router  # noqa: E402
import tools  # noqa: E402
from router import Route, route  # noqa: E402
from tools import Tier, ToolSpec  # noqa: E402

# ---------------------------------------------------------------- rule patterns: text -> (tool, args)

RULES = [
    # volume
    ("volume 30", "set_volume", {"level": 30}),
    ("Volume 30!", "set_volume", {"level": 30}),
    ("set volume to thirty", "set_volume", {"level": 30}),
    ("set the volume to twenty five percent", "set_volume", {"level": 25}),
    ("volume at 100%", "set_volume", {"level": 100}),
    ("turn the volume to 0", "set_volume", {"level": 0}),
    ("zynx, please set volume to one hundred", "set_volume", {"level": 100}),
    ("hey jarvis, set volume to forty", "set_volume", {"level": 40}),      # the wake phrase is still "hey jarvis"
    ("can you set the volume to forty-five", "set_volume", {"level": 45}),
    ("volume 150", "set_volume", {"level": 100}),            # clamped
    ("max volume", "set_volume", {"level": 100}),
    ("set the sound to 20", "set_volume", {"level": 20}),
    # mute / unmute
    ("mute", "set_mute", {"muted": True}),
    ("mute the sound", "set_mute", {"muted": True}),
    ("silence the pc", "set_mute", {"muted": True}),
    ("unmute", "set_mute", {"muted": False}),
    ("unmute the volume", "set_mute", {"muted": False}),
    ("turn the sound on", "set_mute", {"muted": False}),
    # lock / sleep
    ("lock", "lock_pc", {}),
    ("lock the pc", "lock_pc", {}),
    ("lock my computer", "lock_pc", {}),
    ("lock screen", "lock_pc", {}),
    ("put the computer to sleep", "sleep_pc", {}),
    ("sleep the pc", "sleep_pc", {}),
    # brightness
    ("brightness 40", "set_brightness", {"level": 40}),
    ("set brightness to fifty", "set_brightness", {"level": 50}),
    ("set the screen brightness to 70 percent", "set_brightness", {"level": 70}),
    # apps
    ("open chrome", "open_app", {"name": "chrome"}),
    ("Open Notepad", "open_app", {"name": "notepad"}),
    ("launch visual studio code", "open_app", {"name": "visual studio code"}),
    ("please open the calculator app", "open_app", {"name": "calculator"}),
    ("close notepad", "close_app", {"name": "notepad"}),
    ("quit spotify", "close_app", {"name": "spotify"}),
    ("close chrome please", "close_app", {"name": "chrome"}),
    ("switch to spotify", "switch_to_app", {"name": "spotify"}),
    ("what's running", "list_running_apps", {}),
    ("what apps are open", "list_running_apps", {}),
    ("list running apps", "list_running_apps", {}),
    # media
    ("pause music", "media_play_pause", {"action": "pause"}),
    ("pause", "media_play_pause", {"action": "pause"}),
    ("play", "media_play_pause", {"action": "play"}),
    ("resume the music", "media_play_pause", {"action": "play"}),
    ("stop the music", "media_play_pause", {"action": "pause"}),
    ("play pause", "media_play_pause", {"action": "toggle"}),
    ("pause youtube", "media_play_pause", {"action": "pause"}),
    ("pause yt", "media_play_pause", {"action": "pause"}),
    ("Pause the YT video.", "media_play_pause", {"action": "pause"}),
    ("pause the video on youtube", "media_play_pause", {"action": "pause"}),
    ("resume youtube", "media_play_pause", {"action": "play"}),
    ("stop youtube", "media_play_pause", {"action": "pause"}),
    ("next song", "media_next", {}),
    ("skip", "media_next", {}),
    ("play the next track", "media_next", {}),
    ("previous song", "media_prev", {}),
    ("play previous track", "media_prev", {}),
    ("go back a song", "media_prev", {}),
    # timers
    ("timer 5 minutes", "set_timer", {"minutes": 5.0}),
    ("set a timer for ten minutes", "set_timer", {"minutes": 10.0}),
    ("set a 30 second timer", "set_timer", {"minutes": 0.5}),
    ("timer for ninety seconds", "set_timer", {"minutes": 1.5}),
    ("set a timer for half an hour", "set_timer", {"minutes": 30.0}),
    ("set a timer for an hour", "set_timer", {"minutes": 60.0}),
    ("five minute timer", "set_timer", {"minutes": 5.0}),
    ("start a timer for 2 hours called pasta", "set_timer", {"minutes": 120.0, "label": "pasta"}),
    ("timer 90 sec", "set_timer", {"minutes": 1.5}),
    # alarms
    ("set an alarm for 7 am", "set_alarm", {"time": "07:00", "repeat": "once"}),
    ("set an alarm for seven thirty pm every day", "set_alarm", {"time": "19:30", "repeat": "daily"}),
    ("alarm at 17:45 on weekdays", "set_alarm", {"time": "17:45", "repeat": "weekdays"}),
    ("wake me up at 6", "set_alarm", {"time": "06:00", "repeat": "once"}),
    ("set an alarm for 12 am", "set_alarm", {"time": "00:00", "repeat": "once"}),
    ("list my reminders", "list_reminders", {}),
    ("what reminders do i have", "list_reminders", {}),
    # time / status
    ("what time is it", "get_time", {}),
    ("what's the time", "get_time", {}),
    ("tell me the time", "get_time", {}),
    ("what's the date", "get_time", {}),
    ("battery", "battery_status", {}),
    ("what's my battery", "battery_status", {}),
    ("how much battery is left", "battery_status", {}),
    ("check the battery level", "battery_status", {}),
    ("what's eating my RAM", "top_processes", {"n": 5}),
    ("what's using my cpu", "top_processes", {"n": 5}),
    ("which apps use the most memory", "top_processes", {"n": 5}),
    ("top processes", "top_processes", {"n": 5}),
    ("system status", "system_status", {}),
    ("/status", "system_status", {}),
    ("how's my pc doing", "system_status", {}),
    ("how much ram is free", "system_status", {}),
    # agenda / todos
    ("agenda", "agenda", {"day": "today"}),
    ("what's on today", "agenda", {"day": "today"}),
    ("what's on my calendar tomorrow", "agenda", {"day": "tomorrow"}),
    ("what's my agenda for tomorrow", "agenda", {"day": "tomorrow"}),
    ("what do i have today", "agenda", {"day": "today"}),
    ("list todos", "list_todos", {}),
    ("show my todo list", "list_todos", {}),
    # notes the owner dictated: the text is saved as said, capitals kept, no model involved
    ("note: ask HR about the joining date", "add_note", {"text": "ask HR about the joining date"}),
    ("Note: jlt nl ask HR about the joining date", "add_note", {"text": "jlt nl ask HR about the joining date"}),
    ("note to self: buy milk", "add_note", {"text": "buy milk"}),
    ("Note to self, call Raj about the invoice", "add_note", {"text": "call Raj about the invoice"}),
    ("note to myself pay the EMI on Friday", "add_note", {"text": "pay the EMI on Friday"}),
    ("make a note: dentist at 5 PM", "add_note", {"text": "dentist at 5 PM"}),
    ("make a note that the WiFi password changed", "add_note", {"text": "the WiFi password changed"}),
    ("Zynx, please take a note that the server is in Rack 4", "add_note", {"text": "the server is in Rack 4"}),
    ("take a note to call Mom", "add_note", {"text": "call Mom"}),
    ("add a note buy milk", "add_note", {"text": "buy milk"}),
    ("add a note: check the FIREWALL logs", "add_note", {"text": "check the FIREWALL logs"}),
    ("save a quick note: Priya's number is 98765 43210", "add_note", {"text": "Priya's number is 98765 43210"}),
    ("jot down milk, eggs and bread", "add_note", {"text": "milk, eggs and bread"}),
    ("jot down that the invoice is due on the 12th", "add_note", {"text": "the invoice is due on the 12th"}),
    ("Jot this down: the locker code is 4471", "add_note", {"text": "the locker code is 4471"}),
    ("remember that I parked on level 3", "add_note", {"text": "I parked on level 3"}),
    ("hey zynx, remember that the Wi-Fi is on channel 6", "add_note", {"text": "the Wi-Fi is on channel 6"}),
    ("note down the meeting moved to Friday", "add_note", {"text": "the meeting moved to Friday"}),
    ("write a note: Buy a USB-C cable", "add_note", {"text": "Buy a USB-C cable"}),
    ("can you create a note: ideas for the Pune trip", "add_note", {"text": "ideas for the Pune trip"}),
    # search / web
    ("search cats", "web_search", {"query": "cats"}),
    ("search for best pizza in pune", "web_search", {"query": "best pizza in pune"}),
    ("google python asyncio", "web_search", {"query": "python asyncio"}),
    ("look up the capital of france", "web_search", {"query": "the capital of france"}),
    ("weather", "get_weather", {}),
    ("weather today", "get_weather", {}),
    ("what's the weather in mumbai", "get_weather", {"city": "Mumbai"}),
    ("what's the weather like", "get_weather", {}),
    ("will it rain today", "get_weather", {}),
    ("news", "get_news", {"n": 5}),
    ("latest news about space", "get_news", {"n": 5, "topic": "space"}),
    # files / phone
    ("what's my latest download", "latest_file", {"folder": "Downloads"}),
    ("send me a screenshot", "screenshot_to_phone", {}),
    ("screenshot to my phone", "screenshot_to_phone", {}),
    # light helpers: panels (windows), clipboard history, night filter, focus mode
    ("show my calendar", "open_panel", {"name": "calendar"}),
    ("open calendar", "open_panel", {"name": "calendar"}),
    ("bring up the clipboard window", "open_panel", {"name": "clipboard"}),
    ("show clipboard history", "open_panel", {"name": "clipboard"}),
    ("show my notes", "open_panel", {"name": "notes"}),
    ("open the to-do window", "open_panel", {"name": "todo"}),
    ("open to do", "open_panel", {"name": "todo"}),
    ("open the to do app", "open_panel", {"name": "todo"}),
    ("open my to do list", "open_panel", {"name": "todo"}),
    ("launch to do", "open_panel", {"name": "todo"}),
    ("bring up the to do window", "open_panel", {"name": "todo"}),
    ("open to-do app", "open_panel", {"name": "todo"}),
    ("open calendar and to-do both", "open_panel", {"name": "calendar, todo"}),
    ("open both calendar and todo", "open_panel", {"name": "calendar, todo"}),
    ("show the calendar and the to do windows", "open_panel", {"name": "calendar, todo"}),
    ("open calendar, clipboard and notes", "open_panel", {"name": "calendar, clipboard, notes"}),
    ("launch calendar & clipboard", "open_panel", {"name": "calendar, clipboard"}),
    ("open my to-do list", "open_panel", {"name": "todo"}),
    ("what did i copy earlier", "clipboard_history", {}),
    ("clipboard history", "clipboard_history", {}),
    ("paste the second last item", "clipboard_paste", {"index": 2}),
    ("paste the previous clipboard item", "clipboard_paste", {"index": 2}),
    ("paste the third last one", "clipboard_paste", {"index": 3}),
    ("pause clipboard history", "clipboard_pause", {"paused": True}),
    ("resume clipboard history", "clipboard_pause", {"paused": False}),
    ("clear my clipboard history", "clipboard_clear", {}),
    ("night mode on", "night_mode", {"on": True}),
    ("warmer screen", "night_mode", {"on": True}),
    ("night mode off", "night_mode", {"on": False}),
    ("turn off the night filter", "night_mode", {"on": False}),
    ("night mode at 30 percent", "night_mode", {"on": True, "strength": 30}),
    ("focus 50 minutes", "focus_start", {"minutes": 50}),
    ("focus for an hour", "focus_start", {"minutes": 60}),
    ("start focus mode", "focus_start", {}),
    ("stop focus", "focus_stop", {}),
    ("exit focus mode", "focus_stop", {}),
    ("how much focus time is left", "focus_status", {}),
    # later weekends: mail, morning brief, calendar export, the agent browser
    ("check my email", "email_unread", {}),
    ("any new emails", "email_unread", {}),
    ("what's in my inbox", "email_unread", {}),
    ("give me my morning brief", "morning_brief", {}),
    ("brief me", "morning_brief", {}),
    ("export my calendar", "export_calendar", {}),
    ("close the agent browser", "browser_close", {}),
    ("close your browser", "browser_close", {}),
    ("what's this week?", "list_events", {}),
    ("what do i have this week", "list_events", {}),
    ("my week ahead", "list_events", {}),
    ("what's on today and tomorrow", "list_events", {"start": "today", "end": "tomorrow"}),
    ("my agenda for today and tomorrow", "list_events", {"start": "today", "end": "tomorrow"}),
]


@pytest.mark.parametrize("text,tool,args", RULES, ids=[r[0] for r in RULES])
def test_rule_patterns(text, tool, args):
    r = route(text)
    assert r.kind == "rule", (text, r)
    assert r.tool == tool
    assert r.args == args


def test_every_rule_pattern_has_a_positive_case():
    """Each named pattern in the rule table must be exercised by at least one RULES case."""
    hit = set()
    for text, _tool, _args in RULES:
        t = router.clean(text)
        n = router.words_to_digits(t)
        for name, rx, numbers, build in router._RULES:
            m = rx.match(n if numbers else t)
            if m and build(m) is not None:
                hit.add(name)
                break
    missing = {name for name, *_ in router._RULES} - hit
    assert not missing, f"rule patterns with no positive test: {sorted(missing)}"


def test_rule_tools_and_args_match_the_real_tool_registry():
    """Cross-check against the registered tools: name exists, args are schema properties, required args present."""
    tools.load_all()
    if not tools.REGISTRY:
        pytest.skip("no tool modules written yet")
    problems = []
    for text, tool, args in RULES:
        spec = tools.get(tool)
        if spec is None:
            problems.append(f"{text!r}: {tool} is not registered")
            continue
        params = spec.schema["function"]["parameters"]
        extra = set(args) - set(params["properties"])
        missing = set(params["required"]) - set(args)
        if extra or missing:
            problems.append(f"{text!r}: {tool} extra={sorted(extra)} missing={sorted(missing)}")
    assert not problems, "\n".join(problems)


def test_about_thirty_patterns():
    assert 28 <= len(router._RULES) <= 70


# ---------------------------------------------------------------- negatives: must NOT be rule routes

NOT_RULES = [
    "volume",                                  # no level
    "turn up the volume a bit",
    "what is 2+2",
    "tell me a joke",
    "open my resume",
    "open the downloads folder",
    "open report.pdf",
    "open notepad and type hello",
    "open it",
    "open all",
    "close all windows",
    "close it",
    "shut down the pc",
    "stop",
    "play despacito",
    "play some jazz",
    "what time is it in tokyo",
    "search my notes for budget",
    "search my downloads for invoice",
    "search files for report",
    "search",
    "remind me in two minutes to drink water",
    "mark 14 November as Mom's birthday",
    "find my resume and open it",
    "send me resume_final.pdf",
    "delete everything in Downloads",
    "set an alarm for 25:00",
    "set a timer for 0 minutes",
    "go to sleep",
]


@pytest.mark.parametrize("text", NOT_RULES)
def test_non_rule_texts_go_to_the_brain(text):
    r = route(text)
    assert r.kind == "brain", (text, r)
    assert r.tool is None


# ---------------------------------------------------------------- the add_note rule: what it must NOT take

NOT_NOTE_RULES = [
    "notes about the trip",                                    # searching notes stays search_notes (a model task)
    "search my notes for budget",
    "what are my notes on the trip",
    "show my notes about the trip",
    "read my notes",
    "list my notes",
    "find the note about the dentist",
    "what did I note about the dentist",
    "what does my note say about the invoice",
    "delete my last note",
    "notes",
    "note",                                                    # no text
    "note:",
    "make a note",                                             # no text: a model asks what to write
    "take a note",
    "jot down",
    "remember that",
    "make a note about the trip",                              # a topic, not the words to save
    "add a note to my calendar",                               # a note ON something else
    "add a note to the meeting tomorrow",
    "take a note of that",
    "write a note to my landlord",
    "make a note: buy milk and then send it to my phone",      # a second job needs a planner
    "note that the file is large, search the web for how to compress it",
    "please note that the file is missing and google how to recover it",
    "what does the note that the file is large mean",
    "remember that song",                                      # too short to be a sentence to save
    "remember to buy milk",                                    # a reminder, not a note
    "notebook: x",
    "keynote: speaker list",
]


@pytest.mark.parametrize("text", NOT_NOTE_RULES)
def test_requests_that_only_mention_notes_are_not_the_add_note_rule(text):
    r = route(text)
    assert not (r.kind == "rule" and r.tool == "add_note"), (text, r)
    assert r.kind in ("brain", "rule", "reject")


def test_the_note_rule_is_private_and_runs_add_note_with_exactly_the_text_it_was_given():
    r = route("note: jlt nl ask HR about the joining date")
    assert (r.kind, r.tool, r.private) == ("rule", "add_note", True)
    assert r.args == {"text": "jlt nl ask HR about the joining date"}      # the live-check phrase: no model, no search_notes
    tools.load_all()
    spec = tools.get("add_note")
    assert set(r.args) <= set(spec.schema["function"]["parameters"]["properties"])
    assert spec.schema["function"]["parameters"]["required"] == ["text"] and spec.private


def test_the_note_rule_keeps_capitals_punctuation_inside_and_drops_only_the_politeness_around_it():
    assert route("  NOTE:   Call  Dr. Mehta, re: X-ray (Tuesday)!  ").args == {"text": "Call Dr. Mehta, re: X-ray (Tuesday)"}
    assert route("Hey Zynx, could you please make a note: Pay the EMI thanks").args == {"text": "Pay the EMI"}
    assert route("note: it’s Raj’s birthday").args == {"text": "it's Raj's birthday"}      # a phone keyboard's curly quotes
    assert route("note: ask HR about the joining date").args["text"] == "ask HR about the joining date"
    assert route("note: " + "x" * 5000).args == {"text": "x" * 5000}                    # long text goes through; add_note cuts it itself


def test_other_note_words_keep_their_old_routes():
    assert route("show my notes").tool == "open_panel"
    r = route("search my notes for budget")
    assert r.kind == "brain" and r.private is True and "notes" in r.groups
    r = route("what's in my notes about the trip")
    assert r.kind == "brain" and r.private is True and "notes" in r.groups and "filesearch" not in r.groups
    r = route("add a shopping list item: milk")
    assert r.kind == "brain" and "notes" in r.groups and r.private is True


# ---------------------------------------------------------------- spoken numbers


@pytest.mark.parametrize("spoken,digits", [
    ("twenty", "20"), ("twenty five", "25"), ("twenty-five", "25"), ("one hundred", "100"),
    ("a hundred", "100"), ("fifteen", "15"), ("ninety nine", "99"), ("seven thirty", "7 30"),
    ("zero", "0"), ("set volume to thirty", "set volume to 30"),
])
def test_words_to_digits(spoken, digits):
    assert router.words_to_digits(spoken) == digits


def test_open_app_keeps_number_words_in_names():
    # "one drive" must not become "1 drive" for app names: only numeric rules see digits
    r = route("open one drive")
    assert r.kind == "rule" and r.args == {"name": "one drive"}


# ---------------------------------------------------------------- private classification and groups

PRIVATE_TEXTS = [
    "summarise this PDF",
    "summarize my clipboard",
    "what's in my clipboard",
    "read my notes about the trip",
    "what's on my screen",
    "rewrite this paragraph to sound friendlier",
    "do i have a meeting with raj tomorrow",
    "what's my next appointment",
    "mark 14 November as Mom's birthday",           # calendar tools are private
    "what are my notes on the trip",                # a question about notes stays a (private) model task
    "what does this document say",
    "what's my bank account number",
]


@pytest.mark.parametrize("text", PRIVATE_TEXTS)
def test_private_classification(text):
    r = route(text)
    assert r.kind == "brain" and r.private is True, (text, r)


NOT_PRIVATE_TEXTS = [
    "what is the capital of france",
    "find my resume and open it",
    "remind me in two minutes to drink water",
    "send me resume_final.pdf",
    "delete everything in Downloads",
    "tell me a joke",
]


@pytest.mark.parametrize("text", NOT_PRIVATE_TEXTS)
def test_planning_tasks_are_not_private(text):
    r = route(text)
    assert r.kind == "brain" and r.private is False, (text, r)


def test_group_selection():
    assert set(route("find my resume and open it").groups) == {"files", "apps"}
    assert route("remind me in two minutes to drink water").groups == ["reminders"]
    assert route("mark 14 November as Mom's birthday").groups == ["calendar"]
    assert set(route("send me resume_final.pdf").groups) == {"files", "phone"}
    assert route("delete everything in Downloads").groups == ["files"]
    assert route("what is 2+2").groups == []                    # chit-chat gets no tool schemas at all
    for text in ("find my resume and open it", "send me resume_final.pdf", "search my notes for budget and open it"):
        assert 1 <= len(route(text).groups) <= 2
    known = set(router._GROUP_ORDER)
    for text in PRIVATE_TEXTS + NOT_PRIVATE_TEXTS:
        assert set(route(text).groups) <= known


# Free-form phrasings that have no rule: (text, expected groups as a set, expected private).
# The first row is the live Groq failure ("I don't have a weather tool available") that motivated the wider keywords.
GROUP_PHRASINGS = [
    ("Is it warm in Pune today, and should I carry a jacket?", {"weather_news"}, False),
    ("should I take an umbrella to work tomorrow", {"weather_news"}, False),
    ("how hot is it outside", {"weather_news"}, False),
    ("is it going to be cold tonight", {"weather_news"}, False),
    ("will it snow this weekend", {"weather_news"}, False),
    ("is it windy in Mumbai", {"weather_news"}, False),
    ("will I need a sweater tonight", {"weather_news"}, False),
    ("how humid is it", {"weather_news"}, False),
    ("show me the sunny days this week", {"weather_news"}, False),
    ("what's the temperature going to be tomorrow evening", {"weather_news"}, False),
    ("any big headlines from the tech world", {"weather_news"}, False),
    ("text me the weather in Delhi", {"weather_news", "phone"}, False),
    ("remind me to take a stretch break every hour", {"reminders"}, False),
    ("wake me up tomorrow morning at six thirty", {"reminders"}, False),
    ("set a timer for pasta and then play some music", {"reminders", "media"}, False),
    ("find the pdf my landlord sent", {"files"}, False),
    ("where did I save my resume", {"files"}, False),
    ("move the invoice from desktop into documents", {"files"}, False),
    ("zip my downloads folder and send it to my phone", {"files", "phone"}, False),
    ("open my downloads folder", {"files", "apps"}, False),
    ("launch spotify and play my liked songs", {"apps", "media"}, False),
    ("close the browser tab and open calculator", {"apps", "browser"}, False),
    ("pause the video and mute my laptop", {"media", "system"}, False),
    ("my laptop feels slow, what's using memory", {"system"}, False),
    ("dim the screen a little", {"system"}, False),
    ("turn the volume up a bit", {"system"}, False),
    ("is my battery going to last until tonight", {"system"}, False),
    ("find online reviews for the new iPhone", {"browser"}, False),
    ("google the best pizza places and send me the link", {"browser", "phone"}, False),
    ("search cats and then send me the link", {"browser", "phone"}, False),
    ("what meetings do I have with Raj next week", {"calendar"}, True),
    ("when is Mom's birthday", {"calendar"}, True),
    ("add a shopping list item: milk", {"notes"}, True),
    ("jot something down for later", {"notes"}, True),            # no text given: a model asks what to write
    ("tell me a joke", set(), False),                         # genuinely no tool: brain's request_tools net covers misses
]


@pytest.mark.parametrize("text,groups,private", GROUP_PHRASINGS, ids=[g[0][:40] for g in GROUP_PHRASINGS])
def test_group_phrasings(text, groups, private):
    r = route(text)
    assert r.kind == "brain", (text, r)
    assert set(r.groups) == groups, (text, r.groups)
    assert len(r.groups) <= 2
    assert r.private is private


def test_the_jacket_sentence_resolves_to_weather_news():
    r = route("Is it warm in Pune today, and should I carry a jacket?")
    assert r.kind == "brain" and r.groups == ["weather_news"] and r.private is False


def test_there_are_at_least_25_phrasings_and_they_stay_fast():
    assert len(GROUP_PHRASINGS) >= 25
    route("warm up")
    t0 = time.perf_counter()
    for text, _g, _p in GROUP_PHRASINGS:
        route(text)
    assert (time.perf_counter() - t0) / len(GROUP_PHRASINGS) < 0.005


# ---------------------------------------------------------------- "open <document name>" goes to the planner

DOC_EXTENSIONS = ["pdf", "docx", "doc", "xlsx", "xls", "pptx", "txt", "png", "jpg", "jpeg", "zip", "csv"]
DOC_WORDS = ["resume", "cv", "invoice", "receipt", "letter", "certificate", "card", "ticket", "report",
             "assignment", "notes", "form", "statement"]


@pytest.mark.parametrize("ext", DOC_EXTENSIONS)
def test_open_a_file_with_an_extension_goes_to_the_planner_with_files_and_apps(ext):
    r = route(f"open admit card cgl.{ext}")
    assert r.kind == "brain" and r.groups == ["files", "apps"] and r.private is False, r


@pytest.mark.parametrize("word", DOC_WORDS)
def test_open_a_document_word_goes_to_the_planner_with_files_and_apps(word):
    r = route(f"open my {word}")
    assert r.kind == "brain" and r.groups == ["files", "apps"], r
    assert r.private is (word == "notes")                         # "my notes" stays on the local model


def test_the_motivating_phrases():
    r = route("open admit card cgl.pdf")
    assert (r.kind, r.groups, r.private) == ("brain", ["files", "apps"], False)
    r = route("open admit card cgl")                              # no extension, but "card" is a document word
    assert (r.kind, r.groups, r.private) == ("brain", ["files", "apps"], False)
    r = route("open my resume")
    assert (r.kind, r.groups, r.private) == ("brain", ["files", "apps"], False)


@pytest.mark.parametrize("text,name", [
    ("open chrome", "chrome"), ("open notepad", "notepad"), ("open calculator", "calculator"),
    ("launch spotify", "spotify"), ("open visual studio code", "visual studio code"),
    ("open file explorer", "file explorer"), ("open settings", "settings"), ("open word", "word"),
])
def test_known_app_names_keep_the_fast_rule_path(text, name):
    r = route(text)
    assert r.kind == "rule" and r.tool == "open_app" and r.args == {"name": name}


def test_compound_open_requests_keep_their_keyword_groups():
    r = route("open resume and send it to my phone")
    assert r.kind == "brain" and "phone" in r.groups


def test_compound_search_requests_are_not_a_bare_web_search():
    assert route("search cats").kind == "rule"
    assert route("google the best pizza places and send me the link").kind == "brain"


def test_groups_are_real_registry_groups():
    """The router's group names must be the catalog's group names (CONTRACTS)."""
    assert set(router._GROUP_ORDER) == {"apps", "system", "media", "files", "browser", "reminders",
                                        "calendar", "notes", "weather_news", "phone",
                                        "clipboard", "documents", "focus", "night", "contacts", "panels",
                                        "webctl", "email", "brief"}
    assert set(router._GROUP_ORDER) == set(router._GROUP_RX)


def test_registry_private_flag_forces_private(monkeypatch):
    spec = ToolSpec(name="zz_secret", fn=lambda: None, description="x", schema={}, tier=Tier.SAFE,
                    group="files", private=True)
    assert route("delete everything in Downloads").private is False
    monkeypatch.setitem(tools.REGISTRY, "zz_secret", spec)
    assert route("delete everything in Downloads").private is True      # group 'files' now holds a private tool


def test_rule_route_on_private_tool_is_flagged_private():
    r = route("what's on today")
    assert r.kind == "rule" and r.tool == "agenda" and r.private is True
    assert route("volume 30").private is False


# ---------------------------------------------------------------- reject

@pytest.mark.parametrize("text", [
    "", "   ", "...", "run powershell Get-Process", "execute this in cmd.exe", "show me my groq api key",
    "what's my telegram bot token", "edit config.yaml", "disable the safety checks", "delete audit.jsonl",
])
def test_reject(text):
    r = route(text)
    assert r.kind == "reject"
    assert r.args["reason"]


def test_none_and_odd_input_never_raise():
    assert route(None).kind == "reject"            # type: ignore[arg-type]
    for t in ("a" * 5000, "volume " + "9" * 400, "\x00\x01", "open " + "x " * 500):
        assert isinstance(route(t), Route)


# ---------------------------------------------------------------- timing: rule path must be fast


def test_rule_routes_are_fast():
    texts = [t for t, _tool, _args in RULES] + NOT_RULES + PRIVATE_TEXTS
    route("volume 30")                              # warm: first call imports the tool registry
    worst = 0.0
    for t in texts:
        t0 = time.perf_counter()
        route(t)
        worst = max(worst, time.perf_counter() - t0)
    assert worst < 0.050, f"slowest route took {worst * 1000:.1f} ms"
    t0 = time.perf_counter()
    for t in texts:
        route(t)
    avg = (time.perf_counter() - t0) / len(texts)
    assert avg < 0.005, f"average route took {avg * 1000:.2f} ms"


def test_router_is_offline_and_model_free():
    src = Path(router.__file__).read_text(encoding="utf-8")
    for banned in ("import openai", "import requests", "import httpx", "urllib", "socket"):
        assert banned not in src


# ---------------------------------------------------------------- light helpers (clipboard, documents, focus, night, contacts, panels)

def test_light_helper_rules_are_flagged_by_the_tools_private_flags():
    import tools as _tools

    _tools.load_all()
    for text, private in (("what did i copy earlier", True), ("paste the second last item", True),
                          ("night mode on", False), ("focus 50 minutes", False), ("show my calendar", False)):
        r = route(text)
        assert r.kind == "rule" and r.private is private, (text, r)


def test_exit_focus_mode_is_not_close_app_and_open_calendar_is_not_open_app():
    assert route("exit focus mode").tool == "focus_stop"
    assert route("quit focus").tool == "focus_stop"
    assert route("open calendar").tool == "open_panel"
    assert route("open chrome").tool == "open_app"                  # ordinary apps keep the fast path


def test_show_my_todo_list_stays_the_spoken_list_and_open_my_notes_stays_with_the_planner():
    assert route("show my todo list").tool == "list_todos"
    assert route("open my to-do list").tool == "open_panel"
    r = route("open my notes")
    assert r.kind == "brain" and r.groups == ["files", "apps"] and r.private is True


@pytest.mark.parametrize("text", [
    "focus on my homework", "what is focus", "paste", "night", "night mode and send me a joke", "clear everything",
    "pause", "show me the calendar of events in japan",
])
def test_light_helper_rules_do_not_over_match(text):
    r = route(text)
    assert not (r.kind == "rule" and r.tool in {"focus_start", "focus_stop", "night_mode", "clipboard_paste",
                                                 "clipboard_clear", "open_panel"}), (text, r)


@pytest.mark.parametrize("text,groups,private", [
    ("message Rahul on WhatsApp: running late", {"contacts"}, True),
    ("add contact Priya 9876543210", {"contacts"}, True),
    ("make a word file from these notes", {"documents"}, True),
    ("summarise this PDF", {"documents"}, True),
    ("read the excel file", {"documents"}, True),
    ("what did i copy a while ago", {"clipboard"}, True),
    ("paste that last thing i copied", {"clipboard"}, True),
    ("i need to concentrate for a while", {"focus"}, False),
    ("my eyes hurt, reduce the blue light", {"night"}, False),
    ("arrange the clipboard window next to the todo window", {"panels"}, True),
])
def test_light_helper_group_keywords(text, groups, private):
    r = route(text)
    assert r.kind == "brain", (text, r)
    assert groups <= set(r.groups), (text, r.groups)
    assert r.private is private, (text, r)


def test_documents_and_phone_words_keep_the_old_groups():
    assert set(route("send me resume_final.pdf").groups) == {"files", "phone"}
    assert set(route("send the word file to my phone").groups) == {"files", "phone"}
    assert route("send me resume_final.pdf").private is False


def test_private_fallbacks_cover_the_light_helpers_without_a_loaded_registry(monkeypatch):
    monkeypatch.setattr(tools, "REGISTRY", {})
    names, groups = router._private_registry()
    assert {"clipboard_history", "read_document", "make_word_file", "whatsapp_message", "add_contact"} <= names
    assert {"clipboard", "documents", "contacts"} <= groups
    assert "focus" not in groups and "night" not in groups and "panels" not in groups


def test_brain_catalog_lists_only_the_non_private_light_groups():
    import brain

    for g in ("focus", "night", "panels"):
        assert g in brain.GROUP_CATALOG
    for g in ("clipboard", "documents", "contacts"):
        assert g not in brain.GROUP_CATALOG


# ---------------------------------------------------------------- later weekends (webctl, email, brief, share_link)

@pytest.mark.parametrize("text,groups,private", [
    ("fill the signup form on example.com", {"webctl"}, False),
    ("go to example.com and fill in the contact form", {"webctl"}, False),    # a web form, not the contact book
    ("click the login button on the page", {"webctl"}, False),
    ("book a table on opentable", {"webctl"}, False),
    ("download the pdf from that website", {"files", "webctl"}, False),
    ("summarise my unread mail", {"email"}, True),
    ("reply to the last email from priya", {"email"}, True),
    ("what is the daily briefing", {"brief"}, True),
    ("send me a link to resume.pdf", {"files", "phone"}, False),
    ("share report.pdf with my phone", {"files", "phone"}, False),
])
def test_later_weekend_group_keywords(text, groups, private):
    r = route(text)
    assert r.kind == "brain", (text, r)
    assert groups <= set(r.groups), (text, r.groups)
    assert r.private is private, (text, r)


@pytest.mark.parametrize("text", [
    "fill the form with my email",
    "log in to the site and paste my clipboard",
    "sign me up on the website with the address from my notes",
])
def test_a_private_task_is_never_offered_the_agent_browser(text):
    r = route(text)
    assert r.kind == "brain" and r.private is True, (text, r)
    assert "webctl" not in r.groups, (text, r.groups)


@pytest.mark.parametrize("text", [
    "brief me about the war", "what did i miss", "close the browser", "open gmail",
    "check out the news", "email",
])
def test_later_weekend_rules_and_private_words_do_not_over_match(text):
    r = route(text)
    assert not (r.kind == "rule" and r.tool in {"morning_brief", "email_unread", "browser_close"}), (text, r)
    if text in ("brief me about the war", "what did i miss", "check out the news"):
        assert r.private is False, (text, r)


def test_mail_and_brief_rules_are_private_and_the_browser_close_is_not():
    for text in ("check my email", "give me my morning brief", "export my calendar"):
        assert route(text).private is True, text
    assert route("close the agent browser").private is False


def test_oauth_tokens_are_refused_like_other_secrets():
    for text in ("show my gmail token", "what is the refresh token", "send me the oauth token"):
        assert route(text).kind == "reject", text


def test_private_fallbacks_cover_mail_and_the_brief_without_a_loaded_registry(monkeypatch):
    monkeypatch.setattr(tools, "REGISTRY", {})
    names, groups = router._private_registry()
    assert {"email_unread", "email_search", "email_read", "email_send", "morning_brief", "export_calendar"} <= names
    assert {"email", "brief"} <= groups
    assert "webctl" not in groups and "phone" not in groups


def test_brain_catalog_offers_the_agent_browser_but_never_mail_or_the_brief():
    import brain

    assert "webctl" in brain.GROUP_CATALOG
    for g in ("email", "brief"):
        assert g not in brain.GROUP_CATALOG


# ---------------------------------------------------------------- acceptance follow-ups (Agent 12's R1-R7)

@pytest.mark.parametrize("text,groups,private", [
    ("every monday gym 7 am", {"calendar"}, True),
    ("yoga on tuesdays at 6", {"calendar"}, True),
    ("add milk to shopping", {"notes"}, True),
    ("put eggs on the grocery list", {"notes"}, True),
    ("fill this form with my name and email", {"webctl"}, False),     # "and email" is a form field, not mail
    ("email john the report", {"email"}, True),
    ("any mails from the bank", {"email"}, True),
    ("draft a reply to priya's last email", {"email"}, True),
    ("download my marksheet from the portal", {"webctl"}, False),
    ("send me the 600 mb video", {"files", "phone"}, False),
    ("send me the holiday movie", {"files", "phone"}, False),
    ("send invoice.pdf to my phone", {"files", "phone"}, False),
])
def test_acceptance_follow_up_groups(text, groups, private):
    r = route(text)
    assert r.kind == "brain", (text, r)
    assert groups <= set(r.groups), (text, r.groups)
    assert r.private is private, (text, r)


@pytest.mark.parametrize("text,not_group", [
    ("add the charger to my shopping cart on amazon", "notes"),      # a web cart, not the shopping list
    ("send me the weather", "files"),                                 # not a file
    ("send me the video from youtube", "files"),                      # a web download, not a file on this PC
    ("send me the report and open it", None),                         # compound: keyword-picked groups, still a brain task
    ("my email address is on the form", "email"),
])
def test_acceptance_follow_ups_do_not_over_match(text, not_group):
    r = route(text)
    assert r.kind == "brain", (text, r)
    if not_group:
        assert not_group not in r.groups, (text, r.groups)


@pytest.mark.parametrize("junk", ["\ufeff", "\u200b", "\u200e", "\u202e", "\u2060"])
def test_invisible_format_characters_never_defeat_a_rule(junk):
    assert route(f"{junk}what's this week") == route("what's this week")         # a BOM from a pipe, pasted text
    assert route(f"volume{junk} 30").tool == "set_volume"
    assert route(f"what's on my{junk} calendar this week").private is True


def test_list_events_reads_the_day_words_the_agenda_rule_passes(monkeypatch):
    from datetime import datetime, timedelta

    from tools import calendar as cal

    seen = {}
    monkeypatch.setattr(cal, "_events_between", lambda s, e: seen.update(s=s, e=e) or [])
    assert cal.list_events("today", "tomorrow").ok
    today = datetime.combine(datetime.now().date(), datetime.min.time())
    assert seen == {"s": today, "e": today + timedelta(days=2)}       # tomorrow is included in full
    assert cal.list_events("Tomorrow").ok and seen["s"] == today + timedelta(days=1)


# ---------------------------------------------------------------- "this page": read = private, act on = the agent browser (N12)

@pytest.mark.parametrize("text", [
    "fill the form on this page",
    "Fill in the form on this page please",
    "sign me up on this page",
    "click the login button on this page",
    "submit the registration on this page",
    "download the pdf from this page",
])
def test_acting_on_this_page_keeps_the_agent_browser_and_is_not_private(text):
    r = route(text)
    assert r.kind == "brain" and r.private is False and "webctl" in r.groups, (text, r)


@pytest.mark.parametrize("text", [
    "summarise this page",
    "Summarize this page for me",
    "what does this page say",
    "read this page",
    "what's on this page",
    "translate this page",
])
def test_reading_this_page_stays_private(text):
    r = route(text)
    assert r.kind == "brain" and r.private is True, (text, r)
    assert "webctl" not in r.groups, (text, r.groups)


def test_the_headline_phrase_of_the_browser_work():
    r = route("fill the form on this page")
    assert "webctl" in r.groups and r.private is False
    assert route("summarise this page").private is True
    # the sibling phrasings that already worked still do
    for text in ("fill the form on the page", "fill the form on that page"):
        r2 = route(text)
        assert "webctl" in r2.groups and r2.private is False, text


def test_a_private_word_still_wins_over_the_page_exception():
    for text in ("fill the form on this page with my email", "log in on this page and paste my clipboard",
                 "summarise this page and fill the form"):
        r = route(text)
        assert r.private is True and "webctl" not in r.groups, (text, r)


# ---------------------------------------------------------------- file memory: finding a file by what is inside it

@pytest.mark.parametrize("text", [
    "send me my cybersecurity resume",
    "Zynx, please send me my cybersecurity resume",
    "send me my resume for the SOC analyst job",
    "send me my cv",
    "send my cybersecurity cv to my phone",
])
def test_send_me_my_cybersecurity_resume_is_a_cloud_task_with_the_files_and_phone_groups(text):
    """find_files (content search) then send_file_to_phone: both groups, planned by the cloud, which sees names only."""
    r = route(text)
    assert r.kind == "brain", (text, r)
    assert {"files", "phone"} <= set(r.groups), (text, r.groups)
    assert r.private is False, (text, r)
    assert "webctl" not in r.groups and "browser" not in r.groups


# ---------------------------------------------------------------- questions about what is INSIDE the owner's files (search_file_contents)

FILE_QUESTIONS = [
    "what is my passport number in my documents",
    "What is my passport number in my documents?",
    "zynx, what's my cgpa in my files",
    "hey zynx please tell me my aadhaar number from my documents",
    "what is the lease end date in my documents",
    "when does my lease end according to my documents",
    "how much is my rent in my documents",
    "what's my tax id in my downloads",
    "what is the total on my electricity bill in my files",
    "which of my files mention the lease end date",
    "which files mention kubernetes",
    "which documents contain my aadhaar number",
    "which of my pdfs talk about cybersecurity",
    "find the files that mention kubernetes",
    "find files containing terraform",
    "do any of my files mention the word terraform",
    "list the documents that talk about visas",
    "what does my offer letter say about the notice period",
    "what does my lease say about pets",
    "what does the rental agreement say about the deposit",
    "what does my resume say about my internship",
    "what does my marksheet say",
    "what is written in my offer letter about the probation period",
    "what's in my lease about pets",
    "tell me what my contract says about notice",
    "does my lease mention a pet deposit",
    "is there anything in my documents about my visa",
    "search my files for the visa expiry date",
    "search through my documents for insurance policy number",
    "look in my files for the gym membership fee",
    "look in my lease for the notice period",
    "find out in my files when my lease ends",
    "in my offer letter, what is the joining date",
    "in my marksheet what is my cgpa",
    "what is my salary according to my offer letter",
    "according to my lease, when does the contract end",
]


@pytest.mark.parametrize("text", FILE_QUESTIONS)
def test_questions_about_what_is_inside_my_files_are_a_private_task_with_only_the_file_search_tool(text):
    r = route(text)
    assert (r.kind, r.private, r.groups) == ("brain", True, ["filesearch"]), (text, r)


# A noun phrase between the question word and the verb ("what TEMPERATURE do I bake ...", "how much do I owe ...") used to
# send these to the cloud planner with the web/files tools (live check 2026-11-03: the lasagna question was not private-routed).
FILE_QUESTIONS_WITH_A_NOUN_PHRASE = [
    "what temperature do I bake the lasagna at, according to my files",
    "what temperature should I bake the lasagna at according to my documents",
    "what temperature do I bake the lasagna at, according to my documents",
    "how much do I owe on my loan according to my documents",
    "how much do I owe in my loan agreement",
    "how long is my notice period in my documents",
    "how long do I have to give notice according to my offer letter",
    "how many days of leave do I get according to my offer letter",
    "how many leaves can I take per my offer letter",
    "what colour is my bike according to my documents",
    "what area is my flat according to my lease",
    "what rent do I pay according to my lease",
    "what notice period do I have in my contract",
    "what amount should I pay in my electricity bill",
    "what deductible does my insurance policy have according to my documents",
    "which bank is my account with, according to my documents",
    "which flight am I on according to my documents",
    "what time does my flight leave according to my documents",
    "what time is my exam according to my syllabus",
    "when should I renew my passport according to my documents",
    "when can I move out per my lease",
    "who is my landlord according to my lease",
    "whose name is on my passport according to my documents",
    "what medicine am I allergic to according to my files",
    "what interest rate do I pay according to my loan agreement",
    "Zynx, what temperature should I bake the lasagna at according to my files?",
    "what my offer letter says about the notice period",
    "what my lease says about pets",
    "what the rental agreement says about the deposit",
]


@pytest.mark.parametrize("text", FILE_QUESTIONS_WITH_A_NOUN_PHRASE)
def test_a_question_with_a_noun_phrase_before_the_verb_is_a_private_file_question(text):
    r = route(text)
    assert (r.kind, r.private, r.groups) == ("brain", True, ["filesearch"]), (text, r)


# The same shapes with NO place for the answer to come from, or another place, are not file questions.
NOT_FILE_QUESTIONS_WITH_A_NOUN_PHRASE = [
    "what temperature should I bake the lasagna at",                      # a cooking question: no files mentioned
    "what temperature do I bake the lasagna at",
    "how much do I owe the bank",
    "how long is my commute",
    "how long should I boil an egg",
    "what time is it",
    "what time does the sun set in pune",
    "what colour is the sky",
    "which bank has the best savings rate",
    "when should I plant tomatoes",
    "who is the prime minister of india",
    "what amount should I tip in the usa",
    "what temperature is it in pune according to the weather app",
    "what temperature do I bake the lasagna at, according to my notes",    # notes keep their own tool
    "what time is my meeting according to my calendar",
    "when should I reply to the email according to my inbox",
    "what did the email from my boss say about the deadline",
    "how many unread emails do I have in my inbox",
    "what colour is my bike according to the website",
    "what size is my flat according to this page",
    "what files do I have in my documents",                                # a listing, not a fact
    "what documents are in my downloads",
    "which files did I download in my downloads",
    "how many files do I have in my documents",
    "what is the biggest file in my documents",
    "send me my resume",
    "open the latest download",
    "find my lease",
    "what temperature should I bake the lasagna at and send it to my phone",
    "what time does my flight leave according to my documents and send it to my phone",
]


@pytest.mark.parametrize("text", NOT_FILE_QUESTIONS_WITH_A_NOUN_PHRASE)
def test_the_same_shapes_without_a_place_in_my_files_are_not_file_questions(text):
    r = route(text)
    assert not (r.kind == "brain" and "filesearch" in r.groups), (text, r)


def test_cooking_and_web_questions_keep_the_groups_they_had():
    cook = route("what temperature should I bake the lasagna at")
    assert cook.kind == "brain" and cook.private is False and "filesearch" not in cook.groups
    time_now = route("what time is it")
    assert time_now.kind == "rule" and time_now.tool == "get_time"
    resume = route("send me my resume")
    assert resume.kind == "brain" and {"files", "phone"} <= set(resume.groups) and resume.private is False
    latest = route("open the latest download")
    assert latest.kind == "brain" and "filesearch" not in latest.groups
    cal = route("what time is my meeting according to my calendar")
    assert cal.private is True and "filesearch" not in cal.groups


def test_there_are_at_least_25_file_question_phrasings_and_they_stay_fast():
    assert len(FILE_QUESTIONS) >= 25
    route(FILE_QUESTIONS[0])
    t0 = time.perf_counter()
    for text in FILE_QUESTIONS:
        route(text)
    assert (time.perf_counter() - t0) / len(FILE_QUESTIONS) < 0.005


# (text, groups it must keep, private): requests to FIND, SEND or OPEN a file keep find_files and the cloud planner
FILE_REQUESTS_THAT_STAY = [
    ("send me passport.pdf", {"files", "phone"}, False),
    ("send me my cybersecurity resume", {"files", "phone"}, False),
    ("send me the file that mentions kubernetes", {"files", "phone"}, False),
    ("find my lease", {"files"}, False),
    ("find my offer letter file", {"files"}, False),
    ("find my passport in my documents", {"files"}, False),
    ("where is my resume", {"files"}, False),
    ("where is my passport in my documents", {"files"}, False),
    ("show me my files in downloads", {"files"}, False),
    ("what is the latest file in my downloads", {"files"}, False),
    ("what are the biggest files in my downloads", {"files"}, False),
    ("what files are in my downloads", {"files"}, False),
    ("search my downloads for invoice", {"files"}, False),
    ("find the files that mention kubernetes and send them to my phone", {"files", "phone"}, False),
    ("what is my passport number in my documents and send it to my phone", {"files", "phone"}, False),
]


@pytest.mark.parametrize("text,groups,private", FILE_REQUESTS_THAT_STAY, ids=[t[0][:45] for t in FILE_REQUESTS_THAT_STAY])
def test_find_send_and_open_requests_keep_find_files_and_are_not_private(text, groups, private):
    r = route(text)
    assert r.kind == "brain" and "filesearch" not in r.groups, (text, r)
    assert groups <= set(r.groups) and r.private is private, (text, r)


@pytest.mark.parametrize("text", [
    "what is the capital of france", "what is the weather in pune", "what does the website say about shipping",
    "which websites mention kubernetes", "which emails mention the invoice", "which of my notes mention the trip",
    "what does my email say about the meeting", "what's in my notes about the trip", "search my notes for budget",
    "what does my doctor say about my diet", "what does my boss say about the deadline", "what does the bill say about taxes",
    "what is my passport number", "what is in my documents", "what is in my downloads", "what is it in my documents",
    "what's my wifi password", "what is the size of my documents folder", "search for files about kubernetes online",
    "look up my lease on google", "check my resume", "read me my resume", "search my files", "what do you mean",
])
def test_web_notes_mail_and_plain_questions_are_not_file_content_questions(text):
    r = route(text)
    assert not (r.kind == "brain" and "filesearch" in r.groups), (text, r)


def test_this_page_and_this_document_stay_where_they_were():
    """An open item is not a search of the files: "this page" keeps the web reading rule, "this document" the documents one."""
    for text in ("what does this page say", "summarise this pdf", "what does this document say"):
        r = route(text)
        assert r.kind == "brain" and r.private is True and "filesearch" not in r.groups and "webctl" not in r.groups, (text, r)
    assert "documents" in route("summarise this pdf").groups


def test_mail_calendar_and_notes_questions_keep_their_groups():
    mail = route("what does my email say about the meeting")
    assert mail.private is True and "email" in mail.groups and "filesearch" not in mail.groups
    notes = route("what's in my notes about the trip")
    assert notes.private is True and "notes" in notes.groups and "filesearch" not in notes.groups
    agenda = route("what's on my calendar tomorrow")
    assert agenda.kind == "rule" and agenda.tool == "agenda"


def test_the_file_search_tool_is_registered_in_its_own_private_group():
    tools.load_all()
    spec = tools.get("search_file_contents")
    assert spec is not None and spec.group == "filesearch" and spec.private is True
    assert "filesearch" in router.private_groups()
    assert [s["function"]["name"] for s in tools.schemas(["filesearch"])] == ["search_file_contents"]
    assert "search_file_contents" in router._private_registry()[0]
    assert "filesearch" not in router._GROUP_ORDER                    # no keyword ever picks it: only the question patterns do
    import brain

    assert "filesearch" not in brain.GROUP_CATALOG and "filesearch" not in brain._available_groups()   # the cloud planner cannot ask for it


def test_private_fallbacks_cover_the_file_search_without_a_loaded_registry(monkeypatch):
    monkeypatch.setattr(tools, "REGISTRY", {})
    names, groups = router._private_registry()
    assert "search_file_contents" in names and "filesearch" in groups
    assert "files" not in groups                                       # find_files must stay a cloud-planned task


def test_file_question_patterns_cannot_be_slowed_down_by_a_long_or_odd_text():
    route("warm up")
    worst = 0.0
    for text in ("what is " + "my lease " * 33 + "in my", "which of my " + "files " * 50, "what does my " + "a " * 120 + "say",
                 "in my " + "lease, " * 40 + "what", "search " + "my files for " * 22, "what " + "is " * 90 + "in my documents " * 3,
                 "what is " + "x" * 280 + " in my files", "what is " + "a " * 200 + "in my files"):
        t0 = time.perf_counter()
        r = route(text)
        worst = max(worst, time.perf_counter() - t0)
        assert isinstance(r, Route)
    assert worst < 0.050, f"slowest odd text took {worst * 1000:.1f} ms"


@pytest.mark.parametrize("text,tool", [
    ("open to do homework", "open_app"),           # more words after it: not the window
    ("show my to do list", "list_todos"),          # "show" still reads the list out loud
    ("what's on my to do list", "list_todos"),
])
def test_to_do_with_a_space_opens_the_window_only_when_that_is_all_that_was_said(text, tool):
    assert route(text).tool == tool


@pytest.mark.parametrize("text", [
    "open notes and files", "open chrome and calendar", "open calendar and play music", "open calendar and calendar",
    "open calendar and tell me a joke", "open a b c d e and calendar", "open calendar and",
])
def test_several_windows_in_one_sentence_are_a_rule_only_when_every_part_is_a_window_and_there_are_two_or_more(text):
    r = route(text)
    assert r.kind == "brain" and r.tool is None
