"""Apps, system and media tools. All real-OS effects are mocked."""
from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import time
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_tools_common import RealOSCall, no_real_os, tree  # noqa: E402,F401  (fixtures)

import tools  # noqa: E402
import tools.apps as apps  # noqa: E402
import tools.media as media  # noqa: E402
import tools.system as system  # noqa: E402


def call(_tool: str, **kw):
    return tools.get(_tool).fn(**kw)


# ------------------------------------------------------------------ the guard itself

def test_the_os_guard_really_blocks_unmocked_calls():
    with pytest.raises(RealOSCall):
        os.startfile("notepad.exe")
    with pytest.raises(RealOSCall):
        ctypes.windll.user32.LockWorkStation()
    import webbrowser

    with pytest.raises(RealOSCall):
        webbrowser.open("https://example.com")


# ------------------------------------------------------------------ apps: open

@pytest.fixture
def start_menu(tmp_path, monkeypatch):
    base = tmp_path / "StartMenu"
    (base / "Sub").mkdir(parents=True)
    for n in ("Google Chrome.lnk", "Visual Studio Code.lnk", "Spotify.lnk", "Windows PowerShell.lnk",
              "PowerShell 7 (x64).lnk", "Uninstall Spotify.lnk", "Sub/Microsoft Word.lnk", "Command Prompt.lnk"):
        (base / n).write_bytes(b"")
    monkeypatch.setattr(apps, "_start_menu_dirs", lambda: [base])
    apps._index.update(at=0.0, items={})
    targets = {"Google Chrome": r"C:\Program Files\Google\Chrome\chrome.exe", "PowerShell 7 (x64)": r"C:\Program Files\PowerShell\7\pwsh.exe"}
    monkeypatch.setattr(apps, "_lnk_target", lambda p: targets.get(Path(p).stem, ""))
    yield base
    apps._index.update(at=0.0, items={})


def test_open_app_builtin_alias(monkeypatch):
    started = []
    monkeypatch.setattr(os, "startfile", lambda p, *a: started.append(p))
    r = call("open_app", name="Notepad")
    assert r.ok and started == ["notepad.exe"]
    r = call("open_app", name="calculator")
    assert r.ok and started[-1] == "calc.exe"
    r = call("open_app", name="settings")
    assert r.ok and started[-1] == "ms-settings:"


def test_open_app_start_menu_lookup(start_menu, monkeypatch):
    started = []
    monkeypatch.setattr(os, "startfile", lambda p, *a: started.append(p))
    r = call("open_app", name="chrome")
    assert r.ok and Path(started[-1]).name == "Google Chrome.lnk" and "Google Chrome" in r.cloud_view
    r = call("open_app", name="visual studio code")
    assert r.ok and Path(started[-1]).name == "Visual Studio Code.lnk"
    r = call("open_app", name="word")                                   # shortcut in a sub folder
    assert r.ok and Path(started[-1]).name == "Microsoft Word.lnk"
    r = call("open_app", name="spotfy")                                 # speech-to-text typo
    assert r.ok and Path(started[-1]).name == "Spotify.lnk"
    assert not any("Uninstall" in s for s in started)


def test_open_app_unknown_app_is_a_plain_failure(start_menu, monkeypatch):
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail("must not launch"))
    r = call("open_app", name="flurbnoodle")
    assert not r.ok and "couldn't find" in r.cloud_view


@pytest.mark.parametrize("name", [
    "powershell", "PowerShell", "windows powershell", "pwsh", "cmd", "command prompt", "terminal", "windows terminal",
    "regedit", "registry editor", "mmc", "msconfig", "python", "wsl", "powershell 7",
])
def test_open_app_never_opens_shells_or_admin_consoles(name, start_menu, monkeypatch):
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail(f"launched {p}"))
    r = call("open_app", name=name)
    assert not r.ok


def test_open_app_denies_a_shortcut_by_its_target_even_if_named_innocently(tmp_path, monkeypatch):
    base = tmp_path / "SM"
    base.mkdir()
    (base / "Totally Safe Tool.lnk").write_bytes(b"")
    monkeypatch.setattr(apps, "_start_menu_dirs", lambda: [base])
    apps._index.update(at=0.0, items={})
    monkeypatch.setattr(apps, "_lnk_target", lambda p: r"C:\Windows\System32\cmd.exe")
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail(f"launched {p}"))
    assert not call("open_app", name="totally safe tool").ok


@pytest.mark.parametrize("name", [
    r"C:\Windows\System32\cmd.exe", "notepad.exe /c calc", "..\\evil", "a/b", "x:y", "", "   ", "a" * 80,
    "calc && del *", 'x"y', "a|b", "a\nb",
])
def test_open_app_rejects_paths_and_command_lines(name, monkeypatch):
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail(f"launched {p}"))
    assert not call("open_app", name=name).ok


# ------------------------------------------------------------------ apps: list / switch / close

class FakeProc:
    def __init__(self, pid, name):
        self.info = {"pid": pid, "name": name}
        self.terminate = MagicMock()


def test_list_running_apps_groups_windows_by_process(monkeypatch):
    monkeypatch.setattr(apps, "_top_windows", lambda: [(1, 10, "Doc - Word"), (2, 11, "YouTube - Chrome"),
                                                       (3, 11, "Inbox - Chrome")])
    monkeypatch.setattr(apps, "_proc_name", lambda pid: {10: "WINWORD", 11: "chrome"}[pid])
    r = call("list_running_apps")
    assert r.ok and "2 apps" in r.cloud_view and "chrome" in r.cloud_view and "WINWORD" in r.cloud_view
    assert "YouTube" not in r.cloud_view and "Inbox" not in r.cloud_view          # window titles stay local
    assert "YouTube - Chrome" in r.local_view
    assert tools.get("list_running_apps").data_revealing


def test_list_running_apps_empty(monkeypatch):
    monkeypatch.setattr(apps, "_top_windows", lambda: [])
    assert call("list_running_apps").ok


def test_switch_to_app_focuses_the_right_window(monkeypatch):
    focused = []
    monkeypatch.setattr(apps, "_top_windows", lambda: [(1, 10, "Untitled - Notepad"), (2, 11, "Docs - Google Chrome")])
    monkeypatch.setattr(apps, "_proc_name", lambda pid: {10: "notepad", 11: "chrome"}[pid])
    monkeypatch.setattr(apps, "_focus", lambda h: focused.append(h) or True)
    assert call("switch_to_app", name="Chrome").ok and focused == [2]
    assert call("switch_to_app", name="notepad").ok and focused == [2, 1]
    assert call("switch_to_app", name="docs").ok and focused[-1] == 2                  # by window title
    r = call("switch_to_app", name="photoshop")
    assert not r.ok and "don't see" in r.cloud_view
    monkeypatch.setattr(apps, "_focus", lambda h: False)
    assert not call("switch_to_app", name="chrome").ok


def test_close_app_without_windows_terminates_the_process(monkeypatch):
    procs = [FakeProc(100, "notepad.exe"), FakeProc(101, "chrome.exe")]
    monkeypatch.setattr(apps, "_iter_processes", lambda: procs)
    monkeypatch.setattr(apps, "_top_windows", lambda: [])
    posted = []
    monkeypatch.setattr(apps, "_post_close", posted.append)
    r = call("close_app", name="Notepad")
    assert r.ok and procs[0].terminate.called and not procs[1].terminate.called and posted == []


def test_close_app_with_windows_asks_them_to_close_so_unsaved_work_can_be_saved(monkeypatch):
    procs = [FakeProc(100, "notepad.exe")]
    monkeypatch.setattr(apps, "_iter_processes", lambda: procs)
    monkeypatch.setattr(apps, "_top_windows", lambda: [(7, 100, "Untitled - Notepad"), (8, 999, "other")])
    posted = []
    monkeypatch.setattr(apps, "_post_close", posted.append)
    r = call("close_app", name="notepad")
    assert r.ok and posted == [7] and not procs[0].terminate.called and "save" in r.cloud_view


def test_close_app_uses_aliases_and_exact_names_only(monkeypatch):
    procs = [FakeProc(1, "Code.exe"), FakeProc(2, "codemeter.exe"), FakeProc(3, "chrome.exe")]
    monkeypatch.setattr(apps, "_iter_processes", lambda: procs)
    monkeypatch.setattr(apps, "_top_windows", lambda: [])
    monkeypatch.setattr(apps, "_find_shortcut", lambda n: None)
    assert call("close_app", name="vs code").ok
    assert procs[0].terminate.called and not procs[1].terminate.called          # no substring matching
    assert not call("close_app", name="cod").ok


@pytest.mark.parametrize("name", ["explorer", "svchost", "csrss", "winlogon", "lsass", "dwm", "python", "pythonw", "system"])
def test_close_app_never_touches_system_or_own_processes(name, monkeypatch):
    p = FakeProc(os.getpid() + 1, name + ".exe")
    monkeypatch.setattr(apps, "_iter_processes", lambda: [p])
    monkeypatch.setattr(apps, "_top_windows", lambda: [(1, p.info["pid"], "x")])
    monkeypatch.setattr(apps, "_post_close", lambda h: pytest.fail("closed a protected window"))
    r = call("close_app", name=name)
    assert not r.ok and not p.terminate.called


def test_close_app_never_kills_the_zynx_process_itself(monkeypatch):
    me = FakeProc(os.getpid(), "notepad.exe")                 # even if it were named like the target
    monkeypatch.setattr(apps, "_iter_processes", lambda: [me])
    monkeypatch.setattr(apps, "_top_windows", lambda: [])
    monkeypatch.setattr(apps, "_find_shortcut", lambda n: None)
    r = call("close_app", name="notepad")
    assert not r.ok and not me.terminate.called


def test_close_app_refuses_when_too_many_processes_match(monkeypatch):
    procs = [FakeProc(1000 + i, "worker.exe") for i in range(61)]
    monkeypatch.setattr(apps, "_iter_processes", lambda: procs)
    monkeypatch.setattr(apps, "_top_windows", lambda: [])
    r = call("close_app", name="worker")
    assert not r.ok and not any(p.terminate.called for p in procs)


def test_close_app_is_confirm_tier():
    assert tools.get("close_app").tier == tools.Tier.CONFIRM


# ------------------------------------------------------------------ system: volume / mute / brightness

@pytest.fixture
def fake_volume(monkeypatch):
    vol = MagicMock()
    vol.GetMute.return_value = 0

    @contextlib.contextmanager
    def ep():
        yield vol

    monkeypatch.setattr(system, "_endpoint_volume", ep)
    return vol


def test_set_volume_scales_to_a_scalar(fake_volume):
    r = call("set_volume", level=30)
    assert r.ok and "30" in r.cloud_view
    fake_volume.SetMasterVolumeLevelScalar.assert_called_once_with(0.3, None)
    call("set_volume", level=100)
    fake_volume.SetMasterVolumeLevelScalar.assert_called_with(1.0, None)
    call("set_volume", level=0)
    fake_volume.SetMasterVolumeLevelScalar.assert_called_with(0.0, None)


def test_set_volume_unmutes_when_raising_the_level(fake_volume):
    fake_volume.GetMute.return_value = 1
    call("set_volume", level=40)
    fake_volume.SetMute.assert_called_once_with(0, None)


@pytest.mark.parametrize("bad", [-1, 101, 1000, "50", None, True, float("nan")])
def test_set_volume_rejects_out_of_range(bad, fake_volume):
    r = call("set_volume", level=bad)
    assert not r.ok
    fake_volume.SetMasterVolumeLevelScalar.assert_not_called()


def test_set_volume_fails_gracefully_with_no_audio_device(monkeypatch):
    @contextlib.contextmanager
    def broken():
        raise OSError("no endpoint")
        yield  # pragma: no cover

    monkeypatch.setattr(system, "_endpoint_volume", broken)
    r = call("set_volume", level=20)
    assert not r.ok and "Traceback" not in r.cloud_view and "no endpoint" not in r.cloud_view


def test_set_mute_and_unmute(fake_volume):
    assert call("set_mute").ok
    fake_volume.SetMute.assert_called_with(1, None)
    assert call("set_mute", muted=False).ok
    fake_volume.SetMute.assert_called_with(0, None)


def test_set_brightness_calls_sbc_and_fails_gracefully(monkeypatch):
    fake = types.SimpleNamespace(set_brightness=MagicMock())
    monkeypatch.setitem(sys.modules, "screen_brightness_control", fake)
    r = call("set_brightness", level=60)
    assert r.ok and fake.set_brightness.call_args.args == (60,)
    fake.set_brightness.side_effect = RuntimeError("no DDC")
    r = call("set_brightness", level=60)
    assert not r.ok and "DDC" not in r.cloud_view
    assert not call("set_brightness", level=150).ok


# ------------------------------------------------------------------ system: lock / sleep

def test_lock_pc_uses_user32(monkeypatch):
    lock = MagicMock(return_value=1)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(user32=types.SimpleNamespace(LockWorkStation=lock)))
    r = call("lock_pc")
    assert r.ok and lock.call_count == 1


def test_lock_pc_failure_is_graceful(monkeypatch):
    monkeypatch.setattr(system, "_lock_workstation", lambda: (_ for _ in ()).throw(OSError("denied")))
    assert not call("lock_pc").ok


def test_sleep_pc_suspends_after_a_short_delay_and_returns_first(monkeypatch):
    done = []
    monkeypatch.setattr(system, "_SLEEP_DELAY_S", 0.05)
    monkeypatch.setattr(system, "_suspend_now", lambda: done.append(time.time()))
    t0 = time.time()
    r = call("sleep_pc")
    assert r.ok and done == []                      # the reply goes out BEFORE the suspend
    for _ in range(100):
        if done:
            break
        time.sleep(0.02)
    assert len(done) == 1 and done[0] >= t0 + 0.04


def test_suspend_now_calls_setsuspendstate_with_sleep_not_hibernate(monkeypatch):
    sus = MagicMock()
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(powrprof=types.SimpleNamespace(SetSuspendState=sus)))
    system._suspend_now()
    sus.assert_called_once_with(0, 0, 0)


def test_sleep_pc_is_confirm_and_remote_blocked():
    spec = tools.get("sleep_pc")
    assert spec.tier == tools.Tier.CONFIRM and spec.remote_blocked


# ------------------------------------------------------------------ system: read-only status tools

def test_battery_status_variants(monkeypatch):
    B = types.SimpleNamespace
    monkeypatch.setattr(system.psutil, "sensors_battery", lambda: B(percent=78.0, power_plugged=True, secsleft=-2))
    assert "78%" in call("battery_status").cloud_view and "plugged in" in call("battery_status").cloud_view
    monkeypatch.setattr(system.psutil, "sensors_battery", lambda: B(percent=15.0, power_plugged=False, secsleft=5400))
    r = call("battery_status")
    assert "15%" in r.cloud_view and "on battery" in r.cloud_view and "1h 30m" in r.cloud_view
    monkeypatch.setattr(system.psutil, "sensors_battery", lambda: None)
    assert "no battery" in call("battery_status").cloud_view


def test_system_status_reports_cpu_ram_battery(monkeypatch):
    B = types.SimpleNamespace
    monkeypatch.setattr(system.psutil, "cpu_percent", lambda interval=None: 12.0)
    monkeypatch.setattr(system.psutil, "virtual_memory", lambda: B(used=8 * 1024 ** 3, total=16 * 1024 ** 3, percent=50.0))
    monkeypatch.setattr(system.psutil, "sensors_battery", lambda: None)
    r = call("system_status")
    assert r.ok and "CPU 12%" in r.cloud_view and "8.0 of 16.0 GB" in r.cloud_view and "battery" in r.cloud_view


def test_top_processes_groups_by_name_and_sorts(monkeypatch):
    MI = lambda rss: types.SimpleNamespace(rss=rss)  # noqa: E731

    class P:
        def __init__(self, name, rss):
            self.info = {"name": name, "memory_info": MI(rss)}

    gb = 1024 ** 3
    procs = [P("chrome.exe", gb), P("chrome.exe", gb), P("Code.exe", 500 * 1024 ** 2), P("tiny.exe", 1024 ** 2)]
    monkeypatch.setattr(system.psutil, "process_iter", lambda attrs=None: procs)
    r = call("top_processes", n=2)
    assert r.ok and r.cloud_view.index("chrome") < r.cloud_view.index("Code") and "tiny" not in r.cloud_view
    assert "2.0 GB" in r.cloud_view
    assert call("top_processes", n=0).ok and call("top_processes", n=500).ok          # clamped, not an error


def test_real_read_only_status_tools_work():
    # No mocks: these only read psutil / the clock.
    assert call("system_status").ok
    assert call("top_processes", n=3).ok
    assert call("battery_status").ok
    t = call("get_time")
    assert t.ok and ("AM" in t.cloud_view or "PM" in t.cloud_view)


# ------------------------------------------------------------------ media keys

@pytest.fixture
def no_meters(monkeypatch):
    """The audio session meters cannot be read: play/pause falls back to the plain toggle key."""
    monkeypatch.setattr(media, "_audible_apps", lambda window_s=0: None)


@pytest.mark.parametrize("tool_name,vk", [("media_play_pause", 0xB3), ("media_next", 0xB0), ("media_prev", 0xB1)])
def test_media_keys_send_press_then_release(tool_name, vk, monkeypatch, no_meters):
    k = MagicMock()
    monkeypatch.setattr(media, "_user32", lambda: types.SimpleNamespace(keybd_event=k))
    r = call(tool_name)
    assert r.ok
    assert [c.args for c in k.call_args_list] == [(vk, 0, 0, 0), (vk, 0, 2, 0)]


def test_media_key_failure_is_graceful(monkeypatch, no_meters):
    monkeypatch.setattr(media, "_user32", lambda: (_ for _ in ()).throw(OSError("no input desktop")))
    assert not call("media_play_pause").ok


def test_media_keys_through_the_real_ctypes_path(monkeypatch, no_meters):
    k = MagicMock()
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(user32=types.SimpleNamespace(keybd_event=k)))
    assert call("media_play_pause").ok
    assert [c.args for c in k.call_args_list] == [(0xB3, 0, 0, 0), (0xB3, 0, 2, 0)]


@pytest.fixture
def player(monkeypatch):
    """Scripted audio meters: `heard` is what each successive listen hears; the last one repeats."""
    st = types.SimpleNamespace(heard=[], presses=0)

    def audible(window_s=0):
        return set(st.heard.pop(0) if len(st.heard) > 1 else st.heard[0])

    def press(vk):
        assert vk == media.VK_MEDIA_PLAY_PAUSE
        st.presses += 1

    monkeypatch.setattr(media, "_audible_apps", audible)
    monkeypatch.setattr(media, "_press", press)
    monkeypatch.setattr(media, "SETTLE_S", 0.0)
    return st


def test_pause_with_nothing_playing_never_presses_the_toggle(player):
    player.heard = [set()]
    r = call("media_play_pause", action="pause")
    assert r.ok and r.cloud_view == "Nothing is playing." and player.presses == 0     # the key would START playback


def test_pause_that_works_names_the_app(player):
    player.heard = [{"brave.exe"}, set()]
    r = call("media_play_pause", action="pause")
    assert r.ok and r.cloud_view == "Paused Brave." and player.presses == 1


def test_a_browser_that_ignores_media_keys_is_reported_honestly_with_the_fix(player):
    player.heard = [{"brave.exe"}, {"brave.exe"}]
    r = call("media_play_pause", action="pause")
    assert not r.ok and player.presses == 1                                          # never pressed twice
    assert "Brave is still playing" in r.cloud_view and "brave://flags/#hardware-media-key-handling" in r.cloud_view


def test_another_app_that_ignores_the_key_is_named(player):
    player.heard = [{"discord.exe"}, {"discord.exe"}]
    assert "Discord is still playing: it doesn't accept media keys" in call("media_play_pause", action="pause").cloud_view


def test_play_and_toggle_follow_what_is_actually_playing(player):
    player.heard = [{"spotify.exe"}]
    r = call("media_play_pause", action="play")
    assert r.ok and r.cloud_view == "Spotify is already playing." and player.presses == 0
    player.heard = [set(), {"spotify.exe"}]
    r = call("media_play_pause", action="play")
    assert r.cloud_view == "Playing (Spotify)." and player.presses == 1
    player.heard = [{"vlc.exe"}, set()]
    assert call("media_play_pause").cloud_view == "Paused VLC."                        # toggle with sound = pause
    player.heard = [set(), set()]
    assert "nothing has started" in call("media_play_pause", action="toggle").cloud_view


def test_an_unknown_action_is_refused(player):
    assert not call("media_play_pause", action="rewind").ok and player.presses == 0
