"""Start Zynx at login, and start it again if it crashes.

    python autostart.py --install | --uninstall | --status

--install creates a Task Scheduler task "Zynx" that runs  <project>\\.venv\\Scripts\\pythonw.exe <project>\\main.py
(pythonw: no console window) at your logon, and restarts it when it fails: every 1 minute, up to 3 times (review M5).
Task Scheduler restarts a run that ends with a non-zero exit code or a native crash, not one that ended with exit
code 0 (Quit from the tray). When the task cannot be created, --install falls back to a shortcut in the Startup
folder (starts at login, no restart). With the task in place the Startup shortcut is removed, so Zynx starts once.
Nothing here installs itself: only the explicit --install / install_startup() / install_task() / install() calls do.
"""
from __future__ import annotations

import contextlib
import getpass
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional
from xml.sax.saxutils import escape

log = logging.getLogger("zynx.autostart")

ROOT = Path(__file__).resolve().parent
SHORTCUT_NAME = "Zynx.lnk"
LEGACY_SHORTCUT_NAME = "Jarvis.lnk"   # pre-rename shortcut: install() replaces it, uninstall() removes it

TASK_NAME = "Zynx"
TASK_RESTART_INTERVAL = "PT1M"        # ISO 8601 duration: wait 1 minute between restarts ...
TASK_RESTART_COUNT = 3                # ... and give up after 3 tries
TASK_LOGON_DELAY = "PT15S"            # let the desktop settle before the app starts (the Startup folder waits too)


def startup_dir() -> Path:
    """shell:startup for the current user."""
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def shortcut_path(directory: Optional[Path] = None) -> Path:
    return Path(directory) / SHORTCUT_NAME if directory is not None else startup_dir() / SHORTCUT_NAME


def legacy_shortcut_path(directory: Optional[Path] = None) -> Path:
    return Path(directory) / LEGACY_SHORTCUT_NAME if directory is not None else startup_dir() / LEGACY_SHORTCUT_NAME


def _remove_legacy(directory: Optional[Path] = None) -> bool:
    """Delete a leftover pre-rename shortcut (it would start the app a second time, from a stale path)."""
    old = legacy_shortcut_path(directory)
    if not old.exists():
        return False
    try:
        old.unlink()
    except OSError as e:
        log.warning("could not remove the legacy autostart shortcut %s (%s)", old, type(e).__name__)
        return False
    log.info("legacy autostart shortcut removed: %s", old)
    return True


def target() -> tuple[str, str, str]:
    """(pythonw.exe, "main.py" argument, working dir)."""
    pyw = ROOT / ".venv" / "Scripts" / "pythonw.exe"
    if not pyw.exists():                                   # e.g. venv elsewhere: derive from the running python
        alt = Path(sys.executable).with_name("pythonw.exe")
        pyw = alt if alt.exists() else Path(sys.executable)
    return str(pyw), f'"{ROOT / "main.py"}"', str(ROOT)


@contextlib.contextmanager
def _com():
    """COM must be initialised on the calling thread (pythoncom only does it for the importing thread)."""
    import pythoncom                                       # pywin32

    pythoncom.CoInitialize()
    try:
        yield
    finally:
        pythoncom.CoUninitialize()


def _create_with_pywin32(lnk: Path, exe: str, args: str, cwd: str) -> None:
    import win32com.client                                 # pywin32

    with _com():
        sh = win32com.client.Dispatch("WScript.Shell")
        s = sh.CreateShortCut(str(lnk))
        s.TargetPath = exe
        s.Arguments = args
        s.WorkingDirectory = cwd
        s.Description = "Zynx voice and phone sidekick"
        s.WindowStyle = 7                                  # minimised
        s.IconLocation = exe
        s.Save()
        del s, sh                                          # release COM objects before CoUninitialize


def vbs_script(lnk: Path, exe: str, args: str, cwd: str) -> str:
    q = lambda v: v.replace('"', '""')                     # noqa: E731  (VBScript string escaping)
    return "\r\n".join([
        'Set sh = CreateObject("WScript.Shell")',
        f'Set s = sh.CreateShortcut("{q(str(lnk))}")',
        f's.TargetPath = "{q(exe)}"',
        f's.Arguments = "{q(args)}"',
        f's.WorkingDirectory = "{q(cwd)}"',
        's.Description = "Zynx voice and phone sidekick"',
        "s.WindowStyle = 7",
        "s.Save",
        "",
    ])


def _create_with_vbscript(lnk: Path, exe: str, args: str, cwd: str) -> None:
    """Fallback when pywin32 is missing: a tiny WScript.Shell script, run once and deleted."""
    with tempfile.TemporaryDirectory() as td:
        vbs = Path(td) / "mk.vbs"
        vbs.write_text(vbs_script(lnk, exe, args, cwd), encoding="utf-16")
        subprocess.run(["cscript.exe", "//nologo", str(vbs)], check=True, capture_output=True, timeout=30)


def install(directory: Optional[Path] = None, force_vbs: bool = False) -> Path:
    """Create the shortcut (default: the real Startup folder), and drop a legacy Jarvis.lnk. Returns its path."""
    lnk = shortcut_path(directory)
    lnk.parent.mkdir(parents=True, exist_ok=True)
    exe, args, cwd = target()
    if not force_vbs:
        try:
            _create_with_pywin32(lnk, exe, args, cwd)
            log.info("autostart shortcut created: %s", lnk)
            _remove_legacy(directory)
            return lnk
        except ImportError:
            log.info("pywin32 not available; using the VBScript fallback")
    _create_with_vbscript(lnk, exe, args, cwd)
    log.info("autostart shortcut created (vbs): %s", lnk)
    _remove_legacy(directory)
    return lnk


def uninstall(directory: Optional[Path] = None) -> bool:
    """Remove the shortcut and any legacy Jarvis.lnk. Returns True if there was at least one."""
    lnk = shortcut_path(directory)
    found = False
    if lnk.exists():
        lnk.unlink()
        log.info("autostart shortcut removed: %s", lnk)
        found = True
    return _remove_legacy(directory) or found


def is_installed(directory: Optional[Path] = None) -> bool:
    return shortcut_path(directory).exists()


def read_target(directory: Optional[Path] = None) -> Optional[tuple[str, str]]:
    """(TargetPath, Arguments) of an existing shortcut, for --status and tests."""
    lnk = shortcut_path(directory)
    if not lnk.exists():
        return None
    try:
        import win32com.client

        with _com():
            sh = win32com.client.Dispatch("WScript.Shell")
            s = sh.CreateShortCut(str(lnk))
            result = (str(s.TargetPath), str(s.Arguments))
            del s, sh                                      # release COM objects before CoUninitialize
            return result
    except Exception:
        return None


# ---------------------------------------------------------------- Task Scheduler task with restart on failure

class TaskError(RuntimeError):
    """schtasks could not create or delete the task."""


def task_user() -> str:
    """DOMAIN\\user of the person logged in (the task runs as them, only while they are logged on)."""
    name = os.environ.get("USERNAME") or getpass.getuser()
    domain = os.environ.get("USERDOMAIN") or os.environ.get("COMPUTERNAME") or ""
    return f"{domain}\\{name}" if domain else name


def task_xml(user: Optional[str] = None) -> str:
    """The task definition (Task Scheduler 1.2 schema): at logon of `user`, run pythonw main.py with no time limit,
    never start a second copy, and on failure restart every TASK_RESTART_INTERVAL up to TASK_RESTART_COUNT times."""
    exe, args, cwd = target()
    who = escape(user or task_user())
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Zynx voice and phone sidekick. Starts at login and restarts after a crash.</Description>
    <URI>\\{TASK_NAME}</URI>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>{who}</UserId>
      <Delay>{TASK_LOGON_DELAY}</Delay>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{who}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>5</Priority>
    <RestartOnFailure>
      <Interval>{TASK_RESTART_INTERVAL}</Interval>
      <Count>{TASK_RESTART_COUNT}</Count>
    </RestartOnFailure>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{escape(exe)}</Command>
      <Arguments>{escape(args)}</Arguments>
      <WorkingDirectory>{escape(cwd)}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def _run_schtasks(args: list[str]) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(["schtasks.exe", *args], capture_output=True, text=True, timeout=30,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


Runner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


def install_task(runner: Optional[Runner] = None) -> None:
    """Create (or replace) the "Zynx" task from task_xml(). Raises TaskError with schtasks' own message on failure.
    `runner` replaces the schtasks call (tests)."""
    run = runner or _run_schtasks
    with tempfile.TemporaryDirectory() as td:
        xml = Path(td) / "zynx_task.xml"
        xml.write_text(task_xml(), encoding="utf-16")     # schtasks /XML wants UTF-16 with a byte order mark
        try:
            r = run(["/Create", "/TN", TASK_NAME, "/XML", str(xml), "/F"])
        except (OSError, subprocess.SubprocessError) as e:
            raise TaskError(f"could not run schtasks ({type(e).__name__})") from e
    if r.returncode != 0:
        raise TaskError((r.stderr or r.stdout or f"schtasks exit code {r.returncode}").strip().splitlines()[0])
    log.info("scheduled task %s created (restart on failure: every %s, %d times)", TASK_NAME, TASK_RESTART_INTERVAL,
             TASK_RESTART_COUNT)


def uninstall_task(runner: Optional[Runner] = None) -> bool:
    """Delete the task. True if there was one."""
    try:
        r = (runner or _run_schtasks)(["/Delete", "/TN", TASK_NAME, "/F"])
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def task_installed(runner: Optional[Runner] = None) -> bool:
    try:
        return (runner or _run_schtasks)(["/Query", "/TN", TASK_NAME]).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def install_startup(runner: Optional[Runner] = None) -> str:
    """What `--install` does: the restart-on-failure task, and with it no Startup shortcut (Zynx must start once).
    If the task cannot be created, the Startup shortcut is created instead. Returns a one-line description."""
    try:
        install_task(runner)
    except TaskError as e:
        lnk = install()
        return (f"installed: {lnk} (Startup shortcut: starts at login but is NOT restarted after a crash; "
                f"the scheduled task failed: {e})")
    uninstall()                                            # the Startup shortcut(s): the task replaces them
    return (f"installed: scheduled task {TASK_NAME} (starts at login; after a crash it restarts every minute, "
            f"up to {TASK_RESTART_COUNT} times)")


def main(argv: list[str]) -> int:
    if "--install" in argv:
        print(install_startup())
    elif "--uninstall" in argv:
        gone = uninstall_task()
        gone = uninstall() or gone
        print("removed" if gone else "was not installed")
    elif "--status" in argv:
        has_task = task_installed()
        if has_task:
            print(f"installed: scheduled task {TASK_NAME} (restarts after a crash: {TASK_RESTART_COUNT} tries, "
                  "1 minute apart)")
        if is_installed():
            t = read_target()
            print(f"installed: {shortcut_path()}" + (f" -> {t[0]} {t[1]}" if t else ""))
        elif not has_task:
            print(f"not installed (--install would create the scheduled task {TASK_NAME}, or {shortcut_path()})")
        if legacy_shortcut_path().exists():
            print(f"old shortcut {legacy_shortcut_path()} is still there; run --install to replace it")
    else:
        print("usage: python autostart.py --install | --uninstall | --status")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
