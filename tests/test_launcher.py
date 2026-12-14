"""Zynx.exe, the double-click launcher (launcher/Zynx.cs, built by scripts/build_launcher.ps1).

It is compiled here with the C# compiler that ships with Windows, into a temp folder, and pointed at stand-in "pythonw.exe"
files. It is never started against the real app: that would open the microphone. ZYNX_LAUNCHER_QUIET=1 turns its message
boxes off and leaves only exit codes. Windows only."""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CSC = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"

pytestmark = pytest.mark.skipif(sys.platform != "win32" or not CSC.exists(), reason="needs Windows and its C# compiler")

MUTEX = r"Local\ZynxSingleInstance"
STUB = """using System; using System.IO;
class Stub { static int Main(string[] a) {
    File.WriteAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "seen.txt"),
                      Directory.GetCurrentDirectory() + "\\n" + string.Join("|", a));
    return 0; } }
"""


def compile_exe(out: Path, *sources: Path, target: str = "winexe", icon: bool = False) -> None:
    cmd = [str(CSC), "/nologo", f"/target:{target}", f"/out:{out}", "/reference:System.Windows.Forms.dll"]
    if icon:
        cmd.append(f"/win32icon:{ROOT / 'assets' / 'zynx.ico'}")
    cmd += [str(s) for s in sources]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and out.exists(), done.stdout + done.stderr


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("launcher_build")
    exe, stub_src, stub = d / "Zynx.exe", d / "stub.cs", d / "stub.exe"
    compile_exe(exe, ROOT / "launcher" / "Zynx.cs", icon=True)               # also proves the icon file is a valid .ico
    stub_src.write_text(STUB, encoding="utf-8")
    compile_exe(stub, stub_src, target="exe")
    return exe, stub


def folder(tmp_path: Path, built, python: str = "stub", name: str = "a zynx folder") -> Path:
    """A fake Zynx folder (with a space in its name): Zynx.exe, main.py and .venv\\Scripts\\pythonw.exe."""
    exe, stub = built
    d = tmp_path / name
    (d / ".venv" / "Scripts").mkdir(parents=True)
    shutil.copy(exe, d / "Zynx.exe")
    (d / "main.py").write_text("# stand-in\n", encoding="utf-8")
    shutil.copy(stub if python == "stub" else python, d / ".venv" / "Scripts" / "pythonw.exe")
    return d


def click(d: Path, *args: str) -> int:
    env = dict(os.environ, ZYNX_LAUNCHER_QUIET="1")
    return subprocess.run([str(d / "Zynx.exe"), *args], env=env, timeout=60).returncode


def test_next_to_main_py_and_the_venv_it_starts_python_there_with_the_arguments_it_was_given(tmp_path, built):
    d = folder(tmp_path, built)
    assert click(d, "--check", "two words") == 0
    cwd, args = (d / ".venv" / "Scripts" / "seen.txt").read_text(encoding="utf-8").split("\n")
    assert cwd == str(d)                                                     # started in the Zynx folder
    assert args == f"{d / 'main.py'}|--check|two words"                      # main.py first, then the arguments, quoting intact


def test_a_plain_click_starts_python_with_only_main_py(tmp_path, built):
    d = folder(tmp_path, built)
    if _running():
        pytest.skip("a real Zynx is running on this PC, so a plain click would be refused (exit 10)")
    assert click(d) == 0
    assert (d / ".venv" / "Scripts" / "seen.txt").read_text(encoding="utf-8").split("\n")[1] == str(d / "main.py")


def test_without_main_py_and_the_venv_next_to_it_it_exits_11_and_starts_nothing(tmp_path, built):
    exe, _stub = built
    d = tmp_path / "alone"
    d.mkdir()
    shutil.copy(exe, d / "Zynx.exe")
    assert click(d) == 11
    assert click(d, "--check") == 11
    d2 = folder(tmp_path, built, name="no main")
    (d2 / "main.py").unlink()
    assert click(d2) == 11
    assert not (d2 / ".venv" / "Scripts" / "seen.txt").exists()


def _running() -> bool:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenMutexW.restype = ctypes.c_void_p
    k32.OpenMutexW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    h = k32.OpenMutexW(0x00100000, False, MUTEX)                             # SYNCHRONIZE
    if h:
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle(h)
    return bool(h)


def test_while_zynx_runs_a_plain_click_exits_10_but_a_check_does_not(tmp_path, built):
    d = folder(tmp_path, built)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.restype = ctypes.c_void_p
    k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = k32.CreateMutexW(None, False, MUTEX)                            # the guard main.py takes while it runs
    assert handle
    try:
        assert click(d) == 10
        assert not (d / ".venv" / "Scripts" / "seen.txt").exists()          # nothing was started
        assert click(d, "--check") == 0                                      # only a plain start is refused
    finally:
        k32.CloseHandle(handle)


def test_when_python_stops_right_away_the_launcher_returns_its_exit_code(tmp_path, built):
    whoami = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "whoami.exe"    # rejects "main.py" and exits 1 at once
    d = folder(tmp_path, built, python=str(whoami))
    assert click(d, "--check") == 1


def test_the_launcher_uses_the_same_single_instance_name_as_main_py():
    cs = (ROOT / "launcher" / "Zynx.cs").read_text(encoding="utf-8")
    py = (ROOT / "main.py").read_text(encoding="utf-8")
    cs_name = re.search(r'MutexName = @"([^"]+)"', cs).group(1)
    py_name = re.search(r'def acquire_single_instance\(name: str = "([^"]+)"', py).group(1).replace("\\\\", "\\")
    assert cs_name == py_name == MUTEX


def test_the_launcher_never_touches_autostart_or_anything_outside_its_folder():
    code = re.sub(r"//[^\n]*", "", (ROOT / "launcher" / "Zynx.cs").read_text(encoding="utf-8")).lower()    # comments may say it
    for word in ("schtasks", "registry", "startup", "autostart", "http", "webclient", "socket"):
        assert word not in code
