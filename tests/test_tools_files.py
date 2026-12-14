"""Files and phone tools, alone and through the safety gate.

Everything runs in a throw-away tree under tmp_path. send2trash, the launcher and the Telegram
hook are mocked: no real Recycle Bin, app or phone is touched.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_tools_common import make_junction, no_real_os, tree  # noqa: E402,F401  (fixtures)

import audit  # noqa: E402
import bus  # noqa: E402
import safety  # noqa: E402
import tools  # noqa: E402
import tools.files as files  # noqa: E402
import tools.phone as phone  # noqa: E402


def call(_tool: str, **kw):
    return tools.get(_tool).fn(**kw)


def touch(p: Path, text: str = "x", age_s: float = 0) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    if age_s:
        t = time.time() - age_s
        os.utime(p, (t, t))
    return p


# ------------------------------------------------------------------ find_files

def test_find_files_returns_names_sizes_and_folders_in_cloud_view_never_content(tree):
    touch(tree.docs / "Jobs" / "resume_final.pdf", "SECRET-RESUME-CONTENT " * 100)
    touch(tree.docs / "Jobs" / "cover.txt", "dear sir")
    touch(tree.dl / "resume_old.docx", "old")
    r = call("find_files", query="resume")
    assert r.ok
    assert "resume_final.pdf" in r.cloud_view and "resume_old.docx" in r.cloud_view
    assert "Documents\\Jobs" in r.cloud_view and "Downloads" in r.cloud_view          # folders, relative form
    assert " KB" in r.cloud_view or " B" in r.cloud_view
    assert "SECRET-RESUME-CONTENT" not in r.cloud_view and "SECRET-RESUME-CONTENT" not in str(r.local_view)
    assert str(tree.docs / "Jobs" / "resume_final.pdf") in r.local_view                # full paths are local-only
    assert str(tree.home) not in r.cloud_view                                          # no user-profile path to the cloud


def test_find_files_by_ext_and_multiple_words_and_case(tree):
    touch(tree.docs / "Tax Return 2025.PDF")
    touch(tree.docs / "tax notes.txt")
    assert "Tax Return 2025.PDF" in call("find_files", query="tax return").cloud_view
    r = call("find_files", query="tax", ext="pdf")
    assert "Tax Return" in r.cloud_view and "tax notes" not in r.cloud_view
    r = call("find_files", query="", ext=".txt")
    assert "tax notes.txt" in r.cloud_view
    assert not call("find_files", query="").ok


def test_find_files_folder_argument(tree):
    touch(tree.docs / "a_report.txt")
    touch(tree.dl / "b_report.txt")
    r = call("find_files", query="report", folder="Downloads")
    assert "b_report" in r.cloud_view and "a_report" not in r.cloud_view
    r = call("find_files", query="report", folder=str(tree.docs))
    assert "a_report" in r.cloud_view and "b_report" not in r.cloud_view
    assert not call("find_files", query="report", folder=str(tree.outside)).ok
    assert not call("find_files", query="report", folder=str(tree.zynx)).ok


def test_find_files_never_lists_the_zynx_folder_even_inside_documents(tree):
    touch(tree.zynx / "data" / "audit.jsonl", "{}")
    touch(tree.zynx / "safety_notes.txt")
    touch(tree.docs / "safety_plan.txt")
    r = call("find_files", query="safety")
    assert "safety_plan.txt" in r.cloud_view and "safety_notes" not in r.cloud_view
    assert "audit" not in call("find_files", query="audit").cloud_view.replace("No files found.", "")
    assert "config.yaml" not in call("find_files", query="config").cloud_view


def test_find_files_does_not_follow_junctions_out_of_the_allowed_folders(tree):
    touch(tree.outside / "escaped_secret.txt")
    link = tree.docs / "link_out"
    if not make_junction(link, tree.outside):
        pytest.skip("cannot create a directory junction here (mklink /J failed)")
    try:
        assert "escaped_secret" not in call("find_files", query="escaped").cloud_view
        assert not call("find_files", query="escaped", folder=str(link)).ok
    finally:
        os.rmdir(link)


def test_find_files_skips_hidden_and_vendor_dirs_and_limits_results(tree):
    touch(tree.docs / ".git" / "match_hidden.txt")
    touch(tree.docs / "node_modules" / "match_node.txt")
    for i in range(40):
        touch(tree.docs / f"many_{i:02d}.txt")
    r = call("find_files", query="match_")
    assert "No files found" in r.cloud_view
    r = call("find_files", query="many_")
    assert "Found 40 files" in r.cloud_view and "and 30 more" in r.cloud_view
    assert len(str(r.local_view).splitlines()) == files.MAX_RESULTS


def test_find_files_no_match(tree):
    assert "No files found" in call("find_files", query="zzzznotthere").cloud_view


@pytest.fixture
def memory_on(tree):
    """The file memory switched on for this tree (the other tests here run with no filememory block, so by name)."""
    import filememory

    tree.cfg["filememory"] = {"enabled": True, "roots": [str(tree.docs), str(tree.dl)], "exclude": [],
                              "ac_only": True, "scan_minutes": 15}
    filememory.reset_for_tests()
    yield filememory.get()
    filememory.reset_for_tests()


def test_find_files_with_the_file_memory_on_matches_contents_and_shows_only_names_sizes_folders(tree, memory_on):
    touch(tree.docs / "Jobs" / "CV.pdf.txt", "SOC analyst. Cybersecurity. ZEBRA-CANARY-9931 " * 20)
    touch(tree.dl / "holiday.txt", "beach")
    memory_on.index_now(30)
    r = call("find_files", query="cybersecurity resume")
    assert r.ok and r.cloud_view.startswith("Best match: CV.pdf.txt, ") and "(matched by content)" in r.cloud_view
    assert "Documents\\Jobs" in r.cloud_view and str(tree.home) not in r.cloud_view
    for view in (r.cloud_view, str(r.local_view)):
        assert "ZEBRA-CANARY-9931" not in view and "SOC analyst" not in view
    assert str(tree.docs / "Jobs" / "CV.pdf.txt") in r.local_view


def test_find_files_with_the_file_memory_on_still_finds_by_name_where_the_memory_has_nothing(tree, memory_on):
    touch(tree.desk / "scratch_budget.txt")                                  # Desktop is not one of the memory's folders
    touch(tree.docs / "a.txt")
    memory_on.index_now(30)
    r = call("find_files", query="scratch budget")
    assert r.cloud_view.startswith("Found 1 file: scratch_budget.txt")
    r = call("find_files", query="scratch", folder="Desktop")
    assert r.cloud_view.startswith("Found 1 file: scratch_budget.txt")


def code_project(tree, name: str = "chatbot"):
    proj = tree.docs / "Code" / name
    touch(proj / "pyproject.toml", "[project]")
    touch(proj / "README.md", "A telegram assistant for windows, ZEBRA-README-CANARY-4417")
    touch(proj / "main.py", "print(1)")
    return proj


def test_find_files_finds_a_code_project_and_shows_it_as_a_project_folder(tree, memory_on):
    proj = code_project(tree)
    touch(tree.docs / "Notes" / "todo.txt", "buy milk")
    memory_on.index_now(30)
    r = call("find_files", query="my chatbot project")
    assert r.ok and r.cloud_view.startswith("Best match: chatbot, project folder, Documents\\Code (matched by ")
    assert "0 B" not in r.cloud_view and " KB" not in r.cloud_view                      # a folder has no size to show
    for view in (r.cloud_view, str(r.local_view)):
        assert "ZEBRA-README-CANARY" not in view and "telegram" not in view            # names and folders only, as for a file
    assert r.local_view.splitlines()[0].startswith(str(proj)) and "project folder" in r.local_view.splitlines()[0]
    assert str(tree.home) not in r.cloud_view
    plain = call("find_files", query="chatbot")                                          # the bare name finds it too
    assert plain.cloud_view.startswith("Best match: chatbot, project folder, ")
    assert call("find_files", query="chatbot", ext="py").cloud_view == "No files found."   # an explicit type never means a folder


def test_a_project_folder_found_by_find_files_opens_like_any_folder_and_is_never_sent_as_a_file(tree, memory_on, monkeypatch, sent):
    proj = code_project(tree)
    memory_on.index_now(30)
    path = call("find_files", query="chatbot project").local_view.splitlines()[0].split("  (")[0]
    assert path == str(proj)
    started = []
    monkeypatch.setattr(os, "startfile", lambda p, *a: started.append(p))
    assert call("open_file", path=path).ok and started == [str(proj)]                    # Explorer shows the folder
    r = call("send_file_to_phone", path=path)
    assert not r.ok and "isn't a file" in r.cloud_view and sent == []                    # a folder is not a file to send
    assert call("zip_folder", path=path).ok                                              # the way to send one: zip it first


def test_find_files_with_a_project_among_two_choices_names_it_a_project_folder_on_the_card(tree, memory_on, monkeypatch):
    code_project(tree, "resume-builder")
    touch(tree.docs / "Jobs" / "Resume_final.txt", "resume")
    memory_on.index_now(30)
    seen = []
    monkeypatch.setattr(bus, "ask_choice", lambda summary, options, **kw: seen.append(list(options)) or None, raising=False)
    r = call("find_files", query="resume")
    assert r.ok and seen and any(o.startswith("resume-builder, project folder, Documents\\Code") for o in seen[0]), seen
    assert seen[0][0].startswith("Resume_final.txt, ")                                   # the file leads, the folder is the other choice
    assert "I got no answer" in r.cloud_view and "project folder" in r.cloud_view


def test_the_name_search_fallback_understands_in_downloads(tree):
    touch(tree.docs / "plan.txt")
    touch(tree.dl / "plan.txt")
    touch(tree.dl / "plan_b.txt")
    r = call("find_files", query="plan in downloads")                                    # file memory off: the plain name search
    assert r.cloud_view.startswith("Found 2 files") and "Documents" not in r.cloud_view and r.cloud_view.count("Downloads") == 2
    assert call("find_files", query="plan from my documents").cloud_view.startswith("Found 1 file: plan.txt, ")
    assert call("find_files", query="my documents list").cloud_view == "No files found."  # no preposition: "documents" is a word
    listing = call("find_files", query="from my downloads")
    assert listing.cloud_view.startswith("Found 2 files") and str(tree.docs) not in str(listing.local_view)


def test_find_files_with_the_file_memory_on_honours_in_downloads(tree, memory_on):
    touch(tree.docs / "Finance" / "Invoice_Laptop.txt", "laptop")
    touch(tree.dl / "Invoice_Electricity.txt", "electricity")
    memory_on.index_now(30)
    r = call("find_files", query="invoice in downloads")
    assert r.cloud_view.startswith("Best match: Invoice_Electricity.txt, ") and "Invoice_Laptop" not in r.cloud_view
    r = call("find_files", query="invoice in my documents")
    assert r.cloud_view.startswith("Best match: Invoice_Laptop.txt, ") and "Invoice_Electricity" not in r.cloud_view


def test_find_files_with_the_file_memory_off_never_creates_the_index(tree):
    import filememory

    tree.cfg["filememory"] = {"enabled": False}
    filememory.reset_for_tests()
    touch(tree.docs / "plan.txt", "cybersecurity")
    assert call("find_files", query="cybersecurity").cloud_view == "No files found."
    assert call("find_files", query="plan").cloud_view.startswith("Found 1 file: plan.txt")
    assert not (tree.data / "index.db").exists()
    filememory.reset_for_tests()


# ------------------------------------------------------------------ open_file

def test_open_file_launches_a_document(tree, monkeypatch):
    started = []
    monkeypatch.setattr(os, "startfile", lambda p, *a: started.append(p))
    f = touch(tree.docs / "notes.pdf")
    r = call("open_file", path=str(f))
    assert r.ok and started == [str(f)]
    r = call("open_file", path=str(tree.docs))                          # a folder opens in Explorer
    assert r.ok and started[-1] == str(tree.docs)


@pytest.mark.parametrize("name", ["setup.exe", "x.bat", "x.cmd", "x.ps1", "x.vbs", "x.js", "x.msi", "x.lnk", "x.py",
                                  "x.hta", "x.reg", "x.scr", "x.jar", "x.url", "X.EXE", "x.iso", "x.dll", "x.com"])
def test_open_file_never_runs_programs_or_scripts(tree, monkeypatch, name):
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail(f"launched {p}"))
    f = touch(tree.dl / name)
    r = call("open_file", path=str(f))
    assert not r.ok and "run" in r.cloud_view


@pytest.mark.parametrize("name", ["x.pyc", "y.xlam", "z.msu", "x.pyo", "x.pyzw", "y.ppam", "y.docm", "y.xlsm", "y.pptm",
                                  "y.dotm", "page.html", "image.svg", "noext", "x.PYC", "x.pyc.", "x.pyc "])
def test_open_file_only_opens_allow_listed_types(tree, monkeypatch, name):
    """REVIEW H2: the old deny-list missed Python bytecode, Office add-ins and macro files and update packages."""
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail(f"launched {p}"))
    f = tree.dl / name
    try:
        touch(f)                                                         # Windows drops a trailing dot or space: x.pyc. is x.pyc
    except OSError:
        pytest.skip("this file system will not create that name")
    r = call("open_file", path=str(f))
    assert not r.ok and "open" in r.cloud_view and "Open it yourself" in r.cloud_view


@pytest.mark.parametrize("name", ["report.docx", "scan.pdf", "notes.txt", "sheet.xlsx", "deck.pptx", "pic.png",
                                  "song.mp3", "clip.mp4", "bundle.zip", "readme.md", "data.csv", "REPORT.PDF"])
def test_open_file_opens_documents_images_media_and_archives(tree, monkeypatch, name):
    started = []
    monkeypatch.setattr(os, "startfile", lambda p, *a: started.append(p))
    f = touch(tree.dl / name)
    r = call("open_file", path=str(f))
    assert r.ok and started == [str(f)] and name in r.cloud_view


def test_open_file_still_opens_a_folder_whatever_its_name(tree, monkeypatch):
    started = []
    monkeypatch.setattr(os, "startfile", lambda p, *a: started.append(p))
    d = tree.docs / "backup.exe"
    d.mkdir()
    assert call("open_file", path=str(d)).ok and started == [str(d)]


def test_open_file_keeps_the_old_deny_list_as_a_second_check(tree, monkeypatch):
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail(f"launched {p}"))
    monkeypatch.setattr(files.openable, "can_open", lambda p: (True, ""))                  # an allow-list that wrongly says yes
    r = call("open_file", path=str(touch(tree.dl / "tool.exe")))
    assert not r.ok and "run" in r.cloud_view                                              # _RUNNABLE_EXT still refuses


def test_open_file_outside_missing_and_zynx_refused(tree, monkeypatch):
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail(f"launched {p}"))
    assert not call("open_file", path=str(touch(tree.outside / "s.txt"))).ok
    assert not call("open_file", path=str(tree.docs / "missing.txt")).ok
    assert not call("open_file", path=str(tree.zynx / "config.yaml")).ok
    assert not call("open_file", path=r"C:\Windows\System32\notepad.exe").ok


# ------------------------------------------------------------------ latest_file

def test_latest_file_defaults_to_downloads_and_skips_partial_downloads(tree):
    touch(tree.dl / "old.pdf", "o", age_s=3600)
    touch(tree.dl / "new_invoice.pdf", "n" * 2048, age_s=60)
    touch(tree.dl / "in_progress.crdownload", "p", age_s=1)
    touch(tree.dl / ".hidden", "h", age_s=0)
    touch(tree.docs / "docs_newest.txt", "d")
    r = call("latest_file")
    assert r.ok and "Downloads\\new_invoice.pdf" in r.cloud_view and "2 KB" in r.cloud_view
    assert "crdownload" not in r.cloud_view and "docs_newest" not in r.cloud_view
    assert r.local_view == str(tree.dl / "new_invoice.pdf")
    assert "docs_newest" in call("latest_file", folder="Documents").cloud_view
    assert "docs_newest" in call("latest_file", folder=str(tree.docs)).cloud_view


def test_latest_file_empty_and_outside(tree):
    assert "no files" in call("latest_file", folder="Desktop").cloud_view.lower()
    assert not call("latest_file", folder=str(tree.outside)).ok
    assert not call("latest_file", folder=str(tree.zynx)).ok
    assert not call("latest_file", folder="C:\\Windows").ok


# ------------------------------------------------------------------ move_file / trash_file

def test_move_file_into_a_folder_and_rename(tree):
    src = touch(tree.dl / "invoice.pdf", "inv")
    (tree.docs / "Bills").mkdir()
    r = call("move_file", src=str(src), dst=str(tree.docs / "Bills"))
    assert r.ok and not src.exists() and (tree.docs / "Bills" / "invoice.pdf").read_text() == "inv"
    assert "Documents\\Bills" in r.cloud_view
    r = call("move_file", src=str(tree.docs / "Bills" / "invoice.pdf"), dst=str(tree.docs / "Bills" / "inv_2025.pdf"))
    assert r.ok and (tree.docs / "Bills" / "inv_2025.pdf").exists()


def test_move_file_never_overwrites_and_checks_both_ends(tree):
    a, b = touch(tree.dl / "a.txt", "A"), touch(tree.docs / "b.txt", "B")
    assert not call("move_file", src=str(a), dst=str(b)).ok and b.read_text() == "B" and a.exists()
    (tree.docs / "dir").mkdir()
    touch(tree.docs / "dir" / "a.txt", "other")
    assert not call("move_file", src=str(a), dst=str(tree.docs / "dir")).ok
    assert not call("move_file", src=str(a), dst=str(tree.outside / "a.txt")).ok and a.exists()
    assert not call("move_file", src=str(touch(tree.outside / "o.txt")), dst=str(tree.docs)).ok
    assert not call("move_file", src=str(a), dst=str(tree.docs / "no_such_dir" / "a.txt")).ok
    assert not call("move_file", src=str(tree.docs / "ghost.txt"), dst=str(tree.dl)).ok


def test_move_file_refuses_the_zynx_folder_roots_and_self_moves(tree):
    a = touch(tree.dl / "a.txt")
    assert not call("move_file", src=str(a), dst=str(tree.zynx / "evil.py")).ok
    assert not call("move_file", src=str(tree.zynx / "config.yaml"), dst=str(tree.dl)).ok
    assert not call("move_file", src=str(tree.docs / "AI Sidekick"), dst=str(tree.dl)).ok      # contains zynx
    assert not call("move_file", src=str(tree.docs), dst=str(tree.dl)).ok
    (tree.docs / "p").mkdir()
    assert not call("move_file", src=str(tree.docs / "p"), dst=str(tree.docs / "p" / "inside")).ok
    assert (tree.zynx / "config.yaml").exists() and a.exists()


def test_trash_file_uses_send2trash_and_never_permanent_delete(tree, monkeypatch):
    import send2trash

    sent = []
    monkeypatch.setattr(send2trash, "send2trash", lambda p: sent.append(p))
    monkeypatch.setattr(os, "remove", lambda *a, **k: pytest.fail("permanent delete"))
    monkeypatch.setattr(os, "unlink", lambda *a, **k: pytest.fail("permanent delete"))
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: pytest.fail("permanent delete"))
    f = touch(tree.dl / "junk.tmp.txt")
    r = call("trash_file", path=str(f))
    assert r.ok and sent == [str(f)] and "Recycle Bin" in r.cloud_view and f.exists()   # (the mock moved nothing)


def test_trash_file_refuses_roots_zynx_outside_and_missing(tree, monkeypatch):
    import send2trash

    monkeypatch.setattr(send2trash, "send2trash", lambda p: pytest.fail(f"trashed {p}"))
    for p in (tree.docs, tree.dl, tree.docs / "AI Sidekick", tree.zynx, tree.zynx / "config.yaml",
              touch(tree.outside / "o.txt"), tree.docs / "missing.txt", Path(r"C:\Windows\System32")):
        assert not call("trash_file", path=str(p)).ok, p


def test_no_tool_module_has_a_permanent_delete_of_user_files():
    import inspect

    for mod in ("files", "apps", "system", "phone", "notes", "calendar", "reminders", "browser", "weather_news", "media"):
        src = inspect.getsource(__import__(f"tools.{mod}", fromlist=["x"]))
        for banned in ("os.remove", "os.unlink", "shutil.rmtree", "os.rmdir", "subprocess", "os.system", "Popen", "exec(", "eval(",
                       "keyring", "secrets_store", "powershell"):
            assert banned not in src or (banned == "powershell" and mod == "apps"), (mod, banned)


# ------------------------------------------------------------------ zip_folder

def test_zip_folder_writes_only_under_data_tmp_and_skips_zynx(tree):
    touch(tree.docs / "Bills" / "jan.txt", "jan")
    touch(tree.docs / "Bills" / "sub" / "feb.txt", "feb")
    r = call("zip_folder", path=str(tree.docs / "Bills"))
    assert r.ok and "2 files" in r.cloud_view and "data\\tmp\\Bills_" in r.cloud_view
    z = Path(r.local_view)
    assert z.parent == tree.tmp and z.suffix == ".zip"
    with zipfile.ZipFile(z) as zf:
        assert sorted(zf.namelist()) == ["jan.txt", "sub/feb.txt"]
    # zipping all of Documents must not pull the zynx folder in
    r = call("zip_folder", path=str(tree.docs))
    with zipfile.ZipFile(r.local_view) as zf:
        assert not [n for n in zf.namelist() if "zynx" in n or "config.yaml" in n]
        assert any(n.endswith("jan.txt") for n in zf.namelist())


def test_zip_folder_refuses_outside_files_and_zynx(tree):
    f = touch(tree.docs / "x.txt")
    for p in (tree.outside, f, tree.zynx, tree.zynx / "data", Path("C:\\Windows")):
        assert not call("zip_folder", path=str(p)).ok, p
    assert list(tree.tmp.glob("*.zip")) == []


def test_zip_folder_size_limits(tree, monkeypatch):
    for i in range(5):
        touch(tree.docs / "Many" / f"f{i}.txt", "x" * 10)
    monkeypatch.setattr(files, "ZIP_MAX_FILES", 3)
    r = call("zip_folder", path=str(tree.docs / "Many"))
    assert not r.ok and list(tree.tmp.glob("*.zip")) == []
    monkeypatch.setattr(files, "ZIP_MAX_FILES", 100)
    monkeypatch.setattr(files, "ZIP_MAX_BYTES", 20)
    assert not call("zip_folder", path=str(tree.docs / "Many")).ok and list(tree.tmp.glob("*.zip")) == []


def test_zip_cleanup_only_removes_its_own_old_outputs(tree):
    old_zip, old_png = tree.tmp / "old.zip", tree.tmp / "old.png"
    keep = tree.tmp / "keep.txt"
    for f in (old_zip, old_png, keep):
        touch(f, age_s=3 * 24 * 3600)
    touch(tree.docs / "Z" / "a.txt")
    assert call("zip_folder", path=str(tree.docs / "Z")).ok
    assert not old_zip.exists() and not old_png.exists() and keep.exists()


# ------------------------------------------------------------------ send_file_to_phone / screenshot_to_phone

@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr(bus.services, "send_document", lambda path, caption: out.append((path, caption)), raising=False)
    return out


def test_send_file_to_phone_sends_via_the_hook(tree, sent):
    f = touch(tree.docs / "resume_final.pdf", "x" * 3000)
    r = call("send_file_to_phone", path=str(f))
    assert r.ok and sent == [(str(f), "resume_final.pdf")] and "3 KB" in r.cloud_view


def test_send_file_to_phone_enforces_the_50mb_limit(tree, sent, monkeypatch):
    monkeypatch.setattr(phone, "MAX_BYTES", 1000)
    f = touch(tree.docs / "big.bin", "x" * 1001)
    r = call("send_file_to_phone", path=str(f))
    assert not r.ok and "50 MB" in r.cloud_view and sent == []
    assert call("send_file_to_phone", path=str(touch(tree.docs / "ok.bin", "x" * 1000))).ok
    assert phone.MAX_BYTES == 1000 and 50 * 1024 * 1024 == 52428800


def test_send_file_to_phone_only_from_share_folders(tree, sent):
    assert not call("send_file_to_phone", path=str(touch(tree.desk / "desk.txt"))).ok       # allowed, not shared
    assert not call("send_file_to_phone", path=str(touch(tree.outside / "o.txt"))).ok
    assert not call("send_file_to_phone", path=str(tree.zynx / "config.yaml")).ok
    assert not call("send_file_to_phone", path=str(tree.data / "audit.jsonl")).ok
    assert not call("send_file_to_phone", path=str(tree.docs)).ok                           # a folder
    assert not call("send_file_to_phone", path=str(tree.docs / "missing.pdf")).ok
    assert sent == []


def test_send_file_to_phone_may_send_our_own_zip_output(tree, sent):
    touch(tree.docs / "Z" / "a.txt")
    z = Path(call("zip_folder", path=str(tree.docs / "Z")).local_view)
    assert call("send_file_to_phone", path=str(z)).ok and sent[0][0] == str(z)


def test_send_file_to_phone_channel_down_and_hook_errors(tree, monkeypatch):
    f = touch(tree.docs / "a.pdf")
    monkeypatch.setattr(bus.services, "send_document", None, raising=False)
    r = call("send_file_to_phone", path=str(f))
    assert not r.ok and "isn't connected" in r.cloud_view

    def boom(path, caption):
        raise ConnectionError("telegram down: token 123456:SECRETSECRETSECRETSECRETSECRETSECRET")

    monkeypatch.setattr(bus.services, "send_document", boom, raising=False)
    r = call("send_file_to_phone", path=str(f))
    assert not r.ok and "SECRET" not in r.cloud_view and "ConnectionError" in r.cloud_view


def test_screenshot_to_phone_saves_png_sends_then_deletes_it(tree, sent, monkeypatch):
    from PIL import Image

    seen = {}

    def fake_send(path, caption):
        seen["exists_during_send"] = Path(path).exists()
        seen["path"] = path
        seen["magic"] = Path(path).read_bytes()[:8]

    monkeypatch.setattr(bus.services, "send_document", fake_send, raising=False)
    monkeypatch.setattr(phone, "_grab", lambda: Image.new("RGB", (40, 30), "red"))
    r = call("screenshot_to_phone")
    assert r.ok and seen["exists_during_send"] and seen["magic"] == b"\x89PNG\r\n\x1a\n"
    assert Path(seen["path"]).parent == tree.tmp
    assert not Path(seen["path"]).exists()                              # screenshots are not kept
    assert "red" not in r.cloud_view and r.files == []


def test_screenshot_to_phone_failures_are_graceful_and_leave_no_file(tree, monkeypatch):
    monkeypatch.setattr(bus.services, "send_document", None, raising=False)
    assert not call("screenshot_to_phone").ok
    monkeypatch.setattr(bus.services, "send_document", lambda p, c: None, raising=False)
    monkeypatch.setattr(phone, "_grab", lambda: (_ for _ in ()).throw(OSError("no display")))
    r = call("screenshot_to_phone")
    assert not r.ok and "no display" not in r.cloud_view
    assert list(tree.tmp.glob("*.png")) == []


def test_phone_tool_flags():
    s = tools.get("send_file_to_phone")
    assert s.tier == tools.Tier.CONFIRM and s.outbound and s.data_revealing and s.path_scope == "share"
    sc = tools.get("screenshot_to_phone")
    assert sc.tier == tools.Tier.CONFIRM and sc.outbound and sc.data_revealing and not sc.remote_blocked


# ------------------------------------------------------------------ through the gate

def _ctx(source="chat", sender=None):
    return bus.TaskContext(source=source, sender_id=sender)


async def test_gate_move_file_asks_then_moves(tree, monkeypatch):
    got = []
    bus.get_bridge().ask_approval.connect(got.append)
    src = touch(tree.dl / "invoice.pdf")
    (tree.docs / "Bills").mkdir()
    t = asyncio.create_task(safety.execute("move_file", {"src": "Downloads\\invoice.pdf", "dst": "Documents\\Bills"}, _ctx()))
    for _ in range(300):
        if got:
            break
        await asyncio.sleep(0.01)
    assert got and got[0]["tool"] == "move_file" and got[0]["args"] == {"src": "Downloads\\invoice.pdf", "dst": "Documents\\Bills"}
    assert src.exists()                                              # nothing moved before approval
    assert safety.resolve_approval(got[0]["id"], True, "mascot")
    res = await t
    assert res.ok and (tree.docs / "Bills" / "invoice.pdf").exists() and not src.exists()


async def test_gate_refuses_moving_into_the_zynx_folder_without_asking(tree):
    got = []
    bus.get_bridge().ask_approval.connect(got.append)
    touch(tree.dl / "a.txt")
    res = await safety.execute("move_file", {"src": str(tree.dl / "a.txt"), "dst": str(tree.zynx / "safety.py")}, _ctx())
    assert res.decision == "refused" and got == [] and (tree.dl / "a.txt").exists()
    res = await safety.execute("trash_file", {"path": str(tree.zynx / "data" / "audit.jsonl")}, _ctx())
    assert res.decision == "refused"


async def test_gate_trash_file_asks_and_denial_keeps_the_file(tree, monkeypatch):
    import send2trash

    monkeypatch.setattr(send2trash, "send2trash", lambda p: pytest.fail("trashed without approval"))
    got = []
    bus.get_bridge().ask_approval.connect(got.append)
    f = touch(tree.dl / "keep.txt")
    t = asyncio.create_task(safety.execute("trash_file", {"path": str(f)}, _ctx("voice")))
    for _ in range(300):
        if got:
            break
        await asyncio.sleep(0.01)
    safety.resolve_approval(got[0]["id"], False, "mascot")
    res = await t
    assert res.decision == "denied" and f.exists()


async def test_gate_send_file_from_phone_needs_approval_and_checks_share_scope(tree, sent):
    got = []
    bus.get_bridge().ask_approval.connect(got.append)
    f = touch(tree.docs / "resume_final.pdf", "x" * 4096)
    ctx = _ctx("telegram", 4242)
    t = asyncio.create_task(safety.execute("send_file_to_phone", {"path": "Documents\\resume_final.pdf"}, ctx))
    for _ in range(300):
        if got:
            break
        await asyncio.sleep(0.01)
    assert got[0]["tool"] == "send_file_to_phone" and "4.0 KB" in got[0]["summary"] and str(f) in got[0]["summary"]
    assert sent == []
    assert safety.resolve_approval(got[0]["id"], True, "phone", sender_id=4242)
    res = await t
    assert res.ok and sent == [(str(f), "resume_final.pdf")]
    # a file in an allowed-but-not-shared folder is refused outright, no approval card
    got.clear()
    touch(tree.desk / "private.txt")
    res = await safety.execute("send_file_to_phone", {"path": str(tree.desk / "private.txt")}, _ctx("telegram", 4242))
    assert res.decision == "refused" and got == []


async def test_gate_tainted_task_cannot_send_without_approval(tree, sent, monkeypatch):
    f = touch(tree.docs / "x.pdf")
    got = []
    bus.get_bridge().ask_approval.connect(got.append)
    ctx = _ctx()
    ctx.tainted = True
    t = asyncio.create_task(safety.execute("send_file_to_phone", {"path": str(f)}, ctx))
    for _ in range(300):
        if got:
            break
        await asyncio.sleep(0.01)
    assert sent == []
    safety.resolve_approval(got[0]["id"], False, "mascot")
    assert (await t).decision == "denied"


async def test_gate_phone_send_rate_limit_through_real_tools(tree, sent, monkeypatch):
    monkeypatch.setattr(bus, "notify", lambda *a, **k: None)
    tree.cfg["rate_limits"]["files_to_phone_per_hour"] = 2
    got = []
    bus.get_bridge().ask_approval.connect(lambda req: (got.append(req), safety.resolve_approval(req["id"], True, "mascot")))
    f = touch(tree.docs / "r.pdf")
    results = [await safety.execute("send_file_to_phone", {"path": str(f)}, _ctx()) for _ in range(3)]
    assert [r.ok for r in results[:2]] == [True, True]
    assert results[2].decision == "paused" and safety.is_paused() and len(sent) == 2
    ok, msg = audit.verify()
    assert ok, msg


# ------------------------------------------------------------------ extra hardening

def test_ext_ignores_trailing_dots_and_spaces_like_windows_does():
    assert files._ext(Path("setup.exe ")) == ".exe" and files._ext(Path("setup.exe.")) == ".exe"
    assert files._ext(Path("a.PDF")) == ".pdf" and files._ext(Path("noext")) == ""


@pytest.mark.parametrize("name", ["x.rdp", "x.theme", "x.cab", "x.jnlp", "x.ocx"])
def test_open_file_blocks_more_runnable_types(tree, monkeypatch, name):
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail(f"launched {p}"))
    assert not call("open_file", path=str(touch(tree.dl / name))).ok


def test_open_file_refuses_alternate_data_streams_at_the_tool_level_too(tree, monkeypatch):
    monkeypatch.setattr(os, "startfile", lambda p, *a: pytest.fail(f"launched {p}"))
    f = touch(tree.dl / "doc.txt")
    assert not call("open_file", path=str(f) + ":evil.exe").ok


def test_move_file_will_not_rename_into_a_program_or_script(tree):
    f = touch(tree.dl / "notes.txt", "echo hi")
    for newname in ("run.bat", "run.cmd", "run.ps1", "setup.exe", "x.lnk", "x.js"):
        r = call("move_file", src=str(f), dst=str(tree.dl / newname))
        assert not r.ok and f.exists() and not (tree.dl / newname).exists(), newname
    # renaming between harmless types, and keeping an existing runnable extension, is fine
    assert call("move_file", src=str(f), dst=str(tree.dl / "notes.md")).ok
    exe = touch(tree.dl / "tool.exe")
    assert call("move_file", src=str(exe), dst=str(tree.docs)).ok          # a plain move of a program is not a rename-into
    assert call("move_file", src=str(tree.docs / "tool.exe"), dst=str(tree.docs / "tool2.exe")).ok
