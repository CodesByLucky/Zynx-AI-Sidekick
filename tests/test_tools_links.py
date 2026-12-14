"""tools/links.py (share_link) through the REAL safety gate, with the REAL link server.

Real tool registry + real safety.execute + real audit log + real fileserver on 127.0.0.1 (ephemeral port), in a
throw-away folder tree (tests/test_tools_common.py). The phone is a recorder on ``bus.services.send_text``; nothing
here reaches Telegram, Tailscale or the network.
"""
from __future__ import annotations

import asyncio
import http.client
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from light_common import ctx  # noqa: E402
from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import audit  # noqa: E402
import bus  # noqa: E402
import fileserver  # noqa: E402
import safety  # noqa: E402
import tools  # noqa: E402
import tools.links as links  # noqa: E402
import tools.phone as phone  # noqa: E402

tools.load_all()

OWNER = 4242
PUBLIC = "https://my-pc.tail1234.ts.net"
URL_RE = re.compile(r"https://\S+")


@pytest.fixture
def env(tree, monkeypatch):
    fileserver.shutdown()
    tree.cfg["fileserver"] = {"port": 0, "link_minutes": 10, "max_active_links": 5, "public_url": PUBLIC}
    tree.sent = []
    tree.docs_sent = []
    monkeypatch.setattr(bus.services, "send_text", lambda text: tree.sent.append(text), raising=False)
    monkeypatch.setattr(bus.services, "send_document", lambda p, c="": tree.docs_sent.append(p), raising=False)
    monkeypatch.setattr(bus.services, "send_approval_to_phone", None, raising=False)
    monkeypatch.setattr(bus.services, "approval_closed", None, raising=False)
    tree.chat = []
    bus.get_bridge().chat_message.connect(lambda role, text: tree.chat.append(text))
    yield tree
    fileserver.shutdown()


async def wait_pending(n: int = 1, timeout: float = 3.0) -> list:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        p = safety.pending_approvals()
        if len(p) >= n:
            return p
        await asyncio.sleep(0.01)
    raise AssertionError("no approval request appeared")


async def with_approval(args: dict, c, *, approve: bool, via: str = "mascot", sender=None):
    task = asyncio.create_task(safety.execute("share_link", args, c))
    req = (await wait_pending())[0]
    assert safety.resolve_approval(req["id"], approve, via, sender) is True
    return await asyncio.wait_for(task, 15), req


def fetch(url: str) -> tuple[int, bytes]:
    """Open a link the way the phone would, minus Tailscale: same path, straight to 127.0.0.1."""
    assert url.startswith(PUBLIC + "/f/")
    host, port = fileserver.bound_address()
    c = http.client.HTTPConnection(host, port, timeout=20)
    try:
        c.request("GET", url[len(PUBLIC):])
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def big(path: Path, size: int = 70_000) -> bytes:
    data = bytes(range(256)) * (size // 256) + b"x" * (size % 256)
    path.write_bytes(data)
    return data


def audit_text() -> str:
    p = audit.audit_path()
    return p.read_text(encoding="utf-8") if p.exists() else ""


# ------------------------------------------------------------------ registration

def test_share_link_is_registered_exactly_as_the_catalog_says():
    s = tools.get("share_link")
    assert s is not None and s.fn is links.share_link
    assert s.tier.value == "confirm" and s.group == "phone"
    assert s.path_args == ("path",) and s.path_scope == "share"
    assert s.outbound is True and s.data_revealing is True
    assert s.remote_blocked is False and s.mutates_files is False and s.taints is False
    assert list(s.schema["function"]["parameters"]["properties"]) == ["path"]
    assert s.schema["function"]["parameters"]["required"] == ["path"]


def test_the_tool_module_never_runs_processes_or_reads_secrets():
    src = (ROOT / "tools" / "links.py").read_text(encoding="utf-8")
    for word in ("subprocess", "keyring", "secrets_store", "get_secret", "os.system", "tailscale serve --"):
        assert word not in src, word


# ------------------------------------------------------------------ through the gate

async def test_denial_creates_no_link_and_sends_nothing(env):
    f = env.dl / "movie.mkv"
    big(f)
    res, req = await with_approval({"path": str(f)}, ctx(), approve=False)
    assert res.decision == "denied" and not res.ok
    assert req["tool"] == "share_link" and "movie.mkv" in req["summary"] and "size=" in req["summary"]
    assert env.sent == [] and env.chat == []
    assert fileserver.active_links() == 0 and not fileserver.is_running()
    assert len(safety._phone_sends) == 0


async def test_a_very_long_path_cannot_hide_the_file_name_on_the_share_link_card(env):
    """REVIEW L1: the card of a link/download must always show the real file name, however long the path is."""
    deep = env.dl.joinpath(*[f"semester_documents_{i:02d}_" + "x" * 30 for i in range(6)])
    long_path = str(deep / "semester_marksheet.pdf")
    assert len(long_path) > 338
    res, req = await with_approval({"path": long_path}, ctx(), approve=False)
    assert res.decision == "denied" and fileserver.active_links() == 0
    assert "semester_marksheet.pdf" in req["summary"]                    # the end of the path survives
    assert req["args"] == {"path": long_path}                            # and the raw argument is what was approved
    assert env.sent == []


def test_the_card_text_keeps_the_file_name_for_any_long_path():
    long_path = str(Path("C:/Users/x/Downloads").joinpath(*["a" * 60] * 8, "semester_marksheet.pdf"))
    assert len(long_path) > 500
    card = safety._summary("share_link", {"path": long_path}, {"path": Path(long_path)})
    assert "semester_marksheet.pdf" in card and card.startswith("share_link(")


async def test_approval_sends_exactly_one_message_and_the_link_works_once(env):
    f = env.dl / "holiday video.mp4"
    data = big(f, 300_000)
    res, req = await with_approval({"path": str(f)}, ctx(), approve=True)
    assert res.ok and res.decision == "ran", res
    assert len(env.sent) == 1
    msg = env.sent[0]
    urls = URL_RE.findall(msg)
    assert len(urls) == 1 and "holiday video.mp4" in msg and "10 minutes" in msg
    url = urls[0]
    token = url.split("/")[4]
    assert len(token) >= 43
    # the capability never reaches a cloud model, the approval card or the audit log
    for text in (res.cloud_view, res.for_backend(cloud=True), req["summary"], str(req["args"]), audit_text()):
        assert token not in text and "/f/" not in text and PUBLIC not in text
    assert res.cloud_view == "Sent a one-time download link for holiday video.mp4 (293 KB), valid 10 minutes."
    assert res.files == []
    assert len(safety._phone_sends) == 1                       # counted like a file sent to the phone
    status, body = await asyncio.to_thread(fetch, url)
    assert status == 200 and body == data
    for _ in range(300):                                        # used up once the last byte went out
        if fileserver.active_links() == 0:
            break
        await asyncio.sleep(0.01)
    assert fileserver.active_links() == 0
    assert token not in audit_text()


async def test_a_path_outside_the_share_folders_is_refused_before_any_approval(env):
    (env.desk / "desk.bin").write_bytes(b"x" * 100)
    (env.outside / "o.bin").write_bytes(b"x" * 100)
    for path in (str(env.desk / "desk.bin"), str(env.outside / "o.bin"), str(env.zynx / "config.yaml"),
                 str(env.dl / ".." / ".." / "outside" / "o.bin"), "Desktop\\desk.bin"):
        res = await safety.execute("share_link", {"path": path}, ctx())
        assert res.decision == "refused", path
        assert safety.pending_approvals() == []
    assert env.sent == [] and not fileserver.is_running()


async def test_share_link_counts_toward_files_to_phone_per_hour(env):
    env.cfg["rate_limits"]["files_to_phone_per_hour"] = 2
    files = []
    for i in range(3):
        f = env.dl / f"part{i}.zip"
        big(f, 1000 + i)
        files.append(f)
    c = ctx()
    r1, _ = await with_approval({"path": str(files[0])}, c, approve=True)
    r2 = await asyncio.wait_for(_send_file_approved(files[1], c), 15)          # the same budget as send_file_to_phone
    assert r1.ok and r2.ok
    r3 = await asyncio.wait_for(safety.execute("share_link", {"path": str(files[2])}, c), 15)
    assert r3.decision == "paused" and safety.is_paused()
    assert len(env.sent) == 1 and len(env.docs_sent) == 1
    assert fileserver.active_links() == 1


async def _send_file_approved(f: Path, c):
    task = asyncio.create_task(safety.execute("send_file_to_phone", {"path": str(f)}, c))
    req = (await wait_pending())[0]
    safety.resolve_approval(req["id"], True, "mascot")
    return await task


async def test_from_the_phone_the_owner_approves_on_the_phone(env):
    f = env.docs / "thesis.pdf"
    data = big(f, 5000)
    res, req = await with_approval({"path": str(f)}, ctx("telegram", OWNER), approve=True, via="phone", sender=OWNER)
    assert res.ok and req["source"] == "telegram" and len(env.sent) == 1
    status, body = await asyncio.to_thread(fetch, URL_RE.findall(env.sent[0])[0])
    assert status == 200 and body == data


async def test_zynx_zip_output_in_data_tmp_can_be_shared(env):
    z = env.tmp / "project.zip"
    data = big(z, 2048)
    res, _ = await with_approval({"path": str(z)}, ctx(), approve=True)
    assert res.ok and len(env.sent) == 1
    assert (await asyncio.to_thread(fetch, URL_RE.findall(env.sent[0])[0]))[1] == data


async def test_without_public_url_it_says_to_run_the_setup_script_and_makes_no_link(env):
    env.cfg["fileserver"]["public_url"] = ""
    f = env.dl / "big.iso"
    big(f)
    res, _ = await with_approval({"path": str(f)}, ctx(), approve=True)
    assert not res.ok and "setup_tailscale.py" in res.cloud_view
    assert env.sent == [] and fileserver.active_links() == 0 and not fileserver.is_running()


@pytest.mark.parametrize("bad", ["http://my-pc.tail1234.ts.net", "https://x.ts.net/path?q=1", "https://user@x.ts.net",
                                 "my-pc.tail1234.ts.net"])
async def test_a_malformed_public_url_is_refused(env, bad):
    env.cfg["fileserver"]["public_url"] = bad
    f = env.dl / "big.iso"
    big(f)
    res, _ = await with_approval({"path": str(f)}, ctx(), approve=True)
    assert not res.ok and env.sent == [] and fileserver.active_links() == 0


async def test_phone_channel_down_shows_the_link_on_the_pc_only(env, monkeypatch):
    monkeypatch.setattr(bus.services, "send_text", None, raising=False)
    f = env.dl / "report.zip"
    data = big(f)
    res, _ = await with_approval({"path": str(f)}, ctx(), approve=True)
    assert res.ok and "isn't connected" in res.cloud_view
    assert PUBLIC not in res.cloud_view and "/f/" not in res.cloud_view
    assert isinstance(res.local_view, str) and PUBLIC + "/f/" in res.local_view
    assert len(env.chat) == 1 and PUBLIC + "/f/" in env.chat[0]           # shown in the mascot chat box
    url = URL_RE.findall(env.chat[0])[0]
    assert (await asyncio.to_thread(fetch, url)) == (200, data)


async def test_a_failed_phone_send_is_reported_and_keeps_the_link_off_the_cloud(env, monkeypatch):
    def boom(text: str) -> None:
        raise TimeoutError("telegram did not answer")

    monkeypatch.setattr(bus.services, "send_text", boom, raising=False)
    f = env.dl / "report.zip"
    big(f)
    res, _ = await with_approval({"path": str(f)}, ctx(), approve=True)
    assert not res.ok and "TimeoutError" in res.cloud_view and PUBLIC not in res.cloud_view
    assert PUBLIC + "/f/" in res.local_view and len(env.chat) == 1


async def test_tainted_task_still_asks_and_a_denial_after_a_web_read_makes_no_link(env):
    f = env.dl / "x.bin"
    big(f)
    res, req = await with_approval({"path": str(f)}, ctx(tainted=True), approve=False)
    assert res.decision == "denied" and env.sent == [] and fileserver.active_links() == 0


# ------------------------------------------------------------------ tools/phone.py: the over-50-MB refusal

def test_send_file_to_phone_suggests_a_one_time_link_for_big_files(env, monkeypatch):
    monkeypatch.setattr(phone, "MAX_BYTES", 1000)
    f = env.docs / "big.bin"
    f.write_bytes(b"x" * 1001)
    r = tools.get("send_file_to_phone").fn(path=str(f))
    assert not r.ok and "50 MB" in r.cloud_view and "one-time download link" in r.cloud_view
    assert env.docs_sent == []
