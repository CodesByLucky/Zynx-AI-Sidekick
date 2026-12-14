"""Resource guard (resources.py): the GPU test must ignore Ollama's OWN load (N13), and NVML must come back after a
failure (N7/M9). Every probe is faked: no GPU, no Ollama, no model, no sleep. """
from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import resources  # noqa: E402

GUARD = {"min_free_ram_gb": 1.0, "min_free_ram_gb_gpu": 0.5, "min_free_vram_gb": 2.8,
         "max_gpu_util_pct": 30, "require_ac_power": True}


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def rig(monkeypatch):
    """A guard whose every probe is injected. rig.raw = successive raw NVML readings, rig.own = Ollama's share."""
    resources._cache.clear()
    clock = Clock()
    r = NS(clock=clock, sleeps=[], raw=[5], own=0, loaded=False, own_calls=0)
    monkeypatch.setitem(config.load_config(), "guard", dict(GUARD))
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: NS(available=8 * 2**30))
    monkeypatch.setattr(resources.psutil, "sensors_battery", lambda: NS(power_plugged=True, percent=90))
    monkeypatch.setattr(resources, "_now", clock)
    monkeypatch.setattr(resources, "_sleep", lambda s: (r.sleeps.append(s), setattr(clock, "t", clock.t + s)))
    monkeypatch.setattr(resources, "_last_local_reply", None)

    def read_raw():
        return r.raw.pop(0) if len(r.raw) > 1 else r.raw[0]

    def share():
        r.own_calls += 1
        v = r.own
        return v() if callable(v) else v

    monkeypatch.setattr(resources, "_read_gpu_util", read_raw)
    monkeypatch.setattr(resources, "_ollama_gpu_share", share)
    monkeypatch.setattr(resources, "ollama_model_loaded", lambda: r.loaded)
    monkeypatch.setattr(resources, "free_vram_gb", lambda: None)
    yield r
    resources._cache.clear()


# ------------------------------------------------------------------ N13: Ollama's own GPU work

def test_an_idle_or_lightly_used_gpu_is_returned_as_it_is_and_costs_nothing(rig):
    rig.raw = [12]
    rig.own = lambda: pytest.fail("the busy-path lookups must not run for a reading under the limit")
    assert resources._effective_gpu_util() == 12
    assert rig.sleeps == []
    rig.raw = [30]
    assert resources._effective_gpu_util() == 30                       # exactly the limit is not busy


def test_gpu_load_that_is_ollamas_own_is_ignored(rig):
    """The live finding: right after a local reply NVML shows 94%, almost all of it Ollama's own work."""
    rig.raw, rig.own = [94], 90
    assert resources._effective_gpu_util() == 4
    assert rig.sleeps == []                                            # no waiting: per-process info answered it
    resources._cache.clear()
    assert resources.local_ok() == (True, "")                          # the next private request is not refused


def test_the_next_private_request_after_a_local_reply_is_not_told_gpu_busy(rig):
    rig.raw, rig.own = [70], 70
    for _ in range(3):
        resources._cache.clear()
        assert resources.local_ok() == (True, "")


def test_other_programs_using_the_gpu_still_make_the_guard_say_busy(rig):
    rig.raw, rig.own = [90, 85], 10                                    # a game: 80% is not Ollama's
    ok, why = resources.local_ok()
    assert (ok, why) == (False, "GPU busy (75%)")                      # the lower of the two readings, minus Ollama's 10
    assert rig.sleeps == [resources.GPU_RECHECK_S]                     # it re-checked once before believing it


def test_a_busy_reading_must_persist_when_the_driver_gives_no_per_process_info(rig):
    rig.own = None                                                     # NVML cannot say who uses the GPU
    rig.raw = [88, 12]                                                 # a 0.4 s spike
    assert resources._effective_gpu_util() == 12
    assert rig.sleeps == [0.4]
    rig.raw = [88, 80]
    assert resources._effective_gpu_util() == 80                       # still busy 0.4 s later: believed


def test_a_local_reply_that_just_finished_explains_the_spike_while_the_model_is_loaded(rig):
    rig.own, rig.raw, rig.loaded = None, [92], True
    resources.note_local_reply()
    rig.clock.t += 3.0
    assert resources._effective_gpu_util() == 0
    assert rig.sleeps == []                                            # skipped without waiting
    resources._cache.clear()
    assert resources.local_ok() == (True, "")


def test_the_recent_reply_rule_needs_the_model_loaded_and_expires_after_five_seconds(rig):
    rig.own, rig.raw = None, [92, 91]
    resources.note_local_reply()
    rig.loaded = False                                                 # Ollama unloaded it: not its tail
    assert resources._effective_gpu_util() == 91 and rig.sleeps == [0.4]
    rig.sleeps.clear()
    rig.loaded, rig.raw = True, [92, 91]
    rig.clock.t += resources.OWN_REPLY_WINDOW_S + 0.1                  # too long ago
    assert resources._effective_gpu_util() == 91 and rig.sleeps == [0.4]


def test_nvml_gone_means_none_and_never_waits(rig):
    rig.raw = [None]
    assert resources._effective_gpu_util() is None
    assert rig.sleeps == [] and resources.gpu_util_pct() is None


def test_the_guard_uses_the_configured_limit(rig):
    config.load_config()["guard"]["max_gpu_util_pct"] = 60
    rig.raw, rig.own = [50], None
    assert resources._effective_gpu_util() == 50 and resources.local_ok() == (True, "")


def test_the_effective_reading_is_cached_for_the_probe_ttl(rig, monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(resources.time, "monotonic", lambda: t[0])
    rig.raw, rig.own = [94], 90
    assert resources.gpu_util_pct() == 4
    n = rig.own_calls
    for _ in range(5):
        resources.gpu_util_pct()
    assert rig.own_calls == n                                          # one probe, not one per request
    t[0] += resources.PROBE_TTL_S + 0.1
    resources.gpu_util_pct()
    assert rig.own_calls == n + 1


def test_a_failing_per_process_lookup_falls_back_to_the_recheck(rig):
    def boom():
        raise RuntimeError("psutil died")

    rig.own, rig.raw = boom, [90, 15]
    assert resources._effective_gpu_util() == 15                       # treated as "unknown", never raised


# ------------------------------------------------------------------ the per-process lookups with injected samples

def test_ollama_share_sums_the_latest_sample_of_each_ollama_process(monkeypatch):
    monkeypatch.setattr(resources, "_ollama_pids", lambda: {10, 11})
    monkeypatch.setattr(resources, "_gpu_process_samples", lambda: [
        (10, 20, 50), (10, 70, 100),                                   # the later sample of pid 10 wins
        (11, 5, 100), (99, 40, 100),                                   # pid 99 is somebody else's
    ])
    assert resources._ollama_gpu_share() == 75
    monkeypatch.setattr(resources, "_gpu_process_samples", lambda: [(10, 80, 1), (11, 80, 1)])
    assert resources._ollama_gpu_share() == 100                        # never above 100


def test_ollama_share_is_zero_when_ollama_is_not_running_and_none_when_unknown(monkeypatch):
    monkeypatch.setattr(resources, "_gpu_process_samples", lambda: pytest.fail("nothing to look up"))
    monkeypatch.setattr(resources, "_ollama_pids", lambda: set())
    assert resources._ollama_gpu_share() == 0
    monkeypatch.setattr(resources, "_ollama_pids", lambda: None)
    assert resources._ollama_gpu_share() is None
    monkeypatch.setattr(resources, "_ollama_pids", lambda: {7})
    monkeypatch.setattr(resources, "_gpu_process_samples", lambda: None)
    assert resources._ollama_gpu_share() is None


def test_ollama_pids_come_from_the_process_names(monkeypatch):
    procs = [NS(info={"pid": 1, "name": "System"}), NS(info={"pid": 20, "name": "ollama.exe"}),
             NS(info={"pid": 21, "name": "Ollama app.exe"}), NS(info={"pid": 22, "name": "ollama_llama_server.exe"}),
             NS(info={"pid": 30, "name": None}), NS(info={"pid": 31, "name": "brave.exe"})]
    monkeypatch.setattr(resources.psutil, "process_iter", lambda attrs=None: iter(procs))
    assert resources._ollama_pids() == {20, 21, 22}

    def boom(attrs=None):
        raise OSError("access denied")

    monkeypatch.setattr(resources.psutil, "process_iter", boom)
    assert resources._ollama_pids() is None


def test_gpu_process_samples_read_nvml_and_say_none_when_the_driver_cannot(monkeypatch):
    fake = types.SimpleNamespace(nvmlDeviceGetProcessUtilization=lambda h, ts: [
        NS(pid=8804, smUtil=25, timeStamp=111), NS(pid=1064, smUtil=0, timeStamp=111)])
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(resources, "_nvml_ready", lambda: True)
    monkeypatch.setattr(resources, "_nvml_handle", object())
    assert resources._gpu_process_samples() == [(8804, 25, 111), (1064, 0, 111)]

    def not_supported(h, ts):
        raise RuntimeError("NVML_ERROR_NOT_SUPPORTED")

    fake.nvmlDeviceGetProcessUtilization = not_supported
    assert resources._gpu_process_samples() is None
    monkeypatch.setattr(resources, "_nvml_ready", lambda: False)
    assert resources._gpu_process_samples() is None


def test_note_local_reply_and_shutdown(monkeypatch):
    clock = Clock(500.0)
    monkeypatch.setattr(resources, "_now", clock)
    monkeypatch.setattr(resources, "_last_local_reply", None)
    assert resources._own_reply_just_finished() is False
    resources.note_local_reply()
    clock.t += 4.9
    assert resources._own_reply_just_finished() is True
    clock.t += 0.2
    assert resources._own_reply_just_finished() is False
    resources.note_local_reply()
    resources.shutdown()
    assert resources._own_reply_just_finished() is False


# ------------------------------------------------------------------ N7/M9: NVML comes back after a failure

class FakeNvml:
    """Just enough pynvml for _nvml_ready. fail_init: how many nvmlInit calls raise before one works."""

    def __init__(self, fail_init: int = 0):
        self.fail_init = fail_init
        self.inits = 0
        self.shutdowns = 0
        self.util = 20
        self.util_error: Exception | None = None

    def nvmlInit(self):
        self.inits += 1
        if self.fail_init > 0:
            self.fail_init -= 1
            raise RuntimeError("NVML_ERROR_DRIVER_NOT_LOADED")

    def nvmlShutdown(self):
        self.shutdowns += 1

    def nvmlDeviceGetCount(self):
        return 1

    def nvmlDeviceGetHandleByIndex(self, i):
        return object()

    def nvmlDeviceGetUtilizationRates(self, h):
        if self.util_error:
            raise self.util_error
        return NS(gpu=self.util)


@pytest.fixture
def nvml(monkeypatch):
    fake = FakeNvml()
    clock = Clock(1000.0)
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(resources, "_now", clock)
    monkeypatch.setattr(resources, "_nvml_state", None)
    monkeypatch.setattr(resources, "_nvml_failed_at", None)
    monkeypatch.setattr(resources, "_nvml_handle", None)
    monkeypatch.setattr(resources, "_nvml_warned", True)
    resources._cache.clear()
    fake.clock = clock
    yield fake
    resources._cache.clear()


def test_a_failed_nvml_init_is_retried_after_the_cooldown_not_never(nvml):
    nvml.fail_init = 1
    assert resources._nvml_ready() is False and nvml.inits == 1
    nvml.clock.t += resources.NVML_RETRY_S - 1
    assert resources._nvml_ready() is False and nvml.inits == 1        # still cooling down: no new attempt
    nvml.clock.t += 2
    assert resources._nvml_ready() is True and nvml.inits == 2         # the driver is back: ready again
    assert resources._nvml_ready() is True and nvml.inits == 2         # and it stays initialised once


def test_a_machine_without_a_gpu_keeps_trying_only_once_a_minute(nvml):
    nvml.fail_init = 10 ** 6
    for _ in range(50):
        assert resources._nvml_ready() is False
        nvml.clock.t += 1.0
    assert nvml.inits == 1                                             # 50 s: one attempt
    nvml.clock.t += 20
    resources._nvml_ready()
    assert nvml.inits == 2


def test_a_query_that_fails_after_resume_drops_nvml_and_recovers_after_the_cooldown(nvml):
    assert resources._nvml_ready() is True
    nvml.util_error = RuntimeError("NVML_ERROR_GPU_IS_LOST")
    assert resources._read_gpu_util() is None                          # treated as free, never raises
    assert nvml.shutdowns == 1                                         # released so a fresh init is possible
    assert resources._nvml_ready() is False                            # cooling down
    nvml.util_error = None
    nvml.clock.t += resources.NVML_RETRY_S + 1
    assert resources._read_gpu_util() == 20
    assert nvml.inits == 2


def test_a_failed_memory_query_is_handled_the_same_way(nvml):
    def boom(h):
        raise RuntimeError("NVML_ERROR_UNKNOWN")

    nvml.nvmlDeviceGetMemoryInfo = boom
    assert resources._nvml_ready() is True
    assert resources._read_free_vram_gb() is None
    assert resources._nvml_state is False


def test_reset_nvml_makes_the_next_probe_initialise_again(nvml):
    assert resources._nvml_ready() is True
    resources.reset_nvml()
    assert nvml.shutdowns == 1 and resources._nvml_state is None
    assert resources._nvml_ready() is True and nvml.inits == 2


def test_nvml_unavailable_for_good_still_means_the_gpu_counts_as_free(nvml):
    nvml.fail_init = 10 ** 6
    assert resources._read_gpu_util() is None
    assert resources.gpu_util_pct() is None


# ------------------------------------------------------------------ health

def test_ollama_health_is_reported_from_the_api_ps_probe(monkeypatch):
    import json
    import urllib.request

    seen = []
    fake_health = types.SimpleNamespace(report=lambda name, ok, detail="": seen.append((name, ok, detail)))
    monkeypatch.setitem(sys.modules, "health", fake_health)

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"models": []}).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: Resp())
    resources._cache.clear()
    assert resources.ollama_model_loaded() is False
    assert seen[-1][:2] == ("ollama", True)

    def refuse(url, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    resources._cache.clear()
    assert resources.ollama_model_loaded() is False                    # never raises
    assert seen[-1][:2] == ("ollama", False) and "OSError" in seen[-1][2]
    resources._cache.clear()


def test_the_health_helper_never_raises_and_works_without_health_py(monkeypatch):
    monkeypatch.setitem(sys.modules, "health", None)                   # `import health` raises ImportError
    resources._health("ollama", True, "fine")

    def boom(*a):
        raise RuntimeError("health is broken")

    monkeypatch.setitem(sys.modules, "health", types.SimpleNamespace(report=boom))
    resources._health("ollama", False, "down")


def test_source_keeps_the_guard_cheap_and_process_free():
    text = (Path(resources.__file__)).read_text(encoding="utf-8")
    assert "subprocess" not in text and "keyring" not in text and "secrets_store" not in text
