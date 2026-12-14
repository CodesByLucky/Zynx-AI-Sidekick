"""Resource guard, Groq quota counter and the resource log.

* local_ok()       PDF p.20: free RAM, AC power, GPU utilisation. Runs before every local model call.
                   The GPU reading leaves out Ollama's own work (a reply that just finished); NVML is retried
                   after a cooldown instead of staying failed.
* Groq quota       30 requests/minute, 1,000 requests/day and 8,000 tokens/minute PER MODEL (free plan), counted
                   locally. Requests are persisted to data/groq_usage.json so a restart does not forget the day's
                   usage; tokens (from response.usage) only matter for one minute and stay in memory.
* log_resources()  one psutil line per call into logs/resources.log (main.py calls it on a timer).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

import psutil

import config

log = logging.getLogger("zynx.resources")

# ------------------------------------------------------------------ resource guard

NVML_RETRY_S = 60.0                       # after NVML fails (init or a query), try again once this much time has passed
DEFAULT_MAX_GPU_PCT = 30.0                # guard.max_gpu_util_pct default
GPU_RECHECK_S = 0.4                       # a busy reading must still be busy this much later (when we cannot tell why)
OWN_REPLY_WINDOW_S = 5.0                  # a local reply this recent explains a GPU spike (Ollama's own work)

_nvml_lock = threading.Lock()
_nvml_state: Optional[bool] = None      # None = not tried yet, True = ready, False = unavailable until NVML_RETRY_S passes
_nvml_handle = None
_nvml_failed_at: Optional[float] = None   # when NVML last failed; None = failed without a retry time (stays failed)
_nvml_warned = False
_last_local_reply: Optional[float] = None


def _now() -> float:
    return time.monotonic()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _health(name: str, ok: bool, detail: str = "") -> None:
    """Tell health.py (the /status and tray health page) about a component. Never raises; a no-op until health.py exists."""
    try:
        import health

        health.report(name, ok, detail)
    except Exception:
        pass


def _nvml_ready() -> bool:
    """Initialise NVML. If it is unavailable (no NVIDIA GPU / driver, or it broke after a sleep/resume) log once and say
    False, but ask again after NVML_RETRY_S instead of staying failed for the rest of the uptime (REVIEW M9)."""
    global _nvml_state, _nvml_handle, _nvml_warned, _nvml_failed_at
    with _nvml_lock:
        if _nvml_state:
            return True
        if _nvml_state is False and (_nvml_failed_at is None or 0 <= _now() - _nvml_failed_at < NVML_RETRY_S):
            return False
        inited = False
        try:
            import pynvml

            pynvml.nvmlInit()
            inited = True
            if pynvml.nvmlDeviceGetCount() < 1:
                raise RuntimeError("no NVIDIA GPU found")
            _nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            _nvml_state = True
        except Exception as e:  # ImportError, NVMLError, RuntimeError...
            if inited:
                try:
                    pynvml.nvmlShutdown()          # balance the nvmlInit that did succeed
                except Exception:
                    pass
            _nvml_state = False
            _nvml_failed_at = _now()
            if not _nvml_warned:
                _nvml_warned = True
                log.info("NVML unavailable (%s); treating the GPU as free, will retry in %.0f s",
                         type(e).__name__, NVML_RETRY_S)
        return bool(_nvml_state)


def _nvml_failed(err: BaseException) -> None:
    """A query on a ready NVML failed (driver reset, resume from sleep): drop it and retry after the cooldown."""
    global _nvml_state, _nvml_failed_at
    with _nvml_lock:
        if _nvml_state:
            try:
                import pynvml

                pynvml.nvmlShutdown()
            except Exception:
                pass
        _nvml_state = False
        _nvml_failed_at = _now()
    log.info("NVML query failed (%s); treating the GPU as free, will retry in %.0f s", type(err).__name__, NVML_RETRY_S)


def reset_nvml() -> None:
    """Forget NVML so the next probe initialises it afresh (a sleep/resume hook calls this)."""
    global _nvml_state, _nvml_failed_at
    with _cache_lock:
        _cache.pop("gpu_util", None)
        _cache.pop("free_vram", None)
    with _nvml_lock:
        if _nvml_state:
            try:
                import pynvml

                pynvml.nvmlShutdown()
            except Exception:
                pass
        _nvml_state = None
        _nvml_failed_at = None


PROBE_TTL_S = 5.0                         # NVML and Ollama /api/ps reads are reused for this long
_cache: dict[str, tuple[float, object]] = {}
_cache_lock = threading.Lock()


def _cached(key: str, read):
    """read() at most once per PROBE_TTL_S. A probe that raises is cached as None, so a dead Ollama or
    a missing driver never costs more than one failed attempt every few seconds."""
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] < PROBE_TTL_S:
            return hit[1]
    try:
        value = read()
    except Exception:
        value = None
    with _cache_lock:
        _cache[key] = (time.monotonic(), value)
    return value


def _read_gpu_util() -> Optional[int]:
    """GPU 0 utilisation straight from NVML, every process included, no cache."""
    if not _nvml_ready():
        return None
    try:
        import pynvml

        return int(pynvml.nvmlDeviceGetUtilizationRates(_nvml_handle).gpu)
    except Exception as e:
        _nvml_failed(e)
        return None


# -- N13: the local model's own GPU work must not make the guard answer "GPU busy" to the next private request.
# Found live 2026-10-29: for 1-2 s after a local reply NVML shows 70-94% because of Ollama itself.

def note_local_reply() -> None:
    """brain.chat calls this when a local model reply has finished (success or not)."""
    global _last_local_reply
    _last_local_reply = _now()


def _own_reply_just_finished() -> bool:
    t = _last_local_reply
    return t is not None and 0 <= _now() - t <= OWN_REPLY_WINDOW_S


def _ollama_pids() -> Optional[set]:
    """PIDs of Ollama's processes (ollama.exe, its runner, the tray app), or None if the process list cannot be read."""
    try:
        return {p.info["pid"] for p in psutil.process_iter(["pid", "name"])
                if str(p.info.get("name") or "").lower().startswith("ollama")}
    except Exception:
        return None


def _gpu_process_samples() -> Optional[list]:
    """[(pid, sm_util_percent, timestamp)] from NVML's per-process utilisation, or None when this driver cannot say."""
    if not _nvml_ready():
        return None
    try:
        import pynvml

        return [(int(s.pid), int(s.smUtil), int(s.timeStamp))
                for s in pynvml.nvmlDeviceGetProcessUtilization(_nvml_handle, 0)]
    except Exception:
        return None


def _ollama_gpu_share() -> Optional[int]:
    """Percent of the GPU that Ollama's processes used in the latest samples; 0 if Ollama is not running; None = unknown."""
    pids = _ollama_pids()
    if pids is None:
        return None
    if not pids:
        return 0
    samples = _gpu_process_samples()
    if samples is None:
        return None
    latest: dict[int, tuple[int, int]] = {}
    for pid, sm, ts in samples:
        if pid in pids and (pid not in latest or ts >= latest[pid][1]):
            latest[pid] = (sm, ts)
    return min(100, sum(sm for sm, _ in latest.values()))


def _without_ollama(util: int) -> int:
    """The part of a total reading that is not Ollama's (the whole reading if we cannot tell)."""
    try:
        own = _ollama_gpu_share()
    except Exception:
        own = None
    return util if own is None else max(0, util - own)


def _gpu_limit() -> float:
    try:
        return float((config.load_config().get("guard") or {}).get("max_gpu_util_pct", DEFAULT_MAX_GPU_PCT))
    except Exception:
        return DEFAULT_MAX_GPU_PCT


def _effective_gpu_util() -> Optional[int]:
    """GPU 0 utilisation in percent WITHOUT Ollama's own work, or None if NVML is unavailable.

    Cheap path: a reading at or under the limit is returned as it is. Only a busy reading is looked into:
    1. subtract what NVML says Ollama's processes used (per-process info);
    2. still busy, but a local reply finished a moment ago and the model is resident: it is the model's own tail, ignore;
    3. otherwise it must persist: read again GPU_RECHECK_S later, and only a reading busy both times counts.
    """
    util = _read_gpu_util()
    if util is None:
        return None
    limit = _gpu_limit()
    if util <= limit:
        return util
    rest = _without_ollama(util)
    if rest <= limit:
        log.debug("GPU at %d%% is Ollama's own work (%d%% from other programs); not busy", util, rest)
        return rest
    if _own_reply_just_finished() and ollama_model_loaded():
        log.debug("GPU at %d%% right after a local reply; treating it as the model's own work", util)
        return 0
    _sleep(GPU_RECHECK_S)
    again = _read_gpu_util()
    if again is None:
        return rest
    return min(rest, _without_ollama(again))


def gpu_util_pct() -> Optional[int]:
    """GPU 0 utilisation in percent, not counting Ollama's own work, or None if NVML is not available. Cached for
    PROBE_TTL_S."""
    return _cached("gpu_util", _effective_gpu_util)


def _read_free_vram_gb() -> Optional[float]:
    if not _nvml_ready():
        return None
    try:
        import pynvml

        return pynvml.nvmlDeviceGetMemoryInfo(_nvml_handle).free / 2**30
    except Exception as e:
        _nvml_failed(e)
        return None


def free_vram_gb() -> Optional[float]:
    """Free GPU memory in GB, or None if NVML is not available. Cached for PROBE_TTL_S."""
    return _cached("free_vram", _read_free_vram_gb)


def _read_ollama_loaded() -> bool:
    import urllib.request

    cfg = (config.load_config().get("brain") or {}).get("local") or {}
    base = str(cfg.get("base_url", "http://127.0.0.1:11434/v1/")).rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    want = str(cfg.get("model", ""))
    try:
        with urllib.request.urlopen(f"{root}/api/ps", timeout=1.0) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        _health("ollama", False, f"not reachable ({type(e).__name__})")
        raise
    _health("ollama", True, "reachable")
    for m in data.get("models") or []:
        if m.get("name") in (want, f"{want}:latest") or m.get("model") in (want, f"{want}:latest"):
            return float(m.get("size_vram") or 0) > 0
    return False


def ollama_model_loaded() -> bool:
    """True if Ollama already holds the configured model in GPU memory (size_vram > 0). Never raises;
    False when Ollama is down. Cached for PROBE_TTL_S."""
    return bool(_cached("ollama_ps", _read_ollama_loaded))


def shutdown() -> None:
    global _nvml_state, _nvml_failed_at, _last_local_reply
    with _cache_lock:
        _cache.clear()
    with _nvml_lock:
        if _nvml_state:
            try:
                import pynvml

                pynvml.nvmlShutdown()
            except Exception:
                pass
        _nvml_state = None
        _nvml_failed_at = None
    _last_local_reply = None


LOADED_MODEL_MIN_FREE_RAM_GB = 0.3        # model already resident in VRAM: the OS only needs a little headroom


def _ram_requirement(guard: dict, min_free_gb: float) -> tuple[float, str]:
    """Which RAM rule applies right now, and why: (GB needed, short explanation for the reason text)."""
    if ollama_model_loaded():
        return float(guard.get("min_free_ram_gb_loaded", LOADED_MODEL_MIN_FREE_RAM_GB)), "model already loaded in GPU memory"
    vram = free_vram_gb()
    if vram is None:
        return min_free_gb, "no GPU memory info"
    if vram >= float(guard.get("min_free_vram_gb", 2.8)):
        return float(guard.get("min_free_ram_gb_gpu", 0.5)), f"model fits in {vram:.1f} GB free VRAM"
    return min_free_gb, f"not enough free VRAM: {vram:.1f} GB"


def local_ok() -> tuple[bool, str]:
    """May the local model run right now? Returns (ok, reason). reason is '' when ok."""
    guard = (config.load_config().get("guard") or {})
    min_free_gb = float(guard.get("min_free_ram_gb", 1.0))
    max_gpu = float(guard.get("max_gpu_util_pct", DEFAULT_MAX_GPU_PCT))
    need_ac = bool(guard.get("require_ac_power", True))

    free_gb = psutil.virtual_memory().available / 2**30
    if free_gb < min_free_gb:
        # Below the strict (CPU-sized) threshold: a model that lives in VRAM needs far less system RAM.
        # The probes below run only on this path and are cached, so the usual case costs nothing.
        try:
            need, why = _ram_requirement(guard, min_free_gb)
        except Exception:                      # a bad config value must not make the guard raise: be strict
            need, why = min_free_gb, "guard probe failed"
        need = min(need, min_free_gb)          # a GPU rule can only relax the requirement, never raise it
        if free_gb < need:
            return False, f"low RAM: {free_gb:.1f} GB free, need {need:.1f} ({why})"
    if need_ac:
        try:
            batt = psutil.sensors_battery()
        except Exception:
            batt = None
        if batt is not None and batt.power_plugged is False:
            return False, "on battery"
    util = gpu_util_pct()
    if util is not None and util > max_gpu:
        return False, f"GPU busy ({util}%)"
    return True, ""


# ------------------------------------------------------------------ Groq quota (per model)

RPM_LIMIT = 30
RPD_LIMIT = 1000
TPM_LIMIT = 8000          # prompt + completion tokens per minute (PDF p.29 Groq row)
_DAY_S = 86400.0
_MIN_S = 60.0


class GroqQuota:
    """Rolling-window counters, per model: requests in the last 60 s and 24 h, tokens in the last 60 s.

    Tokens are only known after a response (response.usage), so a request is let through when the tokens
    already used this minute plus the caller's estimate of the next request fit under tpm. A restart forgets
    at most one minute of tokens; a real 429 from Groq still falls back to the backup model.
    """

    def __init__(self, path: Optional[Path] = None, rpm: int = RPM_LIMIT, rpd: int = RPD_LIMIT,
                 clock=time.time, tpm: int = TPM_LIMIT) -> None:
        self.path = Path(path) if path is not None else config.DATA_DIR / "groq_usage.json"
        self.rpm = rpm
        self.rpd = rpd
        self.tpm = tpm
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: dict[str, deque] = defaultdict(deque)
        self._tokens: dict[str, deque] = defaultdict(deque)     # (time, tokens) per response, last minute only
        self._dirty = 0
        self._load()

    # -- persistence
    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            now = self._clock()
            for model, stamps in raw.items():
                dq = deque(sorted(float(s) for s in stamps if now - float(s) < _DAY_S))
                if dq:
                    self._hits[model] = dq
        except FileNotFoundError:
            pass
        except Exception:
            log.warning("could not read %s; starting with empty usage counters", self.path.name)

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({m: list(d) for m, d in self._hits.items() if d}), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            log.warning("could not save %s", self.path.name)

    # -- counting
    def _prune(self, model: str, now: float) -> deque:
        dq = self._hits[model]
        while dq and now - dq[0] >= _DAY_S:
            dq.popleft()
        return dq

    def _prune_tokens(self, model: str, now: float) -> deque:
        dq = self._tokens[model]
        while dq and now - dq[0][0] >= _MIN_S:
            dq.popleft()
        return dq

    def usage(self, model: str) -> tuple[int, int]:
        """(requests in the last minute, requests in the last 24 h)."""
        with self._lock:
            now = self._clock()
            dq = self._prune(model, now)
            return sum(1 for t in dq if now - t < _MIN_S), len(dq)

    def tokens_used(self, model: str) -> int:
        """Prompt + completion tokens Groq reported for this model in the last minute."""
        with self._lock:
            return sum(n for _, n in self._prune_tokens(model, self._clock()))

    def tokens_ok(self, model: str, tokens: int = 0) -> bool:
        """True if a request of about `tokens` tokens (0 = unknown, any request) fits in this minute's budget."""
        return self.tokens_used(model) + max(1, int(tokens)) <= self.tpm

    def can_use_cloud(self, model: str, tokens: int = 0) -> bool:
        rpm, rpd = self.usage(model)
        return rpm < self.rpm and rpd < self.rpd and self.tokens_ok(model, tokens)

    def record_use(self, model: str) -> None:
        with self._lock:
            now = self._clock()
            self._prune(model, now).append(now)
            self._save()

    def record_tokens(self, model: str, tokens: int) -> None:
        """Count a response's tokens. 0 or junk (no usage field) counts nothing."""
        try:
            n = int(tokens)
        except (TypeError, ValueError, OverflowError):
            return
        if n <= 0:
            return
        with self._lock:
            now = self._clock()
            self._prune_tokens(model, now).append((now, n))


_quota: Optional[GroqQuota] = None
_quota_lock = threading.Lock()


def quota() -> GroqQuota:
    global _quota
    with _quota_lock:
        if _quota is None:
            _quota = GroqQuota()
        return _quota


def set_quota(q: Optional[GroqQuota]) -> None:
    """Swap the process-wide counter (tests)."""
    global _quota
    with _quota_lock:
        _quota = q


def can_use_cloud(model: str, tokens: int = 0) -> bool:
    """True if one more request to this Groq model (of about `tokens` tokens) stays inside 30 RPM, 1,000 RPD
    and 8K tokens per minute."""
    return quota().can_use_cloud(model, tokens)


def tokens_ok(model: str, tokens: int = 0) -> bool:
    """The 8K tokens/minute check alone (the agent loop asks it before every cloud round)."""
    return quota().tokens_ok(model, tokens)


def record_use(model: str) -> None:
    quota().record_use(model)


def record_tokens(model: str, tokens: int) -> None:
    quota().record_tokens(model, tokens)


# ------------------------------------------------------------------ resource log

_MAX_LOG_BYTES = 1_000_000
_proc: Optional[psutil.Process] = None


def _process() -> psutil.Process:
    global _proc
    if _proc is None:
        _proc = psutil.Process()
        _proc.cpu_percent(None)       # prime: the first reading is always 0
        psutil.cpu_percent(None)
    return _proc


def log_resources(path: Optional[Path] = None) -> str:
    """Append one line (RSS of this process, process CPU %, system CPU %, free RAM) and return it."""
    proc = _process()
    rss_mb = proc.memory_info().rss / 2**20
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} rss_mb={rss_mb:.0f} proc_cpu={proc.cpu_percent(None):.1f} "
        f"cpu={psutil.cpu_percent(None):.1f} free_ram_mb={psutil.virtual_memory().available / 2**20:.0f}"
    )
    target = Path(path) if path is not None else config.LOGS_DIR / "resources.log"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > _MAX_LOG_BYTES:
            os.replace(target, target.with_suffix(".log.1"))
        with open(target, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        log.warning("could not write %s", target.name)
    return line
