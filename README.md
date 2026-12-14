<div align="center">

<img src="assets/mascot/idle.gif" alt="Zynx desktop mascot" width="112">

# Zynx · AI Sidekick

**A Windows desktop assistant with voice, local AI, controlled automation, and optional Telegram access.**

Python 3.12 · Windows · PySide6 · Ollama · Groq

[Getting started](#getting-started) · [Architecture](#architecture) · [Configuration](#configuration) · [Security](#security-and-data-handling) · [Development](#development)

</div>

Zynx brings desktop controls, personal organization, document search, and browser workflows into a single assistant. Simple commands take a deterministic route; more complex requests can use a cloud planner or a local Ollama model. A shared safety layer checks tool calls before execution, regardless of whether a request comes from desktop chat, voice, Telegram, or a scheduled job.

This repository contains the application source, runtime UI assets, setup utilities, and automated tests. Models downloaded at runtime, credentials, user documents, databases, logs, and browser sessions are excluded.

## Capabilities

| Area | What it provides |
| --- | --- |
| Desktop experience | Draggable mascot, chat, tray controls, notifications, and a global pause hotkey |
| Voice | Wake-word detection, local faster-whisper transcription, and speech output with Windows SAPI, Piper, or Kokoro |
| AI routing | Rule-based commands, Groq cloud planning, and local Ollama handling for private workflows |
| Personal organization | Calendar, tasks, notes, reminders, focus sessions, and a morning brief |
| File memory | Optional local document indexing, filename and full-text search, semantic search, and grounded document questions |
| Desktop tools | Application launching, volume and brightness controls, clipboard history, file operations, and document utilities |
| Browser workflows | Microsoft Edge automation through Playwright using a separate browser profile |
| Optional integrations | Owner-restricted Telegram access, Gmail OAuth, and expiring file links through Tailscale |
| Operations | Audit records, crash logging, local backups, a single-instance lock, and optional Windows autostart |

## Architecture

```mermaid
flowchart TD
    subgraph Inputs[Request channels]
        Desktop[Desktop chat and mascot]
        Voice[Wake word and local speech recognition]
        Phone[Telegram owner channel]
        Jobs[Scheduler]
    end

    Desktop --> Core[Core task queue and context]
    Voice --> Core
    Phone --> Core
    Jobs --> Core
    Core --> Router[Intent router]
    Router --> Rules[Deterministic command path]
    Router --> Brain[AI planner and bounded tool loop]
    Brain <--> Cloud[Groq cloud backend]
    Brain <--> Local[Local Ollama backend]
    Rules --> Gate[Safety gate]
    Brain --> Gate
    Gate --> Checks[Identity, schema, paths, capabilities and rate limits]
    Checks --> Approval{Approval required?}
    Approval -->|Yes| Confirm[Desktop or Telegram confirmation]
    Confirm --> Execute[Registered tool execution]
    Approval -->|No| Execute
    Execute --> Tools[Desktop, files, calendar, mail and browser tools]
    Tools --> State[(Local SQLite, notes and document index)]
    Gate --> Audit[(Local audit log)]
    Execute --> Reply[Task result and channel delivery]
    Reply --> Desktop
    Reply --> Phone
    Reply --> TTS[Local speech output]
    Vault[Windows Credential Manager] -.-> Cloud
    Vault -.-> Phone
    Vault -.-> Tools
```

`main.py` owns startup and component lifecycles. `bus.py` carries task context and messages; `router.py` selects a command route and tool capabilities. `brain.py` manages backend selection and bounded planning. `safety.py` validates and authorizes execution against the registry in `tools/`; `audit.py` records decisions. The `filememory/` package extracts, indexes, and searches local documents. UI and integration components start independently so an unavailable optional component can be reported without taking down the entire application.

Private tasks use the local model path. Document contents and private memory are intended to remain local; cloud planning may still receive filenames, sizes, folders, and non-private request text. Optional outbound actions can disclose information after the applicable approval checks.

## Getting started

### Requirements

- Windows 10 or 11 and **64-bit Python 3.12**. The project currently targets Python `>=3.12,<3.13`.
- Git for cloning and publishing the repository.
- [Ollama](https://ollama.com/) for local AI features; model availability depends on your hardware.
- A microphone for voice input. Microsoft Edge is required for browser automation.
- Optional accounts: Groq for cloud planning, Telegram for phone access, Google for Gmail, and Tailscale for private file links.

### Installation

Open PowerShell in the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item config.example.yaml config.yaml
```

The application runs directly from source; `pip install .` is not its installation path. A fresh checkout can read the example configuration, but copy it before using setup utilities, which write your local settings.

For local AI, install Ollama, start its local service, and download the configured model:

```powershell
ollama pull llama3.2:3b
```

Set up optional cloud credentials in your own terminal:

```powershell
.\.venv\Scripts\python scripts\set_secrets.py
```

Press Enter to skip integrations you do not need. Keys and tokens are stored through `keyring` in Windows Credential Manager under the `zynx` service. Do not place credentials in YAML, source files, or committed environment files. Model names in the example are configurable; select models supported by your provider account.

### Run

```powershell
# Check component imports
.\.venv\Scripts\python main.py --check

# Desktop assistant: UI, microphone and available components
.\.venv\Scripts\python main.py

# Core loop with terminal chat and no Qt interface
.\.venv\Scripts\python main.py --headless
```

Try `volume 30`, `open my calendar`, `open my to-do list`, or `set a reminder in 10 minutes`. AI requests require a configured backend. The desktop app starts microphone listening and clipboard history when those components are available; close the app when you do not want it running.

To build the optional double-click launcher, run `.\scripts\build_launcher.ps1 -Desktop`. To opt into startup at Windows login, run `.\.venv\Scripts\python autostart.py --install`. Neither is required for normal use.

## Configuration

Edit **`config.yaml`**, which Git ignores. Commit reusable defaults only to **`config.example.yaml`**.

| Setting | Purpose and repository default |
| --- | --- |
| `owner_telegram_id` | `0`: Telegram is disabled until you pair your own account |
| `brain.cloud` / `brain.local` | Provider endpoints, model names, and backup model |
| `allowed_folders` | Folders available to file tools; review and narrow the example list |
| `share_folders` | Folders eligible for approved remote sharing |
| `filememory` | Disabled, with no roots; opt in and select explicit folders to index |
| `voice` | Pretrained `hey_jarvis` wake phrase, thresholds, and transcription settings |
| `tts` | Windows SAPI by default; no downloaded speech model required |
| `fileserver.public_url` | Empty until you configure your own Tailscale address |
| `memory.share_with_cloud` | `false`: private memory is kept out of cloud prompts by default |
| `guard`, `approvals`, `rate_limits` | Resource thresholds, approval expiry, and operation limits |
| `weather.default_city` | Empty; set a city before using weather features |

### Optional integrations

| Integration | Setup |
| --- | --- |
| Telegram | Create a bot with BotFather, store its token with `scripts\set_secrets.py`, then run `scripts\setup_telegram.py` to pair your account. Disable group access for your bot. |
| Gmail | Create a Google Cloud desktop OAuth client and enable the Gmail API. Run `scripts\setup_gmail.py` with your downloaded client JSON. Read access is separate from `--enable-send`; use `--status` or `--revoke` to inspect or remove access. |
| Tailscale file links | Install and sign into Tailscale on both devices, enable the needed tailnet HTTPS settings, then run `scripts\setup_tailscale.py`. Use `--status` to inspect or `--off` to remove the proxy. |
| Semantic search | Run `scripts\get_embedder.py`, then enable `filememory` and choose its roots. Without the embedding model, filename and text search remain available. |
| Piper speech | Run `scripts\get_voices.py --list`, download a selected voice, and set `tts.backend: piper`. Check the downloaded voice's model card for its license. |
| Kokoro speech | Provide compatible Kokoro model and voice files under `data/models/kokoro/` and select `tts.backend: kokoro`. Windows speech remains the fallback. |
| Personalized wake word | Use `scripts\record_wakeword.py` and `scripts\train_wakeword.py --personal`; recordings and training output stay in ignored runtime folders. |

Run these Python utilities with `.\.venv\Scripts\python`. Generated wake-word weights, downloaded models, and personal voice recordings are intentionally absent from this repository. Some speech components fetch public model files on first use. The default wake phrase is **"hey jarvis"**. To use **"hey zynx"**, train a custom model, set `voice.wakeword: hey_zynx` and `voice.wakeword_model` to its local path, and review the training data and model licenses before redistributing weights.

## Security and data handling

- **One execution gate:** tool calls pass through identity, schema, path, capability, task privacy, rate-limit, and approval checks. The model supplies tool arguments; the registry defines permissions.
- **Credential isolation:** Groq, Telegram, and Gmail secrets use Windows Credential Manager. Tools are not given a credential-reading interface.
- **Local private state:** `data/` contains databases, extracted document text, notes, recordings, model files, and the agent browser's session. `logs/` can contain operational details. Neither belongs in Git.
- **Intentional sharing:** sending email, sharing files, and other sensitive operations use the application's confirmation rules. Telegram conversations are not end-to-end encrypted.
- **Restricted file links:** the file server binds to loopback and is designed for Tailscale Serve, with expiring, single-use links. Do not expose it through a public tunnel.
- **Separate browser session:** Edge automation uses `data/browser_profile/`. Treat that folder as sensitive once you sign into a website.
- **Auditability:** `scripts\verify_audit.py` checks the local audit hash chain. This detects inconsistencies; it is not a substitute for protecting the computer and its backups.

Pause execution with **Ctrl+Alt+Shift+K**, the tray's **Pause bot** action, or Telegram **`/stop`**. Resume from the PC. The pause state is persisted; an already-running blocking tool thread may still finish after cancellation.

If a credential is exposed, pause and quit the app, revoke it with its provider, and store a replacement locally. Gmail access can be revoked with `scripts\setup_gmail.py --revoke`; private file serving can be disabled with `scripts\setup_tailscale.py --off`. Removing a secret from a new archive does not invalidate an old credential or remove it from an existing Git history.

Backups are written under `%LOCALAPPDATA%\Zynx\backups`. They contain private application data even though credentials and browser sessions are excluded. Use `scripts\restore_backup.py --to <empty-folder>` to restore into a separate location, and protect local storage with Windows device encryption where available.

## Repository layout

```text
.
├── .github/                 Windows CI and dependency update configuration
├── assets/                  Mascot, embedded calendar/tasks UI, fonts and mascot art
├── filememory/              Document extraction, indexing and search
├── launcher/                Source for the optional Windows launcher
├── scripts/                 Setup, model downloads, maintenance and verification
├── tests/                   Automated tests and synthetic fixtures
├── tools/                   Registered desktop and integration tools
├── config.example.yaml      Public defaults; copy to ignored config.yaml
├── main.py                  Application entry point
├── brain.py                 AI backends and planning loop
├── bus.py                   Task queue, context and message delivery
├── router.py                Intent routing and capability selection
├── safety.py                Tool authorization and approval gate
├── requirements.txt         Pinned application dependencies
├── requirements-dev.txt     Pinned development dependencies
└── README.md                Setup, design, operations and development guide
```

## Development

Install development dependencies and run the same lint and test gate used by CI:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\scripts\ci.ps1 -LikeCI

# Include a current vulnerability lookup for pinned dependencies
.\scripts\ci.ps1 -LikeCI -Audit
```

CI uses a clean Windows runner with read-only repository permissions. Live Edge and internet tests are skipped under `CI=true`; tests needing downloaded models or local hardware can also skip. `ZYNX_TEST_LIVE=1` enables live tests and should be used only in a suitable local environment. A passing offline suite does not validate real provider credentials, microphone quality, or every Windows integration.

To add a tool, define its schema, tier, privacy flags, and handler in `tools/`, expose only the required capability through the router, and test its authorization and approval behavior. Keep all execution paths behind `safety.execute()`.

The two tiny PDFs under `tests/fixtures/webctl/` are synthetic download fixtures required by browser tests. Architecture PDFs, planning documents, generated reports, local environments, logs, databases, and built executables are excluded. Security tests contain explicitly synthetic credentials to exercise redaction and validation.

Dependency updates are configured through Dependabot for Python and GitHub Actions. Review and test updates before merging; pinned versions alone do not guarantee the absence of vulnerabilities.

## Publishing

Create an empty GitHub repository, then run these commands inside this project folder, replacing the remote URL with your own:

```powershell
git init -b main
git add .
git diff --cached --stat
git diff --cached
# Inspect the staged files before committing.
git commit -m "Initial release"
git remote add origin https://github.com/YOUR-USERNAME/ai-sidekick.git
git push -u origin main
```

Use your own Git name and email. Local configuration, credentials, private runtime files, and environments are ignored. The distributed source copy has no Git history or contributor metadata. No project license has been selected; the owner should choose one before inviting reuse. Bundled Archivo and Martian Mono fonts retain their third-party license notices in `assets/almanac/fonts/`.

## Limitations

Zynx is a Windows-focused desktop application, with no verified Linux or macOS support. Private AI tasks depend on local model availability and resource guards; cloud-assisted tasks depend on provider connectivity and quotas. Voice accuracy varies with the microphone, environment, and speaker. Document indexing does not provide OCR for scanned images. Safety checks reduce risk but do not form a sandbox against malware running under your Windows account.
