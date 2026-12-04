<p align="center">
  <img src="assets/hero-banner.svg" alt="Ethan CLI Kit — Offline Local-LLM Bridge + 96°C Thermal Guard for Gemini CLI" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Ethan-da-Tech-Wizard/ethan-cli-kit/actions/workflows/ci.yml"><img src="https://github.com/Ethan-da-Tech-Wizard/ethan-cli-kit/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Deps-Zero_Stdlib-2ea44f.svg" alt="Zero Dependencies" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/Mode-Offline--First-orange.svg" alt="Offline-First" /></a>
</p>

A small, local-first kit that puts a local GGUF model behind Google's open-source Gemini CLI, paired with a thermal/RAM guard so it runs on modest hardware without overheating or crashing the machine. Fork it, swap the model and tools, and make your own CLI.

## Why use this? (Plain English)

- **100% offline, $0 API fees** — Run Google's open-source Gemini CLI entirely on your own local model without cloud accounts or usage bills.
- **Zero cloud data leakage** — Everything stays on a loopback-only `127.0.0.1` bridge with telemetry explicitly disabled.
- **Built-in hardware safety** — An automatic thermal and RAM guard pauses generation before your laptop can overheat or run out of memory.

## 30-Second Quick Start

**Prerequisites:** [Gemini CLI](https://github.com/google-gemini/gemini-cli) (`npm i -g @google/gemini-cli`), `llama.cpp`'s `llama-server`, Python 3.10+, and a local `.gguf` model file.

```bash
# 1. Clone the repository
git clone https://github.com/Ethan-da-Tech-Wizard/ethan-cli-kit.git
cd ethan-cli-kit

# 2. Launch local model + bridge + thermal guard + Gemini CLI
KIT_MODEL=/path/to/your-model.gguf ./bin/ethan-kit

# 3. Run the offline test suite (no model required)
python3 -B -m unittest discover -s bridge -v
```

<p align="center">
  <img src="assets/terminal-demo.svg" alt="Ethan CLI Kit terminal demo showing local llama-server, broker bridge, thermal guard, and 19 passing unit tests" width="96%" />
</p>

**Owner kill switch:** Create an empty file named `STOP` in the repository root (`touch STOP`) and `bin/ethan-kit` will immediately refuse to start any background process.

## Architecture

Everything binds strictly to `127.0.0.1` with zero third-party Python packages and telemetry disabled (`GEMINI_TELEMETRY_ENABLED=false`).

```mermaid
flowchart TD
    U["User Terminal"] --> K["bin/ethan-kit<br/>(Launcher + STOP Kill Switch)"]
    K -->|starts & points CLI to :18195| G["Gemini CLI<br/>(GOOGLE_GEMINI_BASE_URL)"]
    G -->|Gemini v1beta REST / SSE| B["bridge/gemini_broker_bridge.py<br/>(127.0.0.1:18195)<br/>Protocol Translation + Tool Repair"]
    B -->|OpenAI /v1/chat/completions| L["llama-server (--jinja)<br/>(127.0.0.1:18190)<br/>Local GGUF Model"]
    K -->|starts --ensure| T["tools/thermal_guard.py<br/>(GPU/CPU/RAM Supervisor)"]
    T -->|SIGSTOP / SIGCONT| L
    T -->|JSONL audit log| D["data/thermal_guard.jsonl"]
```

### Components

- [`bin/ethan-kit`](bin/ethan-kit) — Bootstraps `llama-server` (`:18190`), `gemini_broker_bridge.py` (`:18195`), and `thermal_guard.py`, enforces the `STOP` kill switch, disables telemetry, and `exec`s `gemini`.
- [`bridge/gemini_broker_bridge.py`](bridge/gemini_broker_bridge.py) — Translates Gemini `generateContent`, `streamGenerateContent`, and `countTokens` requests to OpenAI `/v1/chat/completions`, including tool-call reassembly, text-call rescue, unambiguous argument repair, and loopback rate limiting.
- [`bridge/test_gemini_broker_bridge.py`](bridge/test_gemini_broker_bridge.py) — 19 stdlib-only unit and loopback HTTP integration tests covering translation, SSE streaming, disconnects, error passthrough, and token counting.
- [`tools/thermal_guard.py`](tools/thermal_guard.py) — Supervises `llama-server` and pauses (`SIGSTOP`) / resumes (`SIGCONT`) generation when GPU/CPU thermals or available RAM cross safety thresholds (respecting a 96°C GPU operational ceiling, pausing only at `>= 97°C`).

## Scope & Limitations

- **Hardware sizing:** Pick a GGUF model that fits your machine — an 8 GB+ GPU can run a ~20B mixture-of-experts model, while a CPU-only laptop should use a 1B–4B model (or pass `--mac-cpu` to the bridge to prune preambles and tools).
- **Tool-calling reliability:** Reliable multi-step tool calling depends heavily on the underlying model's size and `--jinja` chat template quality. Small models (1B–4B) often struggle with complex tool schemas despite the bridge's text-call rescue and argument-name repair.
- **Linux thermal supervision:** `tools/thermal_guard.py` relies on Linux `/proc/meminfo`, `pgrep`, `ss`, `nvidia-smi` (NVIDIA GPUs), and `lm-sensors` (`sensors`). Missing sensor tools degrade gracefully to `0` rather than crashing, so non-Linux or sensorless hosts still run without thermal pausing.
- **Single-user loopback design:** This kit intentionally binds only to `127.0.0.1` and uses a static local placeholder API key. It is not designed for multi-tenant or public-network exposure.

## Values

Everything is connected and worth caring for: people, plants and animals, rocks, oil and plastic, the periodic table and what is smaller, hardware and AI, the Earth, the universe, and the dimensions and patterns beneath them. Aim for less unnecessary suffering. Build things that are safe, honest, useful and kind, and do no harm.

## Contributing & Security

Forks are welcome and encouraged. Pull requests are reviewed by the maintainer and merged only if all tests pass (`python3 -B -m unittest discover -s bridge -v`). Report security problems privately (see [SECURITY.md](SECURITY.md)). Nothing here collects data; keep it that way.
