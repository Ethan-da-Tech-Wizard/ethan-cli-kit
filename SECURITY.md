# Security Policy

## Supported Scope

`ethan-cli-kit` is designed for **local-only loopback (`127.0.0.1`)** execution with zero cloud telemetry:

| Component | Path | Security Model |
| :--- | :--- | :--- |
| Launcher | `bin/ethan-kit` | Loopback-only (`127.0.0.1`), local `STOP` kill switch, no auto-downloads |
| Protocol Bridge | `bridge/gemini_broker_bridge.py` | Loopback-only, token-bucket DoS rate limiter, 15 MiB payload cap, `X-Bridge-Admin-Token` guard on `/admin/switch_upstream` |
| Thermal Guard | `tools/thermal_guard.py` | Private `0600` `O_NOFOLLOW` lockfile (`$XDG_RUNTIME_DIR` or `data/`), safe `SIGCONT` cleanup on exit |
| Supply Chain | `MANIFEST.sha256` & `.github/workflows/ci.yml` | SHA-256 manifest verification and automated weekly GitHub Actions dependency updates |

Only the latest commit on the `main` branch is actively supported with security updates.

## Reporting a Vulnerability

Please report security vulnerabilities **privately** using this repository's GitHub Private Security Advisory feature (`Security` -> `Advisories` -> `Report a vulnerability`).

- **Do not** open public GitHub issues, discussions, or pull requests for undisclosed security vulnerabilities.
- Include a clear description of the issue, affected file(s), reproduction steps, and any suggested mitigation.
- You can expect an initial acknowledgment within 72 hours and coordinated disclosure once a fix is verified and merged.
