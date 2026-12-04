#!/usr/bin/env python3
# PROGRAM:       thermal_guard.py — Thermal and RAM supervisor for local llama-server inference.
# PROGRAMMER:    Ethan CLI Kit Contributors
# LAST MODIFIED: 2026-12-04
# PURPOSE:       Pauses (SIGSTOP) and resumes (SIGCONT) llama-server when GPU/CPU thermals or RAM cross safety limits.

"""Thermal and RAM guard for the local model server (llama-server on :18190).

Monitors GPU temperature, CPU package temperature, and available system RAM while
llama-server is running. When hardware crosses safety thresholds, the guard freezes
the inference process with SIGSTOP and resumes it with SIGCONT once readings return
to safe hysteresis bounds, preventing thermal shutdowns or OOM crashes on laptops.

All pause, resume, start, and exit transitions are recorded as newline-delimited
JSON in ``data/thermal_guard.jsonl``. The daemon exits automatically when the
target ``llama-server`` process terminates.

Usage:
    python3 tools/thermal_guard.py --ensure   # start one detached guard if none is running
    python3 tools/thermal_guard.py --status   # print current hardware telemetry readings
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

# Resolve repository root and telemetry log path relative to this script for portability.
REPO = Path(__file__).resolve().parent.parent
LOG = REPO / "data" / "thermal_guard.jsonl"

# Thermal and memory thresholds with hysteresis to avoid rapid pause/resume oscillation.
# GPU operational ceiling is 96 C: pause only when GPU exceeds 96 C (>= 97 C), resume at <= 90 C.
PAUSE_GPU, RESUME_GPU = 97, 90
# CPU package pause requires a sustained reading to ignore brief turbo-boost spikes.
PAUSE_CPU, RESUME_CPU = 94, 84
# Minimum available RAM (GiB) before pausing generation to prevent OOM-killer intervention.
MIN_RAM_GIB = 1.5


def server_pid():
    """Return the PID of the running ``llama-server`` process, if any.

    Args:
        None.

    Returns:
        int | None: The first matching ``llama-server`` process ID, or ``None`` if not running.
    """
    # Exact process-name matching (-x) avoids matching wrapper shells or log viewers.
    out = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def gpu_temp():
    """Query the current NVIDIA GPU temperature in degrees Celsius via ``nvidia-smi``.

    Args:
        None.

    Returns:
        int: GPU temperature in degrees Celsius, or ``0`` if no NVIDIA GPU or tool is available.
    """
    # Return 0 on CPU-only hosts or missing drivers so the guard degrades gracefully.
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip().splitlines()
        return int(out[0])
    except Exception:
        return 0


def cpu_temp():
    """Query the current CPU package temperature in degrees Celsius via ``lm-sensors``.

    Args:
        None.

    Returns:
        int: CPU package temperature in degrees Celsius, or ``0`` if sensors are unavailable.
    """
    # Parse the standard Intel/Linux "Package id 0" line; degrade to 0 if sensors is absent.
    try:
        out = subprocess.run(["sensors"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"Package id 0:\s*\+?(\d+)", out)
        return int(m.group(1)) if m else 0
    except Exception:
        return 0


def ram_gib():
    """Read available system memory in GiB from Linux ``/proc/meminfo``.

    Args:
        None.

    Returns:
        float: Available memory (``MemAvailable``) in GiB, or ``99.0`` if the field is absent.
    """
    # MemAvailable accounts for reclaimable page cache, giving a realistic OOM margin.
    with open("/proc/meminfo", encoding="utf-8") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    return 99.0


def log(event, **kw):
    """Append a structured UTC-timestamped event record to ``data/thermal_guard.jsonl``.

    Args:
        event (str): Short event identifier (e.g., ``guard_start``, ``pause``, ``resume``).
        **kw: Additional JSON-serializable metadata fields to include in the record.

    Returns:
        None.
    """
    # Create the data directory lazily so standalone invocations never fail on missing folders.
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **kw}) + "\n")


def lock_path():
    """Resolve a private, non-world-writable lockfile path for singleton guard enforcement.

    Prefers ``$XDG_RUNTIME_DIR/ethan_thermal_guard.lock`` when a per-user runtime
    directory exists, otherwise falls back to ``REPO / "data" / "thermal_guard.lock"``.

    Args:
        None.

    Returns:
        Path: Filesystem path for the thermal guard advisory lockfile.
    """
    # Prefer the user-private XDG runtime directory when available; otherwise use repo data/.
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime:
        runtime_dir = Path(xdg_runtime)
        if runtime_dir.is_dir():
            return runtime_dir / "ethan_thermal_guard.lock"
    lock_file = REPO / "data" / "thermal_guard.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    return lock_file


def run():
    """Run the single-instance thermal and RAM supervision loop until ``llama-server`` exits.

    Acquires a non-blocking exclusive flock so multiple ``--ensure`` calls never spawn
    duplicate supervisors. Installs signal handlers to guarantee ``llama-server`` is
    resumed (SIGCONT) if the guard itself is terminated while the model is paused.

    Args:
        None.

    Returns:
        None.
    """
    import fcntl

    # Enforce singleton execution via a private advisory flock opened with O_NOFOLLOW and 0600 mode.
    fd = os.open(lock_path(), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    lock = os.fdopen(fd, "r+", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        return  # another guard already running

    paused = False
    hot_cpu_streak = 0
    pid = server_pid()

    def release(*_):
        """Resume ``llama-server`` on guard shutdown so the model is never left frozen.

        Args:
            *_: Signal number and frame arguments supplied by Python's signal handler API.

        Returns:
            None. Exits the process with status code 0.
        """
        # Always send SIGCONT before exiting so a killed guard cannot strand the server in T-state.
        p = server_pid()
        if p:
            try:
                os.kill(p, signal.SIGCONT)
            except OSError:
                pass
        sys.exit(0)

    # Trap termination signals so cleanup runs even under systemd/shell shutdowns.
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, release)

    # Recover cleanly if a previous guard crashed while the server was SIGSTOPped.
    if pid:
        os.kill(pid, signal.SIGCONT)
    log("guard_start", pid=pid)

    # Poll hardware telemetry every 2 seconds until llama-server is no longer running.
    while True:
        pid = server_pid()
        if pid is None:
            log("guard_exit", reason="server gone")
            return

        g, c, r = gpu_temp(), cpu_temp(), ram_gib()
        # Avoid pausing while llama-server is still loading model weights before binding :18190.
        loading = subprocess.run(["ss", "-ltn", "sport = :18190"], capture_output=True, text=True).stdout.count("LISTEN") == 0

        # CPU turbo bursts spike briefly; require 3 consecutive hot samples (~6s) before pausing.
        hot_cpu_streak = hot_cpu_streak + 1 if c >= PAUSE_CPU else 0
        hot = g >= PAUSE_GPU or hot_cpu_streak >= 3 or r < MIN_RAM_GIB
        cool = g <= RESUME_GPU and c <= RESUME_CPU and r >= MIN_RAM_GIB + 0.5

        if hot and not paused and not loading:
            os.kill(pid, signal.SIGSTOP)
            paused = True
            log("pause", gpu=g, cpu=c, ram_gib=round(r, 1))
        elif paused and cool:
            os.kill(pid, signal.SIGCONT)
            paused = False
            hot_cpu_streak = 0
            log("resume", gpu=g, cpu=c, ram_gib=round(r, 1))

        time.sleep(2)


def main():
    """Parse CLI flags and dispatch status reporting, detached launch, or foreground supervision.

    Args:
        None. Reads arguments from ``sys.argv``.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description="Thermal and RAM supervisor for local llama-server.")
    ap.add_argument("--ensure", action="store_true", help="Start one detached guard if none is running.")
    ap.add_argument("--status", action="store_true", help="Print current GPU/CPU/RAM readings and exit.")
    a = ap.parse_args()

    if a.status:
        # Emit a compact single-line telemetry snapshot for shell scripts and operators.
        print(f"gpu={gpu_temp()}C cpu={cpu_temp()}C ram_free={ram_gib():.1f}GiB server_pid={server_pid()}")
    elif a.ensure:
        # Detach into a new session so the guard outlives the launcher shell cleanly.
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    else:
        run()


if __name__ == "__main__":
    main()
