#!/usr/bin/env python3
"""Thermal/RAM guard for the local model server (llama-server on :18190).

Freezes the server (SIGSTOP) when the machine runs hot or low on RAM and resumes it (SIGCONT)
once it has cooled, so heavy generation pauses instead of overheating or crashing the laptop.
Logs every pause/resume to data/thermal_guard.jsonl. Exits when the server is gone.

  ethan_thermal_guard.py --ensure   start one detached guard if none is running
  ethan_thermal_guard.py --status   print current readings
"""
import argparse, json, os, re, signal, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOG = REPO / "data" / "thermal_guard.jsonl"
PAUSE_GPU, RESUME_GPU = 82, 76
PAUSE_CPU, RESUME_CPU = 94, 84
MIN_RAM_GIB = 1.5


def server_pid():
    out = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        return int(out[0])
    except Exception:
        return 0


def cpu_temp():
    try:
        out = subprocess.run(["sensors"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"Package id 0:\s*\+?(\d+)", out)
        return int(m.group(1)) if m else 0
    except Exception:
        return 0


def ram_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576
    return 99.0


def log(event, **kw):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **kw}) + "\n")


def run():
    import fcntl
    lock = open("/tmp/ethan_thermal_guard.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return  # another guard already running
    paused = False
    hot_cpu_streak = 0
    pid = server_pid()

    def release(*_):
        """Never leave the model frozen: resume it whenever this guard stops for any reason."""
        p = server_pid()
        if p:
            try:
                os.kill(p, signal.SIGCONT)
            except OSError:
                pass
        sys.exit(0)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, release)
    if pid:
        os.kill(pid, signal.SIGCONT)  # a previous guard may have died mid-pause
    log("guard_start", pid=pid)
    while True:
        pid = server_pid()
        if pid is None:
            log("guard_exit", reason="server gone")
            return
        g, c, r = gpu_temp(), cpu_temp(), ram_gib()
        loading = subprocess.run(["ss", "-ltn", "sport = :18190"], capture_output=True, text=True).stdout.count("LISTEN") == 0
        # CPU turbo bursts spike for a second or two; only a sustained reading (3 samples ~6s) counts
        hot_cpu_streak = hot_cpu_streak + 1 if c >= PAUSE_CPU else 0
        hot = g >= PAUSE_GPU or hot_cpu_streak >= 3 or r < MIN_RAM_GIB
        cool = g <= RESUME_GPU and c <= RESUME_CPU and r >= MIN_RAM_GIB + 0.5
        if hot and not paused and not loading:
            os.kill(pid, signal.SIGSTOP); paused = True
            log("pause", gpu=g, cpu=c, ram_gib=round(r, 1))
        elif paused and cool:
            os.kill(pid, signal.SIGCONT); paused = False; hot_cpu_streak = 0
            log("resume", gpu=g, cpu=c, ram_gib=round(r, 1))
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensure", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        print(f"gpu={gpu_temp()}C cpu={cpu_temp()}C ram_free={ram_gib():.1f}GiB server_pid={server_pid()}")
    elif a.ensure:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve())], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    else:
        run()


if __name__ == "__main__":
    main()
