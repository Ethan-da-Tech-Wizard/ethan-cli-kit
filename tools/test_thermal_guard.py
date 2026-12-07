"""Offline telemetry and status tests; no hardware reads or process signals."""

import contextlib
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thermal_guard as guard


class TestServerPid(unittest.TestCase):
    def test_first_exact_process_match(self):
        with mock.patch.object(guard.subprocess, "run", return_value=mock.Mock(stdout="123\n456\n")) as run:
            self.assertEqual(guard.server_pid(), 123)
        run.assert_called_once_with(["pgrep", "-x", "llama-server"], capture_output=True, text=True)

    def test_no_matching_process(self):
        with mock.patch.object(guard.subprocess, "run", return_value=mock.Mock(stdout="", returncode=1)):
            self.assertIsNone(guard.server_pid())

    def test_missing_pgrep_propagates(self):
        with mock.patch.object(guard.subprocess, "run", side_effect=FileNotFoundError("pgrep")):
            with self.assertRaises(FileNotFoundError):
                guard.server_pid()

    def test_malformed_pid_propagates(self):
        with mock.patch.object(guard.subprocess, "run", return_value=mock.Mock(stdout="not-a-pid")):
            with self.assertRaises(ValueError):
                guard.server_pid()


class TestGpuTemperature(unittest.TestCase):
    def test_first_device_temperature_and_command(self):
        with mock.patch.object(guard.subprocess, "run", return_value=mock.Mock(stdout=" 65\n99\n")) as run:
            self.assertEqual(guard.gpu_temp(), 65)
        run.assert_called_once_with(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )

    def test_empty_or_malformed_readings_fall_back_to_zero(self):
        for output in ("", "\n", "N/A\n", "unknown\n"):
            with self.subTest(output=output):
                with mock.patch.object(guard.subprocess, "run", return_value=mock.Mock(stdout=output)):
                    self.assertEqual(guard.gpu_temp(), 0)

    def test_missing_tool_timeout_and_command_error_fall_back_to_zero(self):
        for error in (FileNotFoundError("nvidia-smi"), subprocess.TimeoutExpired("nvidia-smi", 5), OSError("driver unavailable")):
            with self.subTest(error=type(error).__name__):
                with mock.patch.object(guard.subprocess, "run", side_effect=error):
                    self.assertEqual(guard.gpu_temp(), 0)


class TestCpuTemperature(unittest.TestCase):
    def test_package_reading_ignores_other_sensors_and_truncates_fraction(self):
        output = "Core 0: +99.0°C\nPackage id 0: +72.5°C (high = +100.0°C)\n"
        with mock.patch.object(guard.subprocess, "run", return_value=mock.Mock(stdout=output)) as run:
            self.assertEqual(guard.cpu_temp(), 72)
        run.assert_called_once_with(["sensors"], capture_output=True, text=True, timeout=5)

    def test_package_reading_without_plus_sign(self):
        with mock.patch.object(guard.subprocess, "run", return_value=mock.Mock(stdout="Package id 0: 84.0°C\n")):
            self.assertEqual(guard.cpu_temp(), 84)

    def test_absent_or_malformed_package_falls_back_to_zero(self):
        for output in ("", "Core 0: +99.0°C\n", "Package id 0: N/A\n"):
            with self.subTest(output=output):
                with mock.patch.object(guard.subprocess, "run", return_value=mock.Mock(stdout=output)):
                    self.assertEqual(guard.cpu_temp(), 0)

    def test_missing_tool_timeout_and_command_error_fall_back_to_zero(self):
        for error in (FileNotFoundError("sensors"), subprocess.TimeoutExpired("sensors", 5), OSError("sensor unavailable")):
            with self.subTest(error=type(error).__name__):
                with mock.patch.object(guard.subprocess, "run", side_effect=error):
                    self.assertEqual(guard.cpu_temp(), 0)


class TestAvailableRam(unittest.TestCase):
    def test_memavailable_is_converted_from_kib_to_gib(self):
        contents = "MemTotal: 16777216 kB\nMemFree: 100 kB\nMemAvailable: 2621440 kB\n"
        with mock.patch("builtins.open", mock.mock_open(read_data=contents)) as opened:
            self.assertEqual(guard.ram_gib(), 2.5)
        opened.assert_called_once_with("/proc/meminfo", encoding="utf-8")

    def test_zero_available_ram_is_not_the_missing_field_fallback(self):
        with mock.patch("builtins.open", mock.mock_open(read_data="MemAvailable: 0 kB\n")):
            self.assertEqual(guard.ram_gib(), 0.0)

    def test_missing_field_falls_back_to_99_gib(self):
        with mock.patch("builtins.open", mock.mock_open(read_data="MemFree: 1024 kB\n")):
            self.assertEqual(guard.ram_gib(), 99.0)

    def test_unreadable_meminfo_propagates(self):
        with mock.patch("builtins.open", side_effect=FileNotFoundError("meminfo")):
            with self.assertRaises(FileNotFoundError):
                guard.ram_gib()

    def test_malformed_available_ram_propagates(self):
        with mock.patch("builtins.open", mock.mock_open(read_data="MemAvailable: unknown kB\n")):
            with self.assertRaises(ValueError):
                guard.ram_gib()


class TestStatus(unittest.TestCase):
    def test_status_formats_one_line_without_launching_or_signalling(self):
        for pid, expected in ((123, "123"), (None, "None")):
            with self.subTest(pid=pid):
                stdout = io.StringIO()
                with mock.patch.object(sys, "argv", ["thermal_guard.py", "--status"]), \
                        mock.patch.object(guard, "gpu_temp", return_value=65), \
                        mock.patch.object(guard, "cpu_temp", return_value=72), \
                        mock.patch.object(guard, "ram_gib", return_value=2.25), \
                        mock.patch.object(guard, "server_pid", return_value=pid), \
                        mock.patch.object(guard, "run") as supervise, \
                        mock.patch.object(guard.subprocess, "Popen") as launch, \
                        mock.patch.object(guard.os, "kill") as kill, \
                        contextlib.redirect_stdout(stdout):
                    guard.main()
                self.assertEqual(stdout.getvalue(), f"gpu=65C cpu=72C ram_free=2.2GiB server_pid={expected}\n")
                supervise.assert_not_called()
                launch.assert_not_called()
                kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
