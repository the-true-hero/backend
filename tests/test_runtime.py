"""Environment settings and device sampling checks."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from truehero import telemetry
from truehero.settings import boolean, integer


class RuntimeTests(unittest.TestCase):
    def test_typed_settings_reject_invalid_values(self):
        with patch.dict(os.environ, {"PORT": "invalid", "FLAG": "maybe"}):
            with self.assertRaises(ValueError):
                integer("PORT", 1)
            with self.assertRaises(ValueError):
                boolean("FLAG")
        with patch.dict(os.environ, {"PORT": "0", "FLAG": "true"}):
            with self.assertRaises(ValueError):
                integer("PORT", 1, minimum=1)
            self.assertTrue(boolean("FLAG"))

    def test_device_sampling_cache_is_instance_local_and_expires_after_sampling(self):
        clock = [100.0]
        collector = telemetry.DeviceMetricsCollector(refresh_interval=2)

        def slow_gpus():
            clock[0] += 3
            return [], None

        with (
            patch.object(telemetry.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(telemetry.time, "sleep"),
            patch.object(collector, "_cpu_totals", return_value=(100, 30)),
            patch.object(collector, "_gpus", side_effect=slow_gpus) as sample,
        ):
            first = collector.collect()
            self.assertIs(collector.collect(), first)
            self.assertEqual(sample.call_count, 1)
            clock[0] = 105
            self.assertIsNot(collector.collect(), first)
        self.assertIsNone(telemetry.DeviceMetricsCollector()._snapshot)

    def test_gpu_metrics_parse_and_fallback(self):
        collector = telemetry.DeviceMetricsCollector()
        with patch.object(
            telemetry.subprocess,
            "run",
            return_value=SimpleNamespace(
                stdout="0, GPU, 35, 512, 4096, 55, N/A, GPU-test-uuid\n"
            ),
        ):
            gpus, error = collector._gpus()
            self.assertIsNone(error)
            self.assertEqual(gpus[0]["memory_used_bytes"], 512 * 1024**2)
            self.assertIsNone(gpus[0]["power_watts"])
            self.assertEqual(gpus[0]["uuid"], "GPU-test-uuid")
        with patch.object(
            telemetry.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")
        ):
            gpus, error = collector._gpus()
            self.assertEqual(gpus, [])
            self.assertIsNotNone(error)
