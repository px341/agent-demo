"""Offline checks for the per-instance Mini budget and low-only SDK boundary."""
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.swebench.batch import run_task
from benchmarks.swebench.run_low import MAX_ATTEMPTS, MODEL, RUNS, LowRequests, reserve
from benchmarks.swebench.summarize import score_counts


class LowRunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name) / "runs"
        self.sdk = Mock()
        choice = SimpleNamespace(message=SimpleNamespace(tool_calls=[]), finish_reason="stop")
        self.request = Mock(return_value=SimpleNamespace(model=MODEL, choices=[choice], usage=None))
        self.client = LowRequests(self.sdk, "repo__project-1", self.runs, self.request)

    def test_slots_are_atomic_and_separate_per_instance(self):
        with ThreadPoolExecutor(4) as pool:
            slots = list(pool.map(lambda _: reserve(self.runs, "abc-1"), range(MAX_ATTEMPTS)))
        self.assertEqual(len(set(slots)), 30)
        with self.assertRaises(RuntimeError):
            reserve(self.runs, "abc-1")
        self.assertEqual(reserve(self.runs, "abc-2").name, "low-abc-2-01")
        with self.assertRaises(ValueError):
            reserve(self.runs, "../abc-1")

    def test_all_requests_including_summaries_use_one_slot(self):
        self.client.create(model=MODEL, reasoning_effort="low", tools=[{}])
        self.client.create(model=MODEL, reasoning_effort="low")
        self.assertEqual(len(list(self.runs.iterdir())), 1)
        rows = [json.loads(line) for line in (self.client.slot / "usage.jsonl").read_text().splitlines()]
        self.assertEqual([r["tools"] for r in rows], [True, False])
        self.assertEqual([r["reasoning_effort"] for r in rows], ["low", "low"])
        self.assertEqual(self.sdk.with_options.call_args.kwargs["max_retries"], 0)

    def test_missing_or_unapproved_settings_stop_before_any_request(self):
        for options in ({"model": MODEL}, {"model": MODEL, "reasoning_effort": "invalid"},
                        {"model": MODEL, "reasoning_effort": "low", "extra_body": {"model": "override"}},
                        {"model": "unapproved", "reasoning_effort": "low"}):
            with self.assertRaises(RuntimeError):
                self.client.create(**options)
        self.request.assert_not_called()
        self.assertFalse(self.runs.exists())

    def test_failure_keeps_slot_and_does_not_log_provider_error_text(self):
        self.request.side_effect = TimeoutError("sensitive detail")
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                self.client.create(model=MODEL, reasoning_effort="low")
        self.request.assert_called_once()
        self.assertEqual(len(list(self.runs.iterdir())), 1)
        self.assertNotIn("sensitive detail", (self.client.slot / "usage.jsonl").read_text())

    @patch("benchmarks.swebench.batch.subprocess.run")
    def test_batch_stops_after_official_pass_and_skips_on_restart(self, run):
        root = self.runs.parent
        key = "repo__project-1"

        def score(command, *, cwd, check):
            self.assertFalse(check)
            self.assertEqual(cwd, root / "runner")
            self.assertIn(key, command)
            slot = reserve(cwd / RUNS, key)
            ids = [key] if run.call_count == 2 else []
            (slot / f"{MODEL}.{slot.name}.json").write_text(json.dumps({"resolved_ids": ids}))
            return SimpleNamespace(returncode=0)

        run.side_effect = score
        for _ in range(2):
            self.assertTrue(run_task(root, root / "code", key, MAX_ATTEMPTS))
        self.assertEqual(run.call_count, 2)

    @patch("benchmarks.swebench.batch.subprocess.run")
    def test_batch_stops_on_infrastructure_error(self, run):
        run.return_value.returncode = 2
        root = self.runs.parent
        self.assertFalse(run_task(root, root / "code", "abc-1", MAX_ATTEMPTS))
        run.assert_called_once()

    def test_unscored_attempt_is_not_counted_as_passing_tests(self):
        result = {"resolved": False, "infra_failure_reason": "no_tests_collected"}
        self.assertEqual(score_counts(result), {
            "f2p": None, "p2p": None, "failure": "no_tests_collected",
        })

    def test_inconsistent_official_results_are_not_exported_as_success(self):
        result = {"resolved": False, "tests_status": {
            "FAIL_TO_PASS": {"success": ["target"], "failure": ["missed"]},
            "PASS_TO_PASS": {"success": ["regression"], "failure": []},
        }}
        self.assertEqual(score_counts(result), {"f2p": "1/2", "p2p": "1/1"})
        result["resolved"] = True
        with self.assertRaises(ValueError):
            score_counts(result)
