# SPDX-License-Identifier: Apache-2.0
"""Exercise network fallback selection offline. Do not connect or train."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import relay_paper_fleet as relay


class RelayTests(unittest.TestCase):
    def test_only_a_known_idle_queue_can_select_work(self):
        with tempfile.TemporaryDirectory() as folder:
            from paper_fleet import snapshot
            jobs = relay.plan("3090")
            report = snapshot(Path(folder), jobs)
            self.assertEqual(relay.eligible("3090", report), jobs[0])
            with self.assertRaises(ValueError):
                relay.eligible("3080", report)
            with self.assertRaises(ValueError):
                relay.eligible("3090", dict(report, next="foreign"))
            self.assertIsNone(relay.eligible("3090", dict(report, paused=True)))
            self.assertIsNone(relay.eligible("3090", dict(report, active={jobs[0].name: {}})))

    @patch("builtins.print")
    def test_watch_refreshes_before_request_and_backup_cannot_launch(self, _print):
        from paper_fleet import snapshot
        with tempfile.TemporaryDirectory() as directory, patch.object(
                relay.subprocess, "check_output") as ssh, patch.object(
                relay.subprocess, "run"), patch.object(relay, "refresh") as refresh:
            root = Path(directory)
            host = "3090"
            ssh.return_value = json.dumps(snapshot(root, relay.plan(host))).encode()
            relay.sync(root, host, "campaign", "backup")
            self.assertEqual(ssh.call_count, 1)
            refresh.assert_not_called()
            refresh.return_value = "verified.bundle"
            (root / "verified.bundle").write_bytes(b"relay payload")
            relay.sync(root, host, "campaign", "watch")
            refresh.assert_called_once_with(root, False)
            self.assertEqual(ssh.call_args.kwargs["input"], b"relay payload")
            cmd = ssh.call_args.args[0][-1]
            self.assertIn('worker.sh coom arrow s0 123456789 "$COOM_PYTHON"', cmd)
            self.assertLess(cmd.index("bundle verify"), cmd.index("worker.sh"))
