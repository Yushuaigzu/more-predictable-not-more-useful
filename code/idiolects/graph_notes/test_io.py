"""I/O fault injection for the resumable command. Uses isolated test files only."""
import errno
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from . import scorer as s
from .test_offline import FakeCharacterTokenizer, FakePromptClient, work


class FileRecovery(unittest.TestCase):
    def test_eio_reopens_after_first_committed_batch(self):
        with tempfile.TemporaryDirectory(dir=s.ROOT / "work", prefix="FAKE-io-") as tmp:
            target = Path(tmp) / "FAKE-io.jsonl"
            client, tok, schedule = FakePromptClient(), FakeCharacterTokenizer(), work()[:8]
            with patch.object(s.time, "sleep") as wait, patch.object(
                    s.os, "fsync", side_effect=[OSError(errno.EIO, "test fsync failure"), None]):
                self.assertEqual(s.run_resumable(s.run, client, tok, "M5", schedule, target), 4)
                wait.assert_called_once_with(5)
            self.assertEqual(len(client.prompts), 8)
            self.assertEqual(s.run(client, tok, "M5", schedule, target), 0)
            self.assertEqual(len(target.read_bytes().splitlines()), 8)

    def test_only_eio_is_retried_and_attempts_are_bounded(self):
        errors = [(OSError(errno.EIO, "test"), 3), (OSError(errno.ENOSPC, "test"), 1),
                  (BlockingIOError(errno.EAGAIN, "test"), 1), (ValueError("test"), 1)]
        for error, calls in errors:
            task = Mock(side_effect=error)
            with patch.object(s.time, "sleep"), self.assertRaises(type(error)):
                s.run_resumable(task)
            self.assertEqual(task.call_count, calls)
