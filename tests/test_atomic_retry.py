"""元数据被临时锁定时必须重试，永久错误不能伪装成成功。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from fp_research.io import atomic_json, read


class AtomicRetryTests(unittest.TestCase):
    def test_transient_lock_retries_and_preserves_payload(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            import os

            original = os.replace
            calls = []

            def replace(a, b):
                calls.append((a, b))
                if len(calls) < 3:
                    raise PermissionError("temporary test lock")
                return original(a, b)

            with patch("fp_research.io.os.replace", side_effect=replace), patch(
                "fp_research.io.time.sleep"
            ):
                atomic_json(path, {"expected": 42})
            self.assertEqual(len(calls), 3)
            self.assertEqual(read(path), {"expected": 42})

    def test_permanent_lock_propagates_failure(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            with patch(
                "fp_research.io.os.replace", side_effect=PermissionError("persistent test lock")
            ) as call, patch("fp_research.io.time.sleep"):
                with self.assertRaises(PermissionError):
                    atomic_json(path, {"expected": 42})
            self.assertEqual(call.call_count, 6)
            self.assertFalse(path.exists())
