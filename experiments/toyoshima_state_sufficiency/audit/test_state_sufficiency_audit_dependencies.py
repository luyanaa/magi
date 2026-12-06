import hashlib
import tempfile
import unittest
from pathlib import Path

from experiments.toyoshima_state_sufficiency.audit.dependency_integrity import (
    DependencyExpectation,
    collect_declared_dependencies,
    verify_declared_dependencies,
)


class DependencyIntegrityTests(unittest.TestCase):
    def test_raw_hash_verification_and_missing_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = root / "metadata.json"
            payload.write_bytes(b'{"metadata":true}\n')
            wrong_payload = root / "mismatched.json"
            wrong_payload.write_bytes(b"actual bytes, wrong pin")
            expected = hashlib.sha256(payload.read_bytes()).hexdigest()
            report = verify_declared_dependencies(
                [
                    DependencyExpectation("metadata.json", expected, ("metadata",)),
                    DependencyExpectation("mismatched.json", "0" * 64, ("wrong-pin",)),
                    DependencyExpectation("absent.json", "1" * 64, ("missing",)),
                ],
                root,
            )
        self.assertFalse(report.passed)
        self.assertEqual(report.checked_files, 3)
        self.assertEqual(report.missing_files, ("absent.json",))
        self.assertEqual(report.mismatched_files, ("mismatched.json",))
        self.assertEqual(report.results[0].observed_sha256, expected)

    def test_conflicting_duplicate_pins_fail_closed(self):
        plan = {
            "dependencies": {
                "a": {"path": "same.json", "sha256": "a" * 64},
            },
            "records": [],
        }
        protocol = {
            "source_dependencies": [
                {"path": "same.json", "sha256": "b" * 64, "role": "same"},
            ],
            "canonical_artifacts": {},
        }
        with self.assertRaisesRegex(ValueError, "conflicting SHA-256"):
            collect_declared_dependencies(plan, protocol)

    def test_duplicate_consistent_pins_collapse_with_roles(self):
        digest = "a" * 64
        plan = {
            "dependencies": {
                "a": {"path": "./same.json", "sha256": digest},
            },
            "records": [],
        }
        protocol = {
            "source_dependencies": [
                {"path": "same.json", "sha256": digest, "role": "same"},
            ],
            "canonical_artifacts": {},
        }
        dependencies = collect_declared_dependencies(plan, protocol)
        self.assertEqual(len(dependencies), 1)
        self.assertEqual(dependencies[0].sha256, digest)
        self.assertEqual(len(dependencies[0].roles), 2)


if __name__ == "__main__":
    unittest.main()
