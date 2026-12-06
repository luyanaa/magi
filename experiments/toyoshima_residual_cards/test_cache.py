"""Permanent regressions for the composite fit-cache boundary.

The shared layer may reuse a pure P cell from the prior experiment only when the
cell is numerically identical: same job key, same source records in the same
order, same cell, same verified input identity and the same four fitting hashes.
These tests exercise that boundary with temporary directories, so no real cache
is read or written.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

from experiments.toyoshima_residual_cards import baseline


def _job(
    *,
    animals: tuple[str, ...] = ("a", "b", "c", "d"),
    cell: tuple[str, float, float] = ("P", 0.5, 0.25),
    identity: str = baseline.PURE_INPUT_IDENTITY,
    kind: str = "inner",
    anesthesia: str = "0",
) -> dict:
    job = {
        "kind": kind,
        "anesthesia": anesthesia,
        "pool_animals": list(animals),
        "source_records": [f"r{animal}" for animal in animals],
        "model": cell[0],
        "rho": float(cell[1]),
        "eta": float(cell[2]),
        "input_identity": identity,
        "code_identity": dict(baseline.PURE_CODE_IDENTITY),
    }
    job["key"] = baseline.old_data.job_key(job)
    return job


def _write_payload(
    root: Path,
    job: dict,
    *,
    schema: str = baseline.CompositeCache.LEGACY_SCHEMA,
    eta: float | None = None,
    source_records: list[str] | None = None,
    params: dict | None = None,
) -> Path:
    path = root / f"AN{job['anesthesia']}" / job["key"][:2] / f"{job['key']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": schema,
        "key": job["key"],
        "model": {"schema": "synthetic_params"} if params is None else params,
        "anesthesia": job["anesthesia"],
        "pool_animals": list(job["pool_animals"]),
        "source_records": list(source_records if source_records is not None
                               else job["source_records"]),
        "rho": job["rho"],
        "eta": job["eta"] if eta is None else eta,
        "input_identity": job["input_identity"],
        "code_identity": dict(job["code_identity"]),
        "status": "ok",
        "diagnostics": {},
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _listing(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(str(path.relative_to(root)) for path in root.rglob("*")
                  if path.is_file())


class NewRootCacheTest(unittest.TestCase):
    def test_store_then_load_roundtrip_is_create_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="residual_cards_new_") as tmp:
            root = Path(tmp) / "fits"
            cache = baseline.CompositeCache(
                root=root, legacy_root=Path(tmp) / "legacy")
            job = _job()
            payload = {"status": "ok", "model": {"theta": [1.0, 2.0]},
                       "diagnostics": {"starts": 8}}
            path = cache.store(job, payload)
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_text(encoding="utf-8"),
                             cache.store(job, payload).read_text(encoding="utf-8"))
            loaded = cache.load(job)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["schema"], baseline.CompositeCache.SCHEMA)
            self.assertEqual(loaded["model"], {"theta": [1.0, 2.0]})
            self.assertEqual(loaded["key"], job["key"])
            self.assertEqual(cache.stats["new"], 1)
            self.assertEqual(cache.stats["legacy"], 0)
            self.assertEqual(len(_listing(root)), 1)

    def test_missing_cell_is_a_miss_not_an_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="residual_cards_miss_") as tmp:
            cache = baseline.CompositeCache(
                root=Path(tmp) / "fits", legacy_root=Path(tmp) / "legacy")
            self.assertIsNone(cache.load(_job()))
            self.assertEqual(cache.stats["miss"], 1)


class LegacyReadTest(unittest.TestCase):
    def test_eligible_cell_is_reused_read_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="residual_cards_legacy_") as tmp:
            base = Path(tmp)
            legacy = base / "legacy"
            job = _job()
            _write_payload(legacy, job)
            before = _listing(legacy)
            cache = baseline.CompositeCache(root=base / "fits", legacy_root=legacy)
            self.assertTrue(cache.legacy_eligible(job))
            loaded = cache.load(job)
            self.assertEqual(loaded["status"], "ok")
            self.assertEqual(cache.stats["legacy"], 1)
            self.assertEqual(_listing(legacy), before)
            self.assertFalse((base / "fits").exists())

            cache.store(job, {"status": "ok", "model": {"theta": [3.0]},
                              "diagnostics": {}})
            self.assertEqual(_listing(legacy), before)
            self.assertEqual(len(_listing(base / "fits")), 1)
            second = baseline.CompositeCache(root=base / "fits", legacy_root=legacy)
            self.assertEqual(second.load(job)["model"], {"theta": [3.0]})
            self.assertEqual(second.stats["new"], 1)
            self.assertEqual(second.stats["legacy"], 0)

    def test_unpinned_identity_never_reads_the_prior_cache(self) -> None:
        with tempfile.TemporaryDirectory(prefix="residual_cards_unpinned_") as tmp:
            base = Path(tmp)
            legacy = base / "legacy"
            job = _job(identity="synthetic")
            _write_payload(legacy, job, schema=baseline.CompositeCache.LEGACY_SCHEMA)
            cache = baseline.CompositeCache(root=base / "fits", legacy_root=legacy)
            self.assertFalse(cache.legacy_eligible(job))
            self.assertIsNone(cache.load(job))
            self.assertEqual(cache.stats["miss"], 1)
            self.assertEqual(cache.stats["legacy"], 0)

    def test_legacy_root_is_never_written(self) -> None:
        with tempfile.TemporaryDirectory(prefix="residual_cards_refuse_") as tmp:
            base = Path(tmp)
            cache = baseline.CompositeCache(root=base / "legacy", legacy_root=base / "legacy")
            with self.assertRaises(baseline.BaselineError) as raised:
                cache.store(_job(), {"status": "ok", "model": {"theta": [0.0]},
                                     "diagnostics": {}})
            self.assertEqual(raised.exception.status, "legacy_write_refused")
            self.assertFalse((base / "legacy").exists())


class IdentityMismatchTest(unittest.TestCase):
    def _assert_rejected(self, writer) -> None:
        with tempfile.TemporaryDirectory(prefix="residual_cards_bad_") as tmp:
            base = Path(tmp)
            legacy = base / "legacy"
            job = _job()
            writer(legacy, job)
            cache = baseline.CompositeCache(root=base / "fits", legacy_root=legacy)
            with self.assertRaises(baseline.BaselineError) as raised:
                cache.load(job)
            self.assertEqual(raised.exception.status, "cache_identity_mismatch")

    def test_wrong_cell_is_rejected(self) -> None:
        self._assert_rejected(lambda root, job: _write_payload(root, job, eta=0.5))

    def test_reordered_source_records_are_rejected(self) -> None:
        self._assert_rejected(lambda root, job: _write_payload(
            root, job, source_records=list(reversed(job["source_records"]))))

    def test_wrong_fitting_code_identity_is_rejected(self) -> None:
        def writer(root: Path, job: dict) -> None:
            path = _write_payload(root, job)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["code_identity"] = dict(payload["code_identity"])
            payload["code_identity"]["density.py"] = "0" * 64
            path.write_text(json.dumps(payload), encoding="utf-8")
        self._assert_rejected(writer)


if __name__ == "__main__":
    unittest.main()
