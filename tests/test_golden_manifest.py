"""Проверки независимости эталона от проверяемой сборки."""

import json
import shutil
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.verify_golden import verify_bundle, verify_fixtures

ROOT = Path(__file__).resolve().parents[1]


class GoldenManifestTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.golden = self.root / "golden"
        shutil.copytree(ROOT / "golden", self.golden)
        shutil.copyfile(ROOT / "uv.lock", self.root / "uv.lock")
        self.manifest = json.loads((self.golden / "manifest.json").read_text())
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        model = b"test fixture, never unpickled"
        (self.artifacts / "model.joblib").write_bytes(model)
        self.manifest["model_sha256"] = sha256(model).hexdigest()
        self.write_manifest()
        self.info = {
            key: self.manifest[key]
            for key in (
                "model_version",
                "data_version",
                "code_version",
                "model_sha256",
                "uv_lock_sha256",
            )
        }
        self.write_info()

    def write_manifest(self):
        (self.golden / "manifest.json").write_text(json.dumps(self.manifest))

    def write_info(self):
        (self.artifacts / "build-info.json").write_text(json.dumps(self.info))

    def test_committed_fixtures(self):
        manifest = verify_fixtures(ROOT)
        self.assertEqual(manifest["count"], 20)
        self.assertEqual(manifest["abs_tol"], 1e-6)

    def test_training_and_runtime_locks_are_independent(self):
        self.info["uv_lock_sha256"] = "a" * 64
        self.manifest["uv_lock_sha256"] = self.info["uv_lock_sha256"]
        self.write_info()
        self.write_manifest()
        self.assertEqual(verify_bundle(self.root), self.manifest)
        self.manifest["runtime_lock_sha256"] = "b" * 64
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "uv.lock"):
            verify_bundle(self.root)

    def test_matching_bundle(self):
        self.assertEqual(verify_bundle(self.root), self.manifest)

    def test_replaced_model_even_with_matching_build_info(self):
        (self.artifacts / "model.joblib").write_bytes(b"replacement")
        self.info["model_sha256"] = sha256(b"replacement").hexdigest()
        self.write_info()
        with self.assertRaisesRegex(ValueError, "model"):
            verify_bundle(self.root)

    def test_metadata_mismatch(self):
        for key in self.info:
            with self.subTest(key=key):
                self.info[key] = "wrong"
                self.write_info()
                with self.assertRaisesRegex(ValueError, key):
                    verify_bundle(self.root)
                self.info[key] = self.manifest[key]

    def test_changed_files(self):
        for name in ("golden/inputs.jsonl", "golden/expected.jsonl", "uv.lock"):
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, path.name):
                    verify_bundle(self.root)
                path.write_bytes(original)

    def test_invalid_rows_even_when_checksum_matches(self):
        for kind, field, value in (
            ("inputs", "request_id", "golden-002"),
            ("expected", "request_id", "golden-002"),
            ("expected", "request_id", "unknown"),
            ("expected", "prediction", True),
            ("expected", "prediction", float("inf")),
            ("expected", "prediction", "100"),
            ("inputs", "zone_1_power", float("nan")),
            ("inputs", "zone_1_power", -1),
            ("inputs", "observed_at", "2017-01-01T10:01:00"),
            ("expected", None, None),
        ):
            with self.subTest(kind=kind, field=field, value=value):
                path = self.golden / f"{kind}.jsonl"
                lines = (ROOT / "golden" / path.name).read_text().splitlines()
                if field is None:
                    lines.pop()
                else:
                    lines[0] = json.dumps({**json.loads(lines[0]), field: value})
                path.write_text("\n".join(lines) + "\n")
                self.manifest[f"{kind}_sha256"] = sha256(path.read_bytes()).hexdigest()
                self.write_manifest()
                with self.assertRaises(ValueError):
                    verify_bundle(self.root)
                shutil.copyfile(ROOT / "golden" / path.name, path)
                self.manifest[f"{kind}_sha256"] = sha256(path.read_bytes()).hexdigest()

    def test_missing_artifact_is_not_success(self):
        (self.artifacts / "model.joblib").unlink()
        verify_fixtures(self.root)
        with self.assertRaises(FileNotFoundError):
            verify_bundle(self.root)

    def test_non_object_and_numeric_revision_are_invalid(self):
        self.manifest["code_version"] = 10**39
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "code_version"):
            verify_fixtures(self.root)
        (self.golden / "manifest.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "manifest.json"):
            verify_fixtures(self.root)

    def test_invalid_policy(self):
        for key, value in (("count", 19), ("count", 21), ("abs_tol", 1.0)):
            with self.subTest(key=key):
                previous = self.manifest[key]
                self.manifest[key] = value
                self.write_manifest()
                with self.assertRaises(ValueError):
                    verify_bundle(self.root)
                self.manifest[key] = previous
