#!/usr/bin/env python3
"""
Comprehensive automated test suite for NIR model versioning, classification, and training pipeline.
"""

import sys
import shutil
import hashlib
from pathlib import Path
import unittest
import torch
import io

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from version_utils import (
    get_code_dir,
    get_model_versions_dir,
    list_available_versions,
    get_latest_version,
    get_next_version,
    normalize_version,
    resolve_model_paths,
    load_model_and_meta,
    save_model_version,
    sync_root_alias,
)
from model_def import MultiHeadTextModel
import importlib
nc = importlib.import_module("nir-classification")
import run_experiment


class TestModelVersioning(unittest.TestCase):
    def test_available_versions(self):
        versions = list_available_versions(only_valid=True)
        self.assertIn(1, versions)
        self.assertIn(2, versions)

    def test_empty_directory_handling(self):
        """Tests that an incomplete/empty version dir does not break list_available_versions(only_valid=True)."""
        dummy_dir = get_model_versions_dir() / "v99"
        try:
            dummy_dir.mkdir(parents=True, exist_ok=True)
            # Empty folder should not be listed as valid
            self.assertNotIn(99, list_available_versions(only_valid=True))
            # But should be recognized by only_valid=False for next version reservation
            self.assertIn(99, list_available_versions(only_valid=False))
            self.assertEqual(get_next_version(), "v100")
        finally:
            if dummy_dir.exists():
                shutil.rmtree(dummy_dir)
        self.assertEqual(get_next_version(), "v3")

    def test_latest_and_next_version(self):
        latest = get_latest_version()
        self.assertEqual(latest, "v2")
        next_ver = get_next_version()
        self.assertEqual(next_ver, "v3")

    def test_normalize_version(self):
        self.assertEqual(normalize_version(None), "v2")
        self.assertEqual(normalize_version("latest"), "v2")
        self.assertEqual(normalize_version("default"), "v2")
        self.assertEqual(normalize_version(1), "v1")
        self.assertEqual(normalize_version("1"), "v1")
        self.assertEqual(normalize_version("v1"), "v1")
        self.assertEqual(normalize_version("V1"), "v1")
        self.assertEqual(normalize_version("version 1"), "v1")
        self.assertEqual(normalize_version("version 2"), "v2")
        self.assertEqual(normalize_version("v2/"), "v2")
        self.assertEqual(normalize_version("auto"), "v3")
        self.assertEqual(normalize_version("next"), "v3")
        # Path and legacy support
        self.assertEqual(normalize_version("model-versions/v2"), "v2")
        self.assertEqual(normalize_version("code/model-versions/v2"), "v2")
        self.assertEqual(normalize_version(Path("code/model-versions/v1")), "v1")
        self.assertEqual(normalize_version("code/model-versions/v1/npc_model.pt"), "v1")
        self.assertEqual(normalize_version("code/npc_model.pt"), "v2")
        self.assertEqual(normalize_version("npc_model.pt"), "v2")

    def test_load_default_and_explicit(self):
        m_def, meta_def, ver_def = load_model_and_meta(None, device="cpu")
        self.assertEqual(ver_def, "v2")
        self.assertEqual(len(meta_def["vocab"]), 46542)

        m_v1, meta_v1, ver_v1 = load_model_and_meta(1, device="cpu")
        self.assertEqual(ver_v1, "v1")
        self.assertEqual(len(meta_v1["vocab"]), 24556)

        m_v2, meta_v2, ver_v2 = load_model_and_meta(2, device="cpu")
        self.assertEqual(ver_v2, "v2")
        self.assertEqual(len(meta_v2["vocab"]), 46542)

        mpath, metapath, ver = resolve_model_paths(None)
        self.assertEqual(ver, "v2")
        self.assertEqual(mpath, get_model_versions_dir() / "v2" / "npc_model.pt")
        self.assertEqual(metapath, get_model_versions_dir() / "v2" / "npc_meta.pkl")

        # Resolve via path and legacy references
        m_p, meta_p, ver_p = resolve_model_paths("code/model-versions/v1")
        self.assertEqual(ver_p, "v1")
        self.assertEqual(m_p, get_model_versions_dir() / "v1" / "npc_model.pt")

        m_leg, meta_leg, ver_leg = resolve_model_paths("code/npc_model.pt")
        self.assertEqual(ver_leg, "v2")
        self.assertEqual(m_leg, get_model_versions_dir() / "v2" / "npc_model.pt")

    def test_weights_are_different(self):
        p1 = get_model_versions_dir() / "v1" / "npc_model.pt"
        p2 = get_model_versions_dir() / "v2" / "npc_model.pt"

        # Check MD5 hashes
        md5_1 = hashlib.md5(p1.read_bytes()).hexdigest()
        md5_2 = hashlib.md5(p2.read_bytes()).hexdigest()
        self.assertNotEqual(md5_1, md5_2)

        s1 = torch.load(p1, map_location="cpu", weights_only=True)
        s2 = torch.load(p2, map_location="cpu", weights_only=True)

        # Vocab shapes are different
        self.assertNotEqual(s1["embedding.weight"].shape, s2["embedding.weight"].shape)

        # LSTM weights are numerically different
        diff = (s1["lstm.weight_ih_l0"] - s2["lstm.weight_ih_l0"]).abs().max().item()
        self.assertGreater(diff, 0.1)

    def test_dynamic_next_version_and_deletion(self):
        """Tests that creating v3 increments next to v4, and deleting v3 returns next to v3."""
        v3_dir = get_model_versions_dir() / "v3"
        try:
            self.assertEqual(get_next_version(), "v3")

            # Simulate saving v3
            dummy_meta = {"vocab": {"<pad>": 0, "<unk>": 1}, "intent2id": {"other": 0}, "sent2id": {"neutral": 0}}
            dummy_state = {}
            ver, mpath, metapath = save_model_version(dummy_state, dummy_meta, version="v3", keep_root_alias=False)
            self.assertEqual(ver, "v3")
            self.assertTrue(mpath.exists())
            self.assertTrue(metapath.exists())
            self.assertFalse((get_code_dir() / "npc_model.pt").exists(), "Must not create root npc_model.pt")
            self.assertFalse((get_code_dir() / "npc_meta.pkl").exists(), "Must not create root npc_meta.pkl")

            # Now next version should be v4
            self.assertEqual(get_next_version(), "v4")
            self.assertIn(3, list_available_versions(only_valid=True))

        finally:
            if v3_dir.exists():
                shutil.rmtree(v3_dir)

        # After deleting v3, next version must roll back to v3
        self.assertEqual(get_next_version(), "v3")
        self.assertNotIn(3, list_available_versions(only_valid=True))

    def test_no_root_duplicate_artifacts(self):
        """Verifies that no root duplicate weights or metadata exist in code/."""
        root_model = get_code_dir() / "npc_model.pt"
        root_meta = get_code_dir() / "npc_meta.pkl"
        self.assertFalse(root_model.exists(), "Root npc_model.pt must not exist in code/")
        self.assertFalse(root_meta.exists(), "Root npc_meta.pkl must not exist in code/")

    def test_sync_root_alias_is_noop_and_never_creates_root_copies(self):
        """Verifies that sync_root_alias returns versioned paths without creating root files."""
        root_model = get_code_dir() / "npc_model.pt"
        root_meta = get_code_dir() / "npc_meta.pkl"

        # Calling sync_root_alias should NOT create any root duplicates
        m1, meta1 = sync_root_alias("v1")
        self.assertEqual(m1, get_model_versions_dir() / "v1" / "npc_model.pt")
        self.assertEqual(meta1, get_model_versions_dir() / "v1" / "npc_meta.pkl")
        self.assertFalse(root_model.exists())
        self.assertFalse(root_meta.exists())

        m2, meta2 = sync_root_alias()
        self.assertEqual(m2, get_model_versions_dir() / "v2" / "npc_model.pt")
        self.assertEqual(meta2, get_model_versions_dir() / "v2" / "npc_meta.pkl")
        self.assertFalse(root_model.exists())
        self.assertFalse(root_meta.exists())

    def test_invalid_version_error(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            load_model_and_meta("999", device="cpu")
        self.assertIn("Model version 'v999' not found", str(ctx.exception))

    def test_inference_prediction(self):
        model, meta, ver = load_model_and_meta(2, device="cpu")
        id2intent = {i: n for n, i in meta["intent2id"].items()}
        id2sent = {i: n for n, i in meta["sent2id"].items()}

        res = nc.predict_phrase(
            "Привет, путник!",
            model,
            meta["vocab"],
            id2intent,
            id2sent,
            device="cpu",
            top_k=3
        )
        self.assertEqual(res["intent"], "greeting")
        self.assertEqual(res["sentiment"], "friendly")
        self.assertGreater(res["intent_prob"], 0.8)

    def test_repl_interaction_and_switching(self):
        """Simulates interactive REPL with empty input, in-REPL version switch, phrase classification, and quit."""
        model, meta, ver = load_model_and_meta(2, device="cpu")
        inputs = iter(["", ":info", ":list", ":v 1", "Привет, путник!", "q"])
        import builtins
        orig_input = builtins.input
        builtins.input = lambda prompt="": next(inputs)
        try:
            # Capture output
            buf = io.StringIO()
            orig_stdout = sys.stdout
            sys.stdout = buf
            try:
                nc.run_interactive_repl(model, meta, ver, "cpu", top_k=3)
            finally:
                sys.stdout = orig_stdout
            out = buf.getvalue()
            self.assertIn("NIR Dialogue Classification - Interactive Testing Console", out)
            self.assertIn("Switched active model to version: v1", out)
            self.assertIn("Phrase: \"Привет, путник!\"", out)
            self.assertIn("Exiting.", out)
        finally:
            builtins.input = orig_input

    def test_cli_positional_arguments(self):
        """Tests CLI argument parsing with positional version, phrases, latest token, and run_experiment positional CSV."""
        import subprocess

        # 1. Test positional version + phrase in nir-classification.py:
        # e.g. python nir-classification.py 1 "Привет"
        cmd = [sys.executable, str(get_code_dir() / "nir-classification.py"), "1", "Привет, путник!"]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res.returncode, 0, f"Failed with: {res.stderr}")
        self.assertIn("Loaded model version: v1", res.stdout)
        self.assertIn("Intent    : greeting", res.stdout)

        # 2. Test positional version 2 + phrase:
        cmd2 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "v2", "Сколько стоит этот меч?"]
        res2 = subprocess.run(cmd2, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res2.returncode, 0, f"Failed with: {res2.stderr}")
        self.assertIn("Loaded model version: v2", res2.stdout)
        self.assertIn("Intent    : trade", res2.stdout)

        # 3. Test positional 'latest' enters REPL as latest rather than classifying the word 'latest':
        cmd3 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "latest"]
        res3 = subprocess.run(cmd3, input="q\n", capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res3.returncode, 0, f"Failed with: {res3.stderr}")
        self.assertIn("Active Version  : v2", res3.stdout)
        self.assertIn("Exiting.", res3.stdout)

        # 4. Test test.py with positional version
        cmd4 = [sys.executable, str(get_code_dir() / "test.py"), "1"]
        res4 = subprocess.run(cmd4, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res4.returncode, 0, f"Failed with: {res4.stderr}")
        self.assertIn("Successfully loaded version: v1", res4.stdout)

    def test_run_experiment_quick_training(self):
        """Runs run_experiment.py end-to-end on small subset, verifies v3 creation, deletes v3, verifies rollback."""
        v3_dir = get_model_versions_dir() / "v3"
        results_v3 = get_code_dir() / "versions" / "results_v3.json"
        try:
            self.assertEqual(get_next_version(), "v3")

            # Run 1 epoch on 50 samples with grid skipped
            res = run_experiment.main(
                version="auto",
                epochs=1,
                subset=60,
                skip_grid=True
            )
            self.assertEqual(res["version"], "v3")
            self.assertTrue((v3_dir / "npc_model.pt").exists())
            self.assertTrue((v3_dir / "npc_meta.pkl").exists())
            self.assertTrue(results_v3.exists())
            self.assertFalse((get_code_dir() / "npc_model.pt").exists(), "Training must not create root npc_model.pt")
            self.assertFalse((get_code_dir() / "npc_meta.pkl").exists(), "Training must not create root npc_meta.pkl")

            # Check that next version is now v4
            self.assertEqual(get_next_version(), "v4")

        finally:
            # Clean up v3 and results_v3 as the user described
            if v3_dir.exists():
                shutil.rmtree(v3_dir)
            if results_v3.exists():
                results_v3.unlink()
            self.assertFalse((get_code_dir() / "npc_model.pt").exists())
            self.assertFalse((get_code_dir() / "npc_meta.pkl").exists())

        # Rollback check
        self.assertEqual(get_next_version(), "v3")


if __name__ == "__main__":
    unittest.main()
