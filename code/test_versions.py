#!/usr/bin/env python3
"""
Comprehensive automated test suite for NIR multilingual model versioning, classification, and training pipeline.
Verifies both Russian (RU) and English (EN) models across versions (v1, v2, auto/next),
interactive REPL switching (:v, :lang), CLI arguments, and unified experiment training.
"""

import sys
import shutil
import hashlib
from pathlib import Path
import unittest
import torch
import io
import json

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
    normalize_lang,
)
from model_def import MultiHeadTextModel
import importlib
nc = importlib.import_module("nir-classification")
import run_experiment


class TestModelVersioning(unittest.TestCase):
    def test_available_versions(self):
        # Default RU
        versions_ru = list_available_versions(only_valid=True, lang="ru")
        self.assertIn(1, versions_ru)
        self.assertIn(2, versions_ru)

        # EN
        versions_en = list_available_versions(only_valid=True, lang="en")
        self.assertIn(1, versions_en)
        self.assertIn(2, versions_en)

        # Any
        versions_any = list_available_versions(only_valid=True, lang=None)
        self.assertIn(1, versions_any)
        self.assertIn(2, versions_any)

    def test_empty_directory_handling(self):
        """Tests that an incomplete/empty version dir does not break list_available_versions(only_valid=True)."""
        dummy_dir = get_model_versions_dir() / "v99"
        try:
            dummy_dir.mkdir(parents=True, exist_ok=True)
            # Empty folder should not be listed as valid
            self.assertNotIn(99, list_available_versions(only_valid=True, lang="ru"))
            self.assertNotIn(99, list_available_versions(only_valid=True, lang="en"))
            # But should be recognized by only_valid=False for next version reservation
            self.assertIn(99, list_available_versions(only_valid=False))
            self.assertEqual(get_next_version(), "v100")
        finally:
            if dummy_dir.exists():
                shutil.rmtree(dummy_dir)
        self.assertEqual(get_next_version(), "v3")

    def test_latest_and_next_version(self):
        latest_ru = get_latest_version(lang="ru")
        self.assertEqual(latest_ru, "v2")
        latest_en = get_latest_version(lang="en")
        self.assertEqual(latest_en, "v2")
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

        # Path and file references
        self.assertEqual(normalize_version("model-versions/v2"), "v2")
        self.assertEqual(normalize_version("code/model-versions/v2"), "v2")
        self.assertEqual(normalize_version(Path("code/model-versions/v1")), "v1")
        self.assertEqual(normalize_version("code/model-versions/v1/nir_model_ru.pt"), "v1")
        self.assertEqual(normalize_version("code/model-versions/v1/nir_model_en.pt"), "v1")

    def test_load_default_and_explicit_ru_and_en(self):
        # Russian default
        m_def, meta_def, ver_def = load_model_and_meta(None, lang="ru", device="cpu")
        self.assertEqual(ver_def, "v2")
        self.assertEqual(len(meta_def["vocab"]), 22481)

        m_v1_ru, meta_v1_ru, ver_v1_ru = load_model_and_meta(1, lang="ru", device="cpu")
        self.assertEqual(ver_v1_ru, "v1")
        self.assertEqual(len(meta_v1_ru["vocab"]), 24556)

        m_v2_ru, meta_v2_ru, ver_v2_ru = load_model_and_meta(2, lang="ru", device="cpu")
        self.assertEqual(ver_v2_ru, "v2")
        self.assertEqual(len(meta_v2_ru["vocab"]), 22481)

        # English
        m_v1_en, meta_v1_en, ver_v1_en = load_model_and_meta(1, lang="en", device="cpu")
        self.assertEqual(ver_v1_en, "v1")
        self.assertEqual(len(meta_v1_en["vocab"]), 11137)

        m_v2_en, meta_v2_en, ver_v2_en = load_model_and_meta(2, lang="en", device="cpu")
        self.assertEqual(ver_v2_en, "v2")
        self.assertEqual(len(meta_v2_en["vocab"]), 10329)

        # Paths resolution
        mpath_ru, metapath_ru, ver_r = resolve_model_paths(None, lang="ru")
        self.assertEqual(ver_r, "v2")
        self.assertEqual(mpath_ru, get_model_versions_dir() / "v2" / "nir_model_ru.pt")
        self.assertEqual(metapath_ru, get_model_versions_dir() / "v2" / "nir_meta_ru.pkl")

        mpath_en, metapath_en, ver_e = resolve_model_paths(None, lang="en")
        self.assertEqual(ver_e, "v2")
        self.assertEqual(mpath_en, get_model_versions_dir() / "v2" / "nir_model_en.pt")
        self.assertEqual(metapath_en, get_model_versions_dir() / "v2" / "nir_meta_en.pkl")

    def test_normalize_lang(self):
        self.assertEqual(normalize_lang("ru"), "ru")
        self.assertEqual(normalize_lang("RU"), "ru")
        self.assertEqual(normalize_lang("russian"), "ru")
        self.assertEqual(normalize_lang("Russian"), "ru")
        self.assertEqual(normalize_lang("rus"), "ru")
        self.assertEqual(normalize_lang(None), "ru")
        self.assertEqual(normalize_lang(""), "ru")

        self.assertEqual(normalize_lang("en"), "en")
        self.assertEqual(normalize_lang("EN"), "en")
        self.assertEqual(normalize_lang("english"), "en")
        self.assertEqual(normalize_lang("English"), "en")
        self.assertEqual(normalize_lang("eng"), "en")

        with self.assertRaises(ValueError):
            normalize_lang("fr")
        with self.assertRaises(ValueError):
            normalize_lang("german")

    def test_load_with_full_language_names(self):
        """Verifies that full language names ('russian', 'english') work across version_utils."""
        m_ru, meta_ru, ver_ru = load_model_and_meta(2, lang="russian", device="cpu")
        self.assertEqual(ver_ru, "v2")
        self.assertEqual(len(meta_ru["vocab"]), 22481)

        m_en, meta_en, ver_en = load_model_and_meta(2, lang="english", device="cpu")
        self.assertEqual(ver_en, "v2")
        self.assertEqual(len(meta_en["vocab"]), 10329)

        p_ru, _, _ = resolve_model_paths("v2", lang="russian")
        self.assertTrue(p_ru.name.endswith("_ru.pt"))

        p_en, _, _ = resolve_model_paths("v2", lang="english")
        self.assertTrue(p_en.name.endswith("_en.pt"))

        self.assertIn(2, list_available_versions(only_valid=True, lang="russian"))
        self.assertIn(2, list_available_versions(only_valid=True, lang="english"))
        self.assertEqual(get_latest_version(lang="russian"), "v2")
        self.assertEqual(get_latest_version(lang="english"), "v2")

    def test_weights_are_different(self):
        # RU weights check
        p1_ru = get_model_versions_dir() / "v1" / "nir_model_ru.pt"
        p2_ru = get_model_versions_dir() / "v2" / "nir_model_ru.pt"
        self.assertNotEqual(hashlib.md5(p1_ru.read_bytes()).hexdigest(), hashlib.md5(p2_ru.read_bytes()).hexdigest())

        # EN weights check
        p1_en = get_model_versions_dir() / "v1" / "nir_model_en.pt"
        p2_en = get_model_versions_dir() / "v2" / "nir_model_en.pt"
        self.assertNotEqual(hashlib.md5(p1_en.read_bytes()).hexdigest(), hashlib.md5(p2_en.read_bytes()).hexdigest())

        s1_ru = torch.load(p1_ru, map_location="cpu", weights_only=True)
        s2_ru = torch.load(p2_ru, map_location="cpu", weights_only=True)
        self.assertNotEqual(s1_ru["embedding.weight"].shape, s2_ru["embedding.weight"].shape)

        s1_en = torch.load(p1_en, map_location="cpu", weights_only=True)
        s2_en = torch.load(p2_en, map_location="cpu", weights_only=True)
        self.assertNotEqual(s1_en["embedding.weight"].shape, s2_en["embedding.weight"].shape)

    def test_dynamic_next_version_and_deletion(self):
        """Tests that creating v3 increments next to v4, and deleting v3 returns next to v3."""
        v3_dir = get_model_versions_dir() / "v3"
        try:
            self.assertEqual(get_next_version(), "v3")

            dummy_meta = {"vocab": {"<pad>": 0, "<unk>": 1}, "intent2id": {"other": 0}, "sent2id": {"neutral": 0}}
            dummy_state = {}
            ver_ru, mpath_ru, metapath_ru = save_model_version(dummy_state, dummy_meta, version="v3", lang="ru")
            ver_en, mpath_en, metapath_en = save_model_version(dummy_state, dummy_meta, version="v3", lang="en")
            self.assertEqual(ver_ru, "v3")
            self.assertTrue(mpath_ru.exists())
            self.assertTrue(metapath_ru.exists())
            self.assertTrue(mpath_en.exists())
            self.assertTrue(metapath_en.exists())
            self.assertFalse((get_code_dir() / "nir_model_ru.pt").exists(), "Must not create root nir_model_ru.pt")
            self.assertFalse((get_code_dir() / "nir_model_en.pt").exists(), "Must not create root nir_model_en.pt")

            # Now next version should be v4
            self.assertEqual(get_next_version(), "v4")
            self.assertIn(3, list_available_versions(only_valid=True, lang="ru"))
            self.assertIn(3, list_available_versions(only_valid=True, lang="en"))

        finally:
            if v3_dir.exists():
                shutil.rmtree(v3_dir)

        # After deleting v3, next version must roll back to v3
        self.assertEqual(get_next_version(), "v3")
        self.assertNotIn(3, list_available_versions(only_valid=True, lang="ru"))

    def test_no_root_duplicate_artifacts(self):
        """Verifies that no root duplicate weights or metadata exist in code/."""
        for fname in ["nir_model_ru.pt", "nir_model_en.pt", "nir_meta_ru.pkl", "nir_meta_en.pkl", "npc_model.pt", "npc_meta.pkl"]:
            self.assertFalse((get_code_dir() / fname).exists(), f"Root {fname} must not exist in code/")

    def test_sync_root_alias_is_noop_and_never_creates_root_copies(self):
        """Verifies that sync_root_alias returns versioned paths without creating root files."""
        m1, meta1 = sync_root_alias("v1", lang="ru")
        self.assertEqual(m1, get_model_versions_dir() / "v1" / "nir_model_ru.pt")
        self.assertEqual(meta1, get_model_versions_dir() / "v1" / "nir_meta_ru.pkl")

        m2, meta2 = sync_root_alias("v2", lang="en")
        self.assertEqual(m2, get_model_versions_dir() / "v2" / "nir_model_en.pt")
        self.assertEqual(meta2, get_model_versions_dir() / "v2" / "nir_meta_en.pkl")

        for fname in ["nir_model_ru.pt", "nir_model_en.pt", "nir_meta_ru.pkl", "nir_meta_en.pkl"]:
            self.assertFalse((get_code_dir() / fname).exists())

    def test_invalid_version_error(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            load_model_and_meta("999", lang="ru", device="cpu")
        self.assertIn("Model version 'v999' for language 'ru' not found", str(ctx.exception))

    def test_inference_prediction_ru_and_en(self):
        # Russian inference
        m_ru, meta_ru, _ = load_model_and_meta(2, lang="ru", device="cpu")
        id2intent_ru = {i: n for n, i in meta_ru["intent2id"].items()}
        id2sent_ru = {i: n for n, i in meta_ru["sent2id"].items()}

        res_ru = nc.predict_phrase(
            "Привет, путник!",
            m_ru,
            meta_ru["vocab"],
            id2intent_ru,
            id2sent_ru,
            device="cpu",
            top_k=3,
        )
        self.assertEqual(res_ru["intent"], "greeting")
        self.assertEqual(res_ru["sentiment"], "friendly")
        self.assertGreater(res_ru["intent_prob"], 0.8)

        # English inference
        m_en, meta_en, _ = load_model_and_meta(2, lang="en", device="cpu")
        id2intent_en = {i: n for n, i in meta_en["intent2id"].items()}
        id2sent_en = {i: n for n, i in meta_en["sent2id"].items()}

        res_en = nc.predict_phrase(
            "Hello, traveler! How are you?",
            m_en,
            meta_en["vocab"],
            id2intent_en,
            id2sent_en,
            device="cpu",
            top_k=3,
        )
        self.assertEqual(res_en["intent"], "greeting")
        self.assertEqual(res_en["sentiment"], "friendly")
        self.assertGreater(res_en["intent_prob"], 0.8)

    def test_repl_interaction_and_switching(self):
        """Simulates interactive REPL with empty input, in-REPL version switch (:v 1, :v1), language switch (:lang, :len, :lru), and queries."""
        model, meta, ver = load_model_and_meta(2, lang="ru", device="cpu")
        inputs = iter(["", ":info", ":list", ":versions", ":v", ":l", ":v1", "Привет, путник!", ":len", "Hello traveler!", ":lru", ":v 2", "q"])
        import builtins
        orig_input = builtins.input
        builtins.input = lambda prompt="": next(inputs)
        try:
            buf = io.StringIO()
            orig_stdout = sys.stdout
            sys.stdout = buf
            try:
                nc.run_interactive_repl(model, meta, ver, "ru", "cpu", top_k=3)
            finally:
                sys.stdout = orig_stdout
            out = buf.getvalue()
            self.assertIn("NIR Dialogue Classification - Interactive Testing Console", out)
            self.assertIn("Active model version is 'v2' (RU)", out)
            self.assertIn("Active language is 'RU'", out)
            self.assertIn("Switched active model to version: v1", out)
            self.assertIn("Switched active language to: EN", out)
            self.assertIn("Switched active language to: RU", out)
            self.assertIn("Switched active model to version: v2", out)
            self.assertIn("Exiting.", out)
        finally:
            builtins.input = orig_input

    def test_cli_positional_arguments(self):
        """Tests CLI argument parsing with positional version, phrases, languages, and test.py."""
        import subprocess

        # 1. Russian positional version + phrase:
        cmd1 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "1", "Привет, путник!"]
        res1 = subprocess.run(cmd1, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res1.returncode, 0, f"Failed with: {res1.stderr}")
        self.assertIn("Loaded model version: v1 (RU)", res1.stdout)
        self.assertIn("Intent    : greeting", res1.stdout)

        # 2. English positional language + version + phrase:
        cmd2 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "en", "2", "How much does this sword cost?"]
        res2 = subprocess.run(cmd2, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res2.returncode, 0, f"Failed with: {res2.stderr}")
        self.assertIn("Loaded model version: v2 (EN)", res2.stdout)
        self.assertIn("Intent    : trade", res2.stdout)

        # 3. Positional version 2 + language en:
        cmd3 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "2", "en", "Hello traveler!"]
        res3 = subprocess.run(cmd3, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res3.returncode, 0, f"Failed with: {res3.stderr}")
        self.assertIn("Loaded model version: v2 (EN)", res3.stdout)
        self.assertIn("Intent    : greeting", res3.stdout)

        # 4. Positional full language name + version + phrase:
        cmd4 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "english", "2", "Hello traveler!"]
        res4 = subprocess.run(cmd4, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res4.returncode, 0, f"Failed with: {res4.stderr}")
        self.assertIn("Loaded model version: v2 (EN)", res4.stdout)
        self.assertIn("Intent    : greeting", res4.stdout)

        # 5. Positional version 1 + full language name russian:
        cmd5 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "1", "russian", "Привет, путник!"]
        res5 = subprocess.run(cmd5, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res5.returncode, 0, f"Failed with: {res5.stderr}")
        self.assertIn("Loaded model version: v1 (RU)", res5.stdout)
        self.assertIn("Intent    : greeting", res5.stdout)

        # 6. Flag -l en with positional version 2:
        cmd6 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "-l", "en", "2", "Hello!"]
        res6 = subprocess.run(cmd6, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res6.returncode, 0, f"Failed with: {res6.stderr}")
        self.assertIn("Loaded model version: v2 (EN)", res6.stdout)

        # 7. Positional 'latest' enters REPL as latest rather than classifying the word 'latest':
        cmd7 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "latest"]
        res7 = subprocess.run(cmd7, input="q\n", capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res7.returncode, 0, f"Failed with: {res7.stderr}")
        self.assertIn("Active Version  : v2", res7.stdout)
        self.assertIn("Active Language : RU", res7.stdout)
        self.assertIn("Exiting.", res7.stdout)

        # 8. Test test.py with positional version and language
        cmd8 = [sys.executable, str(get_code_dir() / "test.py"), "1"]
        res8 = subprocess.run(cmd8, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res8.returncode, 0, f"Failed with: {res8.stderr}")
        self.assertIn("Successfully loaded version: v1 (RU)", res8.stdout)

        cmd9 = [sys.executable, str(get_code_dir() / "test.py"), "english", "2"]
        res9 = subprocess.run(cmd9, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res9.returncode, 0, f"Failed with: {res9.stderr}")
        self.assertIn("Successfully loaded version: v2 (EN)", res9.stdout)

        cmd10 = [sys.executable, str(get_code_dir() / "test.py"), "russian", "1"]
        res10 = subprocess.run(cmd10, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res10.returncode, 0, f"Failed with: {res10.stderr}")
        self.assertIn("Successfully loaded version: v1 (RU)", res10.stdout)

    def test_edge_case_inputs(self):
        """Verifies prediction behavior on empty string, punctuation only, and numeric inputs."""
        model, meta, ver = load_model_and_meta(2, lang="en", device="cpu")
        id2intent = {i: n for n, i in meta["intent2id"].items()}
        id2sent = {i: n for n, i in meta["sent2id"].items()}

        for phrase in ["", "???", "!!! ... ???", "12345 67890"]:
            res = nc.predict_phrase(phrase, model, meta["vocab"], id2intent, id2sent, device="cpu", top_k=3)
            self.assertIn(res["intent"], meta["intent2id"])
            self.assertIn(res["sentiment"], meta["sent2id"])
            self.assertGreater(res["intent_prob"], 0.0)
            self.assertLessEqual(res["intent_prob"], 1.0)
            self.assertGreater(res["sentiment_prob"], 0.0)
            self.assertLessEqual(res["sentiment_prob"], 1.0)

    def test_run_experiment_quick_training(self):
        """Runs run_experiment.py end-to-end on small subset for RU and EN, verifies v3 creation, deletes v3, verifies rollback."""
        v3_dir = get_model_versions_dir() / "v3"
        results_v3 = get_code_dir() / "versions" / "results_v3.json"
        md_v3 = get_code_dir() / "versions" / "nir-classification-v3.md"
        try:
            self.assertEqual(get_next_version(), "v3")

            # Run 1 epoch on 60 samples with grid skipped for both languages
            res = run_experiment.main(
                version="auto",
                epochs=1,
                subset=60,
                skip_grid=True,
                lang="both",
            )
            self.assertEqual(res["version"], "v3")
            self.assertIn("ru", res)
            self.assertIn("en", res)
            self.assertTrue((v3_dir / "nir_model_ru.pt").exists())
            self.assertTrue((v3_dir / "nir_meta_ru.pkl").exists())
            self.assertTrue((v3_dir / "nir_model_en.pt").exists())
            self.assertTrue((v3_dir / "nir_meta_en.pkl").exists())
            self.assertTrue(results_v3.exists())
            self.assertTrue(md_v3.exists())

            # Verify JSON has both languages
            with open(results_v3, "r", encoding="utf-8") as f:
                saved_json = json.load(f)
            self.assertIn("ru", saved_json)
            self.assertIn("en", saved_json)
            self.assertEqual(saved_json["version"], "v3")

            self.assertFalse((get_code_dir() / "nir_model_ru.pt").exists())
            self.assertFalse((get_code_dir() / "nir_model_en.pt").exists())

            # Check that next version is now v4
            self.assertEqual(get_next_version(), "v4")

        finally:
            if v3_dir.exists():
                shutil.rmtree(v3_dir)
            if results_v3.exists():
                results_v3.unlink()
            if md_v3.exists():
                md_v3.unlink()

        # Rollback check
        self.assertEqual(get_next_version(), "v3")


if __name__ == "__main__":
    unittest.main()
