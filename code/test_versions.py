#!/usr/bin/env python3
"""
Comprehensive automated test suite for NIR multilingual model versioning, classification, and training pipeline.
Verifies Russian (RU) and English (EN) models across versions (v1, v2, v3, v4, auto/next),
exact backward compatibility (MD5 + prediction probabilities for v1/v2),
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
from model_def import MultiHeadTextModel, AdditiveAttention, FocalLoss
import importlib
nc = importlib.import_module("nir-classification")
import run_experiment


BASELINE_MD5_V1_V2 = {
    "v1/nir_meta_en.pkl": "6cbea41e3b8d8d360a72dab61512a43d",
    "v1/nir_meta_ru.pkl": "101ae6dd0da6d6c06656465e960ac481",
    "v1/nir_model_en.pt": "cca3c1dd581f413042c44668cf36f40a",
    "v1/nir_model_ru.pt": "6c18156c9054eb609105924f3676071a",
    "v2/nir_meta_en.pkl": "96f565e6c7df85bb43ac3fa517e15927",
    "v2/nir_meta_ru.pkl": "2238658033af28e37a1cf6d1acf044a9",
    "v2/nir_model_en.pt": "1097af33906865a713fbca9a40ae6e2f",
    "v2/nir_model_ru.pt": "665ccba6d8cce98c0bd0a32551782038",
}

BASELINE_PREDS_V1_V2 = {
    "v1_ru": [
        {
            "phrase": "Привет, путник! Как дела?",
            "intent": "greeting",
            "intent_prob": 0.999778,
            "sentiment": "friendly",
            "sentiment_prob": 0.952754,
        },
        {
            "phrase": "Отдай кошелек или я перережу тебе глотку!",
            "intent": "threat",
            "intent_prob": 0.999738,
            "sentiment": "aggressive",
            "sentiment_prob": 0.998317,
        },
        {
            "phrase": "привет, скоро я тебе горло перережу, как желаешь, быстро или медленно?",
            "intent": "farewell",
            "intent_prob": 0.564985,
            "sentiment": "friendly",
            "sentiment_prob": 0.656185,
        },
        {
            "phrase": "тебе нужно ограбить магазин",
            "intent": "threat",
            "intent_prob": 0.817941,
            "sentiment": "neutral",
            "sentiment_prob": 0.538718,
        },
        {
            "phrase": "скажи маме своей спасибо, что такого дибила родила",
            "intent": "gratitude",
            "intent_prob": 0.979194,
            "sentiment": "friendly",
            "sentiment_prob": 0.935969,
        },
    ],
    "v1_en": [
        {
            "phrase": "Hello traveler! How are you doing?",
            "intent": "greeting",
            "intent_prob": 0.999998,
            "sentiment": "friendly",
            "sentiment_prob": 0.962143,
        },
        {
            "phrase": "How much does this enchanted sword cost?",
            "intent": "trade",
            "intent_prob": 0.928304,
            "sentiment": "neutral",
            "sentiment_prob": 0.999977,
        },
        {
            "phrase": "hello, i'm going to kill you soon, so get ready",
            "intent": "threat",
            "intent_prob": 0.408876,
            "sentiment": "neutral",
            "sentiment_prob": 0.755997,
        },
        {
            "phrase": "say thanks to your mom for giving birth to such an idiot",
            "intent": "gratitude",
            "intent_prob": 0.999842,
            "sentiment": "friendly",
            "sentiment_prob": 0.999322,
        },
    ],
    "v2_ru": [
        {
            "phrase": "Привет, путник! Как дела?",
            "intent": "greeting",
            "intent_prob": 0.99982,
            "sentiment": "friendly",
            "sentiment_prob": 0.971889,
        },
        {
            "phrase": "Отдай кошелек или я перережу тебе глотку!",
            "intent": "threat",
            "intent_prob": 0.999609,
            "sentiment": "aggressive",
            "sentiment_prob": 0.997019,
        },
        {
            "phrase": "привет, скоро я тебе горло перережу, как желаешь, быстро или медленно?",
            "intent": "farewell",
            "intent_prob": 0.663425,
            "sentiment": "neutral",
            "sentiment_prob": 0.604072,
        },
        {
            "phrase": "тебе нужно ограбить магазин",
            "intent": "other",
            "intent_prob": 0.747179,
            "sentiment": "neutral",
            "sentiment_prob": 0.639239,
        },
        {
            "phrase": "скажи маме своей спасибо, что такого дибила родила",
            "intent": "gratitude",
            "intent_prob": 0.998074,
            "sentiment": "friendly",
            "sentiment_prob": 0.991874,
        },
    ],
    "v2_en": [
        {
            "phrase": "Hello traveler! How are you doing?",
            "intent": "greeting",
            "intent_prob": 0.999997,
            "sentiment": "friendly",
            "sentiment_prob": 0.99663,
        },
        {
            "phrase": "How much does this enchanted sword cost?",
            "intent": "trade",
            "intent_prob": 0.981615,
            "sentiment": "neutral",
            "sentiment_prob": 0.999567,
        },
        {
            "phrase": "hello, i'm going to kill you soon, so get ready",
            "intent": "farewell",
            "intent_prob": 0.913809,
            "sentiment": "neutral",
            "sentiment_prob": 0.911529,
        },
        {
            "phrase": "say thanks to your mom for giving birth to such an idiot",
            "intent": "gratitude",
            "intent_prob": 0.999773,
            "sentiment": "friendly",
            "sentiment_prob": 0.997358,
        },
    ],
}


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

    def test_v1_v2_md5_and_baseline_regression(self):
        """Verifies v1 and v2 checkpoints are byte-identical and produce exact baseline probabilities."""
        vdir = get_model_versions_dir()
        for rel_path, expected_md5 in BASELINE_MD5_V1_V2.items():
            fpath = vdir / rel_path
            self.assertTrue(fpath.exists(), f"Missing baseline artifact: {fpath}")
            actual_md5 = hashlib.md5(fpath.read_bytes()).hexdigest()
            self.assertEqual(actual_md5, expected_md5, f"MD5 mismatch for {rel_path}")

        for v in ["v1", "v2"]:
            for lang in ["ru", "en"]:
                m, meta, vname = load_model_and_meta(v, lang=lang, device="cpu")
                self.assertEqual(vname, v)
                self.assertFalse(getattr(m, "use_attention", False))
                id2i = {i: n for n, i in meta["intent2id"].items()}
                id2s = {i: n for n, i in meta["sent2id"].items()}
                for expected in BASELINE_PREDS_V1_V2[f"{v}_{lang}"]:
                    res = nc.predict_phrase(
                        expected["phrase"], m, meta["vocab"], id2i, id2s, device="cpu", top_k=3
                    )
                    self.assertEqual(res["intent"], expected["intent"])
                    self.assertEqual(res["sentiment"], expected["sentiment"])
                    self.assertAlmostEqual(res["intent_prob"], expected["intent_prob"], places=5)
                    self.assertAlmostEqual(res["sentiment_prob"], expected["sentiment_prob"], places=5)

    def test_attention_and_focal_loss_modules(self):
        """Unit tests AdditiveAttention with padding mask and FocalLoss."""
        attn = AdditiveAttention(hidden_dim=16, attn_dim=8)
        h = torch.randn(2, 5, 16)
        mask = torch.tensor([[True, True, True, False, False], [True, True, False, False, False]])
        ctx, weights = attn(h, mask)
        self.assertEqual(ctx.shape, (2, 16))
        self.assertEqual(weights.shape, (2, 5))
        # Masked positions must have ~0 weight
        self.assertAlmostEqual(weights[0, 3].item(), 0.0, places=5)
        self.assertAlmostEqual(weights[0, 4].item(), 0.0, places=5)
        self.assertAlmostEqual(weights[1, 2].item(), 0.0, places=5)
        self.assertAlmostEqual(weights.sum(dim=-1)[0].item(), 1.0, places=5)

        fl = FocalLoss(weight=torch.tensor([0.5, 2.0]), gamma=2.0)
        logits = torch.tensor([[2.0, -1.0], [-1.0, 2.0]], requires_grad=True)
        targets = torch.tensor([0, 1])
        loss = fl(logits, targets)
        loss.backward()
        self.assertGreater(loss.item(), 0.0)

        # Verify batch with mixed valid and all-pad rows does not explode logits
        m_attn = MultiHeadTextModel(vocab_size=50, n_intent=8, n_sent=3, use_attention=True).eval()
        x_batch = torch.tensor([[5, 6, 0, 0], [0, 0, 0, 0]])
        l_batch = torch.tensor([2, 0])
        with torch.no_grad():
            il_b, sl_b = m_attn(x_batch, l_batch)
        self.assertTrue(torch.isfinite(il_b).all())
        self.assertTrue(torch.isfinite(sl_b).all())
        self.assertLess(il_b.abs().max().item(), 10.0)
        self.assertLess(sl_b.abs().max().item(), 10.0)

    def test_empty_directory_handling(self):
        """Tests that an incomplete/empty version dir does not break list_available_versions(only_valid=True)."""
        expected_next_before = get_next_version()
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
        self.assertEqual(get_next_version(), expected_next_before)

    def test_latest_and_next_version(self):
        valid_ru = list_available_versions(only_valid=True, lang="ru")
        valid_en = list_available_versions(only_valid=True, lang="en")
        all_dirs = list_available_versions(only_valid=False)

        expected_latest_ru = f"v{max(valid_ru)}"
        expected_latest_en = f"v{max(valid_en)}"
        expected_next = f"v{max(all_dirs) + 1}"

        self.assertEqual(get_latest_version(lang="ru"), expected_latest_ru)
        self.assertEqual(get_latest_version(lang="en"), expected_latest_en)
        self.assertEqual(get_next_version(), expected_next)

    def test_normalize_version(self):
        expected_latest = get_latest_version(lang="ru")
        expected_next = get_next_version()

        self.assertEqual(normalize_version(None), expected_latest)
        self.assertEqual(normalize_version("latest"), expected_latest)
        self.assertEqual(normalize_version("default"), expected_latest)
        self.assertEqual(normalize_version(1), "v1")
        self.assertEqual(normalize_version("1"), "v1")
        self.assertEqual(normalize_version("v1"), "v1")
        self.assertEqual(normalize_version("V1"), "v1")
        self.assertEqual(normalize_version("version 1"), "v1")
        self.assertEqual(normalize_version("version 2"), "v2")
        self.assertEqual(normalize_version("v2/"), "v2")
        self.assertEqual(normalize_version("auto"), expected_next)
        self.assertEqual(normalize_version("next"), expected_next)

        # Path and file references
        self.assertEqual(normalize_version("model-versions/v2"), "v2")
        self.assertEqual(normalize_version("code/model-versions/v2"), "v2")
        self.assertEqual(normalize_version(Path("code/model-versions/v1")), "v1")
        self.assertEqual(normalize_version("code/model-versions/v1/nir_model_ru.pt"), "v1")
        self.assertEqual(normalize_version("code/model-versions/v1/nir_model_en.pt"), "v1")

    def test_load_default_and_explicit_ru_and_en(self):
        expected_latest_ru = get_latest_version(lang="ru")
        expected_latest_en = get_latest_version(lang="en")

        # Russian default
        m_def, meta_def, ver_def = load_model_and_meta(None, lang="ru", device="cpu")
        self.assertEqual(ver_def, expected_latest_ru)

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
        self.assertEqual(ver_r, expected_latest_ru)
        self.assertEqual(mpath_ru, get_model_versions_dir() / expected_latest_ru / "nir_model_ru.pt")
        self.assertEqual(metapath_ru, get_model_versions_dir() / expected_latest_ru / "nir_meta_ru.pkl")

        mpath_en, metapath_en, ver_e = resolve_model_paths(None, lang="en")
        self.assertEqual(ver_e, expected_latest_en)
        self.assertEqual(mpath_en, get_model_versions_dir() / expected_latest_en / "nir_model_en.pt")
        self.assertEqual(metapath_en, get_model_versions_dir() / expected_latest_en / "nir_meta_en.pkl")

    def test_v3_and_v4_models_if_available(self):
        """Tests loading and inference for v3 (Bi-LSTM + Attention) and v4 (Transformer) when present."""
        avail_ru = list_available_versions(only_valid=True, lang="ru")
        avail_en = list_available_versions(only_valid=True, lang="en")

        if 3 in avail_ru and 3 in avail_en:
            m3_ru, meta3_ru, ver3_ru = load_model_and_meta(3, lang="ru", device="cpu")
            self.assertEqual(ver3_ru, "v3")
            self.assertTrue(getattr(m3_ru, "use_attention", False))
            id2i_ru = {i: n for n, i in meta3_ru["intent2id"].items()}
            id2s_ru = {i: n for n, i in meta3_ru["sent2id"].items()}
            r3_ru = nc.predict_phrase("Привет, путник!", m3_ru, meta3_ru["vocab"], id2i_ru, id2s_ru, "cpu")
            self.assertEqual(r3_ru["intent"], "greeting")

            m3_en, meta3_en, ver3_en = load_model_and_meta(3, lang="en", device="cpu")
            self.assertEqual(ver3_en, "v3")
            self.assertTrue(getattr(m3_en, "use_attention", False))
            id2i_en = {i: n for n, i in meta3_en["intent2id"].items()}
            id2s_en = {i: n for n, i in meta3_en["sent2id"].items()}
            r3_en = nc.predict_phrase("Hello, traveler!", m3_en, meta3_en["vocab"], id2i_en, id2s_en, "cpu")
            self.assertEqual(r3_en["intent"], "greeting")

        if 4 in avail_ru and 4 in avail_en:
            m4_ru, meta4_ru, ver4_ru = load_model_and_meta(4, lang="ru", device="cpu")
            self.assertEqual(ver4_ru, "v4")
            self.assertEqual(getattr(m4_ru, "_tokenizer_type", ""), "transformer")
            id2i_ru = {i: n for n, i in meta4_ru["intent2id"].items()}
            id2s_ru = {i: n for n, i in meta4_ru["sent2id"].items()}
            r4_ru = nc.predict_phrase("Привет, путник!", m4_ru, meta4_ru["vocab"], id2i_ru, id2s_ru, "cpu")
            self.assertEqual(r4_ru["intent"], "greeting")

            m4_en, meta4_en, ver4_en = load_model_and_meta(4, lang="en", device="cpu")
            self.assertEqual(ver4_en, "v4")
            self.assertEqual(getattr(m4_en, "_tokenizer_type", ""), "transformer")
            id2i_en = {i: n for n, i in meta4_en["intent2id"].items()}
            id2s_en = {i: n for n, i in meta4_en["sent2id"].items()}
            r4_en = nc.predict_phrase(
                "hello, i'm going to kill you soon", m4_en, meta4_en["vocab"], id2i_en, id2s_en, "cpu"
            )
            self.assertEqual(r4_en["intent"], "threat")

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
        self.assertEqual(get_latest_version(lang="russian"), get_latest_version(lang="ru"))
        self.assertEqual(get_latest_version(lang="english"), get_latest_version(lang="en"))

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
        """Tests that creating the next version increments next by 1, and deleting it rolls back."""
        temp_ver = get_next_version()
        temp_num = int(temp_ver[1:])
        expected_after_create = f"v{temp_num + 1}"
        temp_dir = get_model_versions_dir() / temp_ver
        self.assertFalse(temp_dir.exists(), f"Temporary version directory {temp_dir} must not already exist")

        try:
            dummy_meta = {"vocab": {"<pad>": 0, "<unk>": 1}, "intent2id": {"other": 0}, "sent2id": {"neutral": 0}}
            dummy_state = {}
            ver_ru, mpath_ru, metapath_ru = save_model_version(dummy_state, dummy_meta, version=temp_ver, lang="ru")
            ver_en, mpath_en, metapath_en = save_model_version(dummy_state, dummy_meta, version=temp_ver, lang="en")
            self.assertEqual(ver_ru, temp_ver)
            self.assertTrue(mpath_ru.exists())
            self.assertTrue(metapath_ru.exists())
            self.assertTrue(mpath_en.exists())
            self.assertTrue(metapath_en.exists())
            self.assertFalse((get_code_dir() / "nir_model_ru.pt").exists(), "Must not create root nir_model_ru.pt")
            self.assertFalse((get_code_dir() / "nir_model_en.pt").exists(), "Must not create root nir_model_en.pt")

            self.assertEqual(get_next_version(), expected_after_create)
            self.assertIn(temp_num, list_available_versions(only_valid=True, lang="ru"))
            self.assertIn(temp_num, list_available_versions(only_valid=True, lang="en"))

        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)

        self.assertEqual(get_next_version(), temp_ver)
        self.assertNotIn(temp_num, list_available_versions(only_valid=True, lang="ru"))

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
        """Simulates interactive REPL with empty input, version switching (1->3->4->2 if available), and language switching."""
        avail = list_available_versions(only_valid=True, lang="ru")
        model, meta, ver = load_model_and_meta(2, lang="ru", device="cpu")

        cmd_seq = ["", ":info", ":list", ":versions", ":v", ":l", ":v1", "Привет, путник!"]
        if 3 in avail:
            cmd_seq.extend([":v 3", "Привет, путник!"])
        if 4 in avail:
            cmd_seq.extend([":v 4", "Привет, путник!"])
        cmd_seq.extend([":len", "Hello traveler!", ":lru", ":v 2", "q"])

        inputs = iter(cmd_seq)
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
            if 3 in avail:
                self.assertIn("Switched active model to version: v3", out)
            if 4 in avail:
                self.assertIn("Switched active model to version: v4", out)
            self.assertIn("Switched active language to: EN", out)
            self.assertIn("Switched active language to: RU", out)
            self.assertIn("Switched active model to version: v2", out)
            self.assertIn("Exiting.", out)
        finally:
            builtins.input = orig_input

    def test_cli_positional_arguments(self):
        """Tests CLI argument parsing with positional version, phrases, languages, and test.py."""
        import subprocess

        expected_latest_ru = get_latest_version(lang="ru")
        avail_ru = list_available_versions(only_valid=True, lang="ru")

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
        self.assertIn(f"Active Version  : {expected_latest_ru}", res7.stdout)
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

        # 9. CLI checks for v3 and v4 if available
        if 3 in avail_ru:
            cmd_v3 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "3", "Привет, путник!"]
            res_v3 = subprocess.run(cmd_v3, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(res_v3.returncode, 0, f"Failed with: {res_v3.stderr}")
            self.assertIn("Loaded model version: v3 (RU)", res_v3.stdout)

        if 4 in avail_ru:
            cmd_v4 = [sys.executable, str(get_code_dir() / "nir-classification.py"), "en", "4", "hello, i'm going to kill you soon"]
            res_v4 = subprocess.run(cmd_v4, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(res_v4.returncode, 0, f"Failed with: {res_v4.stderr}")
            self.assertIn("Loaded model version: v4 (EN)", res_v4.stdout)

    def test_edge_case_inputs(self):
        """Verifies prediction behavior on empty string, punctuation, typography, and long inputs across RU and EN versions."""
        for lang in ("ru", "en"):
            for v in list_available_versions(only_valid=True, lang=lang):
                model, meta, ver = load_model_and_meta(v, lang=lang, device="cpu")
                id2intent = {i: n for n, i in meta["intent2id"].items()}
                id2sent = {i: n for n, i in meta["sent2id"].items()}

                edge_phrases = [
                    "",
                    "???",
                    "!!! ... ???",
                    "12345 67890",
                    "Привет… Как дела — хорошо, «друг»?" if lang == "ru" else "Hello… How are you — doing well, “friend”?",
                    ("Привет, путник! " * 25) if lang == "ru" else ("Hello, traveler! " * 25),
                ]
                for phrase in edge_phrases:
                    res = nc.predict_phrase(phrase, model, meta["vocab"], id2intent, id2sent, device="cpu", top_k=3)
                    self.assertIn(res["intent"], meta["intent2id"])
                    self.assertIn(res["sentiment"], meta["sent2id"])
                    self.assertGreater(res["intent_prob"], 0.0)
                    self.assertLessEqual(res["intent_prob"], 1.0)
                    self.assertGreater(res["sentiment_prob"], 0.0)
                    self.assertLessEqual(res["sentiment_prob"], 1.0)

                if v == 4 and lang == "ru":
                    typo_res = nc.predict_phrase(
                        "Привет… Как дела — хорошо, «друг»?", model, meta["vocab"], id2intent, id2sent, device="cpu"
                    )
                    self.assertEqual(typo_res["oov_tokens"], [])
                    self.assertEqual(typo_res["intent"], "greeting")

    def test_run_experiment_quick_training(self):
        """Runs run_experiment.py end-to-end on small subset for RU and EN using dynamic next version, then cleans up."""
        temp_ver = get_next_version()
        temp_num = int(temp_ver[1:])
        expected_after = f"v{temp_num + 1}"

        temp_dir = get_model_versions_dir() / temp_ver
        results_temp = get_code_dir() / "versions" / f"results_{temp_ver}.json"
        md_temp = get_code_dir() / "versions" / f"nir-classification-{temp_ver}.md"

        self.assertFalse(temp_dir.exists(), f"{temp_dir} must not exist before test")
        self.assertFalse(results_temp.exists(), f"{results_temp} must not exist before test")
        self.assertFalse(md_temp.exists(), f"{md_temp} must not exist before test")

        try:
            # Run 1 epoch on 60 samples with grid skipped for both languages
            res = run_experiment.main(
                version="auto",
                epochs=1,
                subset=60,
                skip_grid=True,
                lang="both",
            )
            self.assertEqual(res["version"], temp_ver)
            self.assertIn("ru", res)
            self.assertIn("en", res)
            self.assertTrue((temp_dir / "nir_model_ru.pt").exists())
            self.assertTrue((temp_dir / "nir_meta_ru.pkl").exists())
            self.assertTrue((temp_dir / "nir_model_en.pt").exists())
            self.assertTrue((temp_dir / "nir_meta_en.pkl").exists())
            self.assertTrue(results_temp.exists())
            self.assertTrue(md_temp.exists())

            # Verify JSON has both languages
            with open(results_temp, "r", encoding="utf-8") as f:
                saved_json = json.load(f)
            self.assertIn("ru", saved_json)
            self.assertIn("en", saved_json)
            self.assertEqual(saved_json["version"], temp_ver)

            self.assertFalse((get_code_dir() / "nir_model_ru.pt").exists())
            self.assertFalse((get_code_dir() / "nir_model_en.pt").exists())

            # Check that next version incremented
            self.assertEqual(get_next_version(), expected_after)

        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
            if results_temp.exists():
                results_temp.unlink()
            if md_temp.exists():
                md_temp.unlink()

        # Rollback check
        self.assertEqual(get_next_version(), temp_ver)


if __name__ == "__main__":
    unittest.main()
