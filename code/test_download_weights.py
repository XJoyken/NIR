#!/usr/bin/env python3
"""
Unit and integration tests for download_weights.py.
Verifies model version normalization, Hugging Face weight downloading,
NLU v5 ONNX support (INT8 and FP32), Decision Diffuser Model (DDM),
Whisper ASR models integration, graceful error handling for missing remote files,
and CLI options.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from download_weights import (
    normalize_version_tag,
    download_file,
    download_version,
    download_ddm,
    download_whisper,
    download_all,
    AVAILABLE_VERSIONS,
    CLASSIFICATION_VERSIONS,
    DEFAULT_ALL_VERSIONS,
    DEFAULT_REPO_ID,
    TARGET_DIR,
)
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError


class TestDownloadWeightsNormalization(unittest.TestCase):
    """Tests normalization of version identifiers and arguments."""

    def test_normalize_numeric_integers(self):
        for num in [1, 2, 3, 4, 5]:
            self.assertEqual(normalize_version_tag(num), f"v{num}")

    def test_normalize_numeric_strings(self):
        for num_str in ["1", "2", "3", "4", "5"]:
            self.assertEqual(normalize_version_tag(num_str), f"v{num_str}")

    def test_normalize_prefixed_strings(self):
        self.assertEqual(normalize_version_tag("v1"), "v1")
        self.assertEqual(normalize_version_tag("V2"), "v2")
        self.assertEqual(normalize_version_tag("version 3"), "v3")
        self.assertEqual(normalize_version_tag("Version 4"), "v4")
        self.assertEqual(normalize_version_tag("v5"), "v5")
        self.assertEqual(normalize_version_tag("VERSION 5"), "v5")

    def test_normalize_ddm_aliases(self):
        for alias in ["ddm", "DDM", "v_ddm", "vddm", "diffuser", "decision_diffuser", "decision-diffuser"]:
            self.assertEqual(normalize_version_tag(alias), "ddm")

    def test_normalize_whisper_aliases(self):
        for alias in ["whisper", "WHISPER", "asr", "vwhisper", "v_whisper", "whisper-all", "whisper:all"]:
            self.assertEqual(normalize_version_tag(alias), "whisper")

    def test_normalize_whisper_submodels(self):
        for alias in ["whisper-tiny", "whisper_tiny", "whisper:tiny", "tiny"]:
            self.assertEqual(normalize_version_tag(alias), "whisper:tiny")
        for alias in ["whisper-base", "whisper_base", "whisper:base", "base"]:
            self.assertEqual(normalize_version_tag(alias), "whisper:base")

    def test_normalize_none_raises_error(self):
        with self.assertRaises(ValueError):
            normalize_version_tag(None)

    def test_normalize_all_aliases(self):
        for alias in ["all", "ALL", "both"]:
            self.assertEqual(normalize_version_tag(alias), "all")

    def test_available_versions_list(self):
        self.assertIn("v1", AVAILABLE_VERSIONS)
        self.assertIn("v2", AVAILABLE_VERSIONS)
        self.assertIn("v3", AVAILABLE_VERSIONS)
        self.assertIn("v4", AVAILABLE_VERSIONS)
        self.assertIn("v5", AVAILABLE_VERSIONS)
        self.assertIn("ddm", AVAILABLE_VERSIONS)
        self.assertIn("whisper", AVAILABLE_VERSIONS)

        self.assertIn("v5", CLASSIFICATION_VERSIONS)
        self.assertIn("ddm", DEFAULT_ALL_VERSIONS)


class TestDownloadFileLogic(unittest.TestCase):
    """Tests file download mechanics, caching, and graceful failure handling."""

    def setUp(self):
        self.temp_dir = SCRIPT_DIR / "temp_test_weights_sandbox"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_existing_local_file_skips_network(self):
        dummy_file = self.temp_dir / "v1" / "nir_model_ru.pt"
        dummy_file.parent.mkdir(parents=True, exist_ok=True)
        dummy_file.write_bytes(b"dummy_weights_data")

        with patch("download_weights.hf_hub_download") as mock_hf:
            result = download_file(
                repo_id=DEFAULT_REPO_ID,
                relative_path="v1/nir_model_ru.pt",
                local_dir=self.temp_dir,
                force=False,
            )
            mock_hf.assert_not_called()
            self.assertEqual(result, dummy_file)

    def test_force_redownload_calls_hf(self):
        dummy_file = self.temp_dir / "v1" / "nir_model_ru.pt"
        dummy_file.parent.mkdir(parents=True, exist_ok=True)
        dummy_file.write_bytes(b"dummy_weights_data")

        with patch("download_weights.hf_hub_download", return_value=str(dummy_file)) as mock_hf:
            result = download_file(
                repo_id=DEFAULT_REPO_ID,
                relative_path="v1/nir_model_ru.pt",
                local_dir=self.temp_dir,
                force=True,
            )
            mock_hf.assert_called_once()
            self.assertEqual(result, dummy_file)

    def test_empty_zero_byte_file_is_redownloaded(self):
        """Zero-byte corrupt file should be detected, removed, and re-downloaded."""
        corrupt_file = self.temp_dir / "v1" / "nir_model_ru.pt"
        corrupt_file.parent.mkdir(parents=True, exist_ok=True)
        corrupt_file.touch()  # Creates a 0-byte file
        self.assertEqual(corrupt_file.stat().st_size, 0)

        def mock_download_side_effect(*args, **kwargs):
            corrupt_file.write_bytes(b"downloaded_fresh_weights")
            return str(corrupt_file)

        with patch("download_weights.hf_hub_download", side_effect=mock_download_side_effect) as mock_hf:
            result = download_file(
                repo_id=DEFAULT_REPO_ID,
                relative_path="v1/nir_model_ru.pt",
                local_dir=self.temp_dir,
                force=False,
            )
            mock_hf.assert_called_once()
            self.assertEqual(result, corrupt_file)
            self.assertGreater(corrupt_file.stat().st_size, 0)

    def test_windows_backslash_path_normalized_to_posix(self):
        """Hugging Face Hub requires forward slashes; Windows backslashes should be normalized."""
        dummy_file = self.temp_dir / "v5" / "nir_model_ru.pt"
        dummy_file.parent.mkdir(parents=True, exist_ok=True)

        with patch("download_weights.hf_hub_download", return_value=str(dummy_file)) as mock_hf:
            download_file(
                repo_id=DEFAULT_REPO_ID,
                relative_path=r"v5\nir_model_ru.pt",
                local_dir=self.temp_dir,
                force=True,
            )
            mock_hf.assert_called_once()
            _, kwargs = mock_hf.call_args
            self.assertEqual(kwargs.get("filename"), "v5/nir_model_ru.pt")

    def test_missing_file_on_hf_graceful_handling(self):
        with patch("download_weights.hf_hub_download", side_effect=EntryNotFoundError("404 Not Found")):
            # When raise_on_missing=False (default), it logs warning and returns None
            result = download_file(
                repo_id=DEFAULT_REPO_ID,
                relative_path="v99/nir_model_ru.pt",
                local_dir=self.temp_dir,
                force=False,
                raise_on_missing=False,
            )
            self.assertIsNone(result)

            # When raise_on_missing=True, it re-raises EntryNotFoundError
            with self.assertRaises(EntryNotFoundError):
                download_file(
                    repo_id=DEFAULT_REPO_ID,
                    relative_path="v99/nir_model_ru.pt",
                    local_dir=self.temp_dir,
                    force=False,
                    raise_on_missing=True,
                )

    def test_repo_not_found_handling(self):
        mock_response = MagicMock()
        mock_response.status_code = 404
        with patch("download_weights.hf_hub_download", side_effect=RepositoryNotFoundError("Repo not found", response=mock_response)):
            result = download_file(
                repo_id="nonexistent-org/nonexistent-repo",
                relative_path="v1/nir_model_ru.pt",
                local_dir=self.temp_dir,
                force=False,
                raise_on_missing=False,
            )
            self.assertIsNone(result)

            with self.assertRaises(RepositoryNotFoundError):
                download_file(
                    repo_id="nonexistent-org/nonexistent-repo",
                    relative_path="v1/nir_model_ru.pt",
                    local_dir=self.temp_dir,
                    force=False,
                    raise_on_missing=True,
                )


class TestDownloadVersionAndComponents(unittest.TestCase):
    """Tests version resolution, file list generation, and component options."""

    def setUp(self):
        self.temp_dir = SCRIPT_DIR / "temp_test_components_sandbox"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_invalid_version_raises_error(self):
        with self.assertRaises(ValueError) as ctx:
            download_version("v99", local_dir=self.temp_dir)
        self.assertIn("Unknown version 'v99'", str(ctx.exception))

    def test_invalid_language_raises_error(self):
        with self.assertRaises(ValueError) as ctx:
            download_version("v1", lang="fr", local_dir=self.temp_dir)
        self.assertIn("Invalid language choice", str(ctx.exception))

    @patch("download_weights.download_file")
    def test_download_version_v1_to_v4_file_requests(self, mock_download_file):
        mock_download_file.side_effect = lambda repo, rel, ldir, **kwargs: ldir / rel

        # v1 with both languages
        paths = download_version("v1", lang="both", local_dir=self.temp_dir)
        self.assertEqual(len(paths), 4)
        expected = [
            "v1/nir_model_ru.pt",
            "v1/nir_meta_ru.pkl",
            "v1/nir_model_en.pt",
            "v1/nir_meta_en.pkl",
        ]
        called_rel_paths = [call[0][1] for call in mock_download_file.call_args_list]
        self.assertEqual(called_rel_paths, expected)

    @patch("download_weights.download_file")
    def test_download_version_v5_defaults(self, mock_download_file):
        """v5 default includes .pt, .pkl, and INT8 ONNX models."""
        mock_download_file.side_effect = lambda repo, rel, ldir, **kwargs: ldir / rel

        paths = download_version("v5", lang="both", local_dir=self.temp_dir, include_onnx=True, include_fp32=False)
        self.assertEqual(len(paths), 6)
        expected = [
            "v5/nir_model_ru.pt",
            "v5/nir_meta_ru.pkl",
            "v5/nir_nlu_ru_int8.onnx",
            "v5/nir_model_en.pt",
            "v5/nir_meta_en.pkl",
            "v5/nir_nlu_en_int8.onnx",
        ]
        called_rel_paths = [call[0][1] for call in mock_download_file.call_args_list]
        self.assertEqual(called_rel_paths, expected)

    @patch("download_weights.download_file")
    def test_download_version_v5_with_fp32(self, mock_download_file):
        """v5 with include_fp32=True adds full-precision ONNX."""
        mock_download_file.side_effect = lambda repo, rel, ldir, **kwargs: ldir / rel

        paths = download_version("v5", lang="both", local_dir=self.temp_dir, include_onnx=True, include_fp32=True)
        self.assertEqual(len(paths), 8)
        expected = [
            "v5/nir_model_ru.pt",
            "v5/nir_meta_ru.pkl",
            "v5/nir_nlu_ru_int8.onnx",
            "v5/nir_nlu_ru.onnx",
            "v5/nir_model_en.pt",
            "v5/nir_meta_en.pkl",
            "v5/nir_nlu_en_int8.onnx",
            "v5/nir_nlu_en.onnx",
        ]
        called_rel_paths = [call[0][1] for call in mock_download_file.call_args_list]
        self.assertEqual(called_rel_paths, expected)

    @patch("download_weights.download_file")
    def test_download_version_v5_onnx_only(self, mock_download_file):
        """onnx_only=True skips .pt and .pkl weights."""
        mock_download_file.side_effect = lambda repo, rel, ldir, **kwargs: ldir / rel

        paths = download_version("v5", lang="both", local_dir=self.temp_dir, onnx_only=True, include_fp32=False)
        self.assertEqual(len(paths), 2)
        expected = [
            "v5/nir_nlu_ru_int8.onnx",
            "v5/nir_nlu_en_int8.onnx",
        ]
        called_rel_paths = [call[0][1] for call in mock_download_file.call_args_list]
        self.assertEqual(called_rel_paths, expected)

    @patch("download_weights.download_file")
    def test_download_version_v5_no_onnx(self, mock_download_file):
        """include_onnx=False downloads only PyTorch .pt and .pkl."""
        mock_download_file.side_effect = lambda repo, rel, ldir, **kwargs: ldir / rel

        paths = download_version("v5", lang="both", local_dir=self.temp_dir, include_onnx=False)
        self.assertEqual(len(paths), 4)
        expected = [
            "v5/nir_model_ru.pt",
            "v5/nir_meta_ru.pkl",
            "v5/nir_model_en.pt",
            "v5/nir_meta_en.pkl",
        ]
        called_rel_paths = [call[0][1] for call in mock_download_file.call_args_list]
        self.assertEqual(called_rel_paths, expected)

    @patch("download_weights.download_file")
    def test_download_version_v5_single_language(self, mock_download_file):
        mock_download_file.side_effect = lambda repo, rel, ldir, **kwargs: ldir / rel

        paths_ru = download_version("v5", lang="ru", local_dir=self.temp_dir, include_onnx=True, include_fp32=False)
        self.assertEqual(len(paths_ru), 3)
        expected_ru = ["v5/nir_model_ru.pt", "v5/nir_meta_ru.pkl", "v5/nir_nlu_ru_int8.onnx"]
        called_ru = [call[0][1] for call in mock_download_file.call_args_list]
        self.assertEqual(called_ru, expected_ru)

    @patch("download_weights.download_file")
    def test_download_ddm_components(self, mock_download_file):
        """DDM includes PyTorch checkpoint, JSON metadata, and INT8 ONNX by default."""
        mock_download_file.side_effect = lambda repo, rel, ldir, **kwargs: ldir / rel

        # Default DDM
        paths = download_ddm(local_dir=self.temp_dir, include_onnx=True, include_fp32=False)
        self.assertEqual(len(paths), 3)
        expected = [
            "ddm/nir_diffuser_v1.pt",
            "ddm/nir_diffuser_meta.json",
            "ddm/nir_diffuser_unrolled_int8.onnx",
        ]
        called_rel_paths = [call[0][1] for call in mock_download_file.call_args_list]
        self.assertEqual(called_rel_paths, expected)

        mock_download_file.reset_mock()

        # DDM with FP32
        paths_fp32 = download_ddm(local_dir=self.temp_dir, include_onnx=True, include_fp32=True)
        self.assertEqual(len(paths_fp32), 4)
        expected_fp32 = [
            "ddm/nir_diffuser_v1.pt",
            "ddm/nir_diffuser_meta.json",
            "ddm/nir_diffuser_unrolled_int8.onnx",
            "ddm/nir_diffuser_unrolled.onnx",
        ]
        called_fp32 = [call[0][1] for call in mock_download_file.call_args_list]
        self.assertEqual(called_fp32, expected_fp32)

        mock_download_file.reset_mock()

        # DDM onnx-only
        paths_onnx = download_ddm(local_dir=self.temp_dir, onnx_only=True, include_fp32=False)
        self.assertEqual(len(paths_onnx), 1)
        self.assertEqual(paths_onnx[0].as_posix(), (self.temp_dir / "ddm/nir_diffuser_unrolled_int8.onnx").as_posix())

    @patch("download_weights.download_ddm")
    def test_download_version_delegates_to_ddm(self, mock_ddm):
        mock_ddm.return_value = [Path("ddm/dummy.pt")]
        result = download_version("ddm", local_dir=self.temp_dir)
        mock_ddm.assert_called_once()
        self.assertEqual(result, [Path("ddm/dummy.pt")])

    @patch("download_weights.download_whisper")
    def test_download_version_delegates_to_whisper(self, mock_whisper):
        mock_whisper.return_value = [Path("whisper/dummy.bin")]
        result = download_version("whisper", local_dir=self.temp_dir)
        mock_whisper.assert_called_once_with(
            model_name="all",
            force=False,
            local_dir=self.temp_dir,
            raise_on_missing=False,
        )
        self.assertEqual(result, [Path("whisper/dummy.bin")])

    @patch("download_weights.download_whisper")
    def test_download_version_delegates_to_whisper_submodels(self, mock_whisper):
        mock_whisper.return_value = [Path("whisper/ggml-tiny.bin")]
        result_tiny = download_version("whisper:tiny", local_dir=self.temp_dir)
        mock_whisper.assert_called_with(
            model_name="tiny",
            force=False,
            local_dir=self.temp_dir,
            raise_on_missing=False,
        )
        self.assertEqual(result_tiny, [Path("whisper/ggml-tiny.bin")])

        mock_whisper.reset_mock()
        mock_whisper.return_value = [Path("whisper/ggml-base.bin")]
        result_base = download_version("whisper-base", local_dir=self.temp_dir)
        mock_whisper.assert_called_with(
            model_name="base",
            force=False,
            local_dir=self.temp_dir,
            raise_on_missing=False,
        )
        self.assertEqual(result_base, [Path("whisper/ggml-base.bin")])

    def test_v1_to_v4_onnx_only_returns_empty(self):
        """v1-v4 do not have ONNX models; onnx_only should return [] without errors."""
        for v in ["v1", "v2", "v3", "v4"]:
            res = download_version(v, onnx_only=True, local_dir=self.temp_dir)
            self.assertEqual(res, [])

    @patch("download_weights.download_version")
    @patch("download_weights.download_ddm")
    @patch("download_weights.download_whisper")
    def test_download_all(self, mock_whisper, mock_ddm, mock_ver):
        mock_ver.return_value = [Path("model.pt")]
        mock_ddm.return_value = [Path("diffuser.pt")]
        mock_whisper.return_value = [Path("whisper.bin")]

        # Without whisper
        res = download_all(local_dir=self.temp_dir, include_whisper=False)
        self.assertEqual(mock_ver.call_count, 5)  # v1..v5
        self.assertEqual(mock_ddm.call_count, 1)  # ddm
        mock_whisper.assert_not_called()

        # With whisper
        res_w = download_all(local_dir=self.temp_dir, include_whisper=True)
        mock_whisper.assert_called_once()

    @patch("download_weights.download_file")
    def test_download_version_missing_remote_files_graceful(self, mock_download_file):
        """When remote files return None (missing on HF), download_version returns empty list gracefully."""
        mock_download_file.return_value = None
        result = download_version("v5", local_dir=self.temp_dir, raise_on_missing=False)
        self.assertEqual(result, [])

    @patch("download_weights.download_file")
    def test_download_ddm_missing_remote_files_graceful(self, mock_download_file):
        """When remote files return None (missing on HF), download_ddm returns empty list gracefully."""
        mock_download_file.return_value = None
        result = download_ddm(local_dir=self.temp_dir, raise_on_missing=False)
        self.assertEqual(result, [])

    def test_generic_download_failure_graceful(self):
        with patch("download_weights.hf_hub_download", side_effect=OSError("Network connection lost")):
            res = download_file(
                repo_id=DEFAULT_REPO_ID,
                relative_path="v5/nir_model_ru.pt",
                local_dir=self.temp_dir,
                force=True,
                raise_on_missing=False,
            )
            self.assertIsNone(res)

            with self.assertRaises(OSError):
                download_file(
                    repo_id=DEFAULT_REPO_ID,
                    relative_path="v5/nir_model_ru.pt",
                    local_dir=self.temp_dir,
                    force=True,
                    raise_on_missing=True,
                )


class TestCLIExecution(unittest.TestCase):
    """Tests command-line interface argument parsing and dispatching."""

    @patch("download_weights.download_all")
    def test_cli_all_flag(self, mock_download_all):
        from download_weights import main
        mock_download_all.return_value = []
        with patch.object(sys, "argv", ["download_weights.py", "--all"]):
            main()
        mock_download_all.assert_called_once()
        _, kwargs = mock_download_all.call_args
        self.assertTrue(kwargs.get("include_fp32"))

    @patch("download_weights.download_version")
    def test_cli_version_flag_single(self, mock_download_version):
        from download_weights import main
        mock_download_version.return_value = []
        with patch.object(sys, "argv", ["download_weights.py", "-v", "5", "--fp32"]):
            main()
        mock_download_version.assert_called_once()
        args, kwargs = mock_download_version.call_args
        self.assertEqual(args[0], "5")
        self.assertTrue(kwargs.get("include_fp32"))

    @patch("download_weights.download_version")
    def test_cli_comma_separated_versions(self, mock_download_version):
        from download_weights import main
        mock_download_version.return_value = []
        with patch.object(sys, "argv", ["download_weights.py", "-v", "v4,v5,ddm"]):
            main()
        self.assertEqual(mock_download_version.call_count, 3)
        called_vers = [call[0][0] for call in mock_download_version.call_args_list]
        self.assertEqual(called_vers, ["v4", "v5", "ddm"])

    @patch("download_weights.download_whisper")
    def test_cli_include_whisper(self, mock_download_whisper):
        from download_weights import main
        mock_download_whisper.return_value = []
        with patch("download_weights.download_version", return_value=[]):
            with patch.object(sys, "argv", ["download_weights.py", "-v", "5", "--include-whisper"]):
                main()
        mock_download_whisper.assert_called_once()

    @patch("download_weights.download_all")
    def test_cli_version_all_enables_fp32(self, mock_download_all):
        """Specifying -v all should enable include_fp32=True just like --all."""
        from download_weights import main
        mock_download_all.return_value = []
        with patch.object(sys, "argv", ["download_weights.py", "-v", "all"]):
            main()
        mock_download_all.assert_called_once()
        _, kwargs = mock_download_all.call_args
        self.assertTrue(kwargs.get("include_fp32"))

    def test_cli_conflicting_onnx_flags_rejected(self):
        """Specifying both --onnx-only and --no-onnx should be rejected as conflicting."""
        from download_weights import main
        with patch.object(sys, "argv", ["download_weights.py", "--onnx-only", "--no-onnx"]):
            with self.assertRaises(SystemExit) as cm:
                main()
            self.assertEqual(cm.exception.code, 2)

    @patch("download_weights.download_whisper")
    @patch("download_weights.download_version")
    def test_cli_whisper_and_include_whisper_deduplication(self, mock_version, mock_whisper):
        """When -v whisper and --include-whisper are both passed, whisper should not be downloaded twice."""
        from download_weights import main
        mock_version.return_value = [Path("whisper.bin")]
        mock_whisper.return_value = [Path("whisper.bin")]
        with patch.object(sys, "argv", ["download_weights.py", "-v", "whisper", "--include-whisper"]):
            main()
        mock_version.assert_called_once_with(
            "whisper",
            repo_id=DEFAULT_REPO_ID,
            lang="both",
            force=False,
            local_dir=TARGET_DIR,
            include_onnx=True,
            onnx_only=False,
            include_fp32=False,
        )
        mock_whisper.assert_not_called()

    @patch("download_weights.download_version")
    def test_cli_comma_separated_deduplication(self, mock_download_version):
        """Duplicate version entries in comma-separated list should be deduplicated."""
        from download_weights import main
        mock_download_version.return_value = []
        with patch.object(sys, "argv", ["download_weights.py", "-v", "5,ddm,5,v5"]):
            main()
        # 5 and v5 normalize to v5, so only 2 unique calls: v5 and ddm
        self.assertEqual(mock_download_version.call_count, 2)
        called_vers = [call[0][0] for call in mock_download_version.call_args_list]
        self.assertEqual(called_vers, ["5", "ddm"])

    def test_cli_invalid_version_exits_gracefully(self):
        from download_weights import main
        with patch.object(sys, "argv", ["download_weights.py", "-v", "v999"]):
            with self.assertRaises(SystemExit) as cm:
                main()
            self.assertEqual(cm.exception.code, 1)


class TestLocalModelFilesIntegrity(unittest.TestCase):
    """Verifies that the actual local repository model-versions directory has valid files."""

    def test_v5_local_files_exist(self):
        v5_dir = TARGET_DIR / "v5"
        self.assertTrue(v5_dir.exists(), f"Directory {v5_dir} should exist")
        expected_v5_files = [
            "nir_model_ru.pt",
            "nir_meta_ru.pkl",
            "nir_nlu_ru_int8.onnx",
            "nir_nlu_ru.onnx",
            "nir_model_en.pt",
            "nir_meta_en.pkl",
            "nir_nlu_en_int8.onnx",
            "nir_nlu_en.onnx",
        ]
        for fname in expected_v5_files:
            p = v5_dir / fname
            self.assertTrue(p.exists(), f"File {p} should exist")
            self.assertGreater(p.stat().st_size, 0, f"File {p} should not be empty")

    def test_ddm_local_files_exist(self):
        ddm_dir = TARGET_DIR / "ddm"
        self.assertTrue(ddm_dir.exists(), f"Directory {ddm_dir} should exist")
        expected_ddm_files = [
            "nir_diffuser_v1.pt",
            "nir_diffuser_meta.json",
            "nir_diffuser_unrolled_int8.onnx",
            "nir_diffuser_unrolled.onnx",
        ]
        for fname in expected_ddm_files:
            p = ddm_dir / fname
            self.assertTrue(p.exists(), f"File {p} should exist")
            self.assertGreater(p.stat().st_size, 0, f"File {p} should not be empty")


if __name__ == "__main__":
    unittest.main()
