import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import config
import prepare
import transcribe as app


class GigaAMTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(app, "use_project_environment"))
        self.enterContext(patch.object(app, "remember_asr"))
        self.enterContext(patch.object(app, "available_asr", return_value=["whisper"]))

    def test_prepare_downloads_pinned_model_separately(self):
        hub = MagicMock()
        with patch.dict(sys.modules, {"huggingface_hub": hub}), \
                patch("sys.argv", ["prepare.py", "--asr", "gigaam"]):
            prepare.main()
        hub.snapshot_download.assert_called_once_with(
            repo_id="ai-sage/GigaAM-Multilingual-v2", revision=app.GIGAAM_REVISION,
            local_dir=str(app.ROOT / "models" / "gigaam"))

    def test_config_and_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text(json.dumps({"transcription": {"asr": "gigaam"}}))
            argv = ["test.wav", "--config", str(path)]
            self.assertEqual(config.parse_args(app.parser, "transcribe", argv)[1].asr, "gigaam")
            argv.extend(["--asr", "whisper"])
            self.assertEqual(config.parse_args(app.parser, "transcribe", argv)[1].asr, "whisper")

    def test_explicit_matching_language_skips_translation_preflight(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "test.wav"
            source.touch()
            argv = ["transcribe.py", str(source), "--asr", "gigaam", "--language", "ru",
                    "--output-language", "ru"]
            with patch("sys.argv", argv), patch.object(app, "media_info", return_value={"streams": []}), \
                    patch.object(app, "speech_model", return_value=("gigaam", app.GIGAAM_DIR)), \
                    patch.object(app.importlib.util, "find_spec", return_value=True), \
                    patch.object(app, "model_info", side_effect=AssertionError("unexpected LLM call")), \
                    patch.object(app, "run", side_effect=RuntimeError("reached ffmpeg")):
                with self.assertRaisesRegex(RuntimeError, "reached ffmpeg"):
                    app.main()

    def test_partial_download_fails_before_processing(self):
        args = app.parser().parse_args(["test.wav", "--asr", "gigaam"])
        with tempfile.TemporaryDirectory() as folder, patch.object(app, "GIGAAM_DIR", Path(folder)):
            with self.assertRaisesRegex(RuntimeError, "prepare.py --asr gigaam"):
                app.preflight(args)

    def test_longform_offline_formatted_words_and_speakers(self):
        module = MagicMock()
        load = module.AutoModel.from_pretrained
        transcribe = load.return_value.eval.return_value.transcribe_longform
        segment = SimpleNamespace(start=32, end=34, text="Добрый день!", words=[
            SimpleNamespace(start=32, end=33, text="Добрый"),
            SimpleNamespace(start=33, end=34, text="день!")])
        transcribe.return_value = {"e2e": SimpleNamespace(segments=[segment])}
        args = app.parser().parse_args(["test.wav", "--asr", "gigaam", "--language", "ru"])
        with patch.dict(sys.modules, {"transformers": module, "torch": MagicMock(get_num_threads=lambda: 4)}), \
                patch.object(app, "speech_model", return_value=("gigaam", app.GIGAAM_DIR)):
            raw = app.recognize(args.file, args)
        self.assertTrue(load.call_args.kwargs["local_files_only"])
        self.assertFalse(load.call_args.kwargs["fp16_encoder"])
        self.assertTrue(transcribe.call_args.kwargs["word_timestamps"])
        self.assertEqual(transcribe.call_args.kwargs["language"], "ru")
        self.assertEqual(raw["language"], "ru")
        self.assertEqual(raw["backend"], "gigaam")
        self.assertEqual(raw["segments"][0]["words"][1]["start"], 33)
        turns = [{"start": 32, "end": 34, "speaker": "A"}]
        self.assertEqual(app.utterances(raw["segments"], turns)[0]["text"], segment.text)

    def test_auto_does_not_claim_a_detected_language_on_silence(self):
        args = app.parser().parse_args(["test.wav", "--asr", "gigaam"])
        with patch.object(app, "speech_model", return_value=("gigaam", app.GIGAAM_DIR)), \
                patch.object(app, "gigaam_segments", return_value=[]):
            result = app.recognize(args.file, args)
        self.assertIsNone(result["language"])
        self.assertEqual(result["segments"], [])
