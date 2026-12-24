import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

import bootstrap
import resume
import transcribe as app


class ResumeTests(unittest.TestCase):
    def test_long_audio_interruption_keeps_absolute_word_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            wav = folder / "audio.wav"
            with wave.open(str(wav), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", ""))
                out.writeframes(bytes(5 * 32000))

            def recognize(part, args):
                with wave.open(str(part), "rb") as block:
                    end = block.getnframes() / 16000
                return {"segments": [{"start": 0, "end": end, "text": "тест", "words": [
                    {"start": 0, "end": end, "word": "тест"}]}]}

            inputs = (wav, None, folder, {"size": 123}, "config")
            with patch.object(app, "recognize", side_effect=[recognize(wav, None), KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    app.recognize_recording(*inputs, block_seconds=4)
            saved = resume.read_json(folder / "recognition.parts.json")
            with patch.object(app, "recognize", side_effect=recognize) as call:
                raw = app.recognize_recording(*inputs, block_seconds=4)
                self.assertEqual(call.call_count, 1)
                self.assertEqual(raw["segments"][1]["words"][0]["start"], saved["frame"] / 16000)
                self.assertAlmostEqual(raw["segments"][-1]["end"], 5)
                with self.assertRaises(RuntimeError):
                    app.recognize_recording(wav, None, folder, {}, "different", block_seconds=4)

    def test_translation_restarts_at_first_missing_item(self):
        args = app.parser().parse_args(["test.wav", "--translation-chunk-chars", "40"])
        items = [{"text": "one"}, {"text": "two"}]
        with tempfile.TemporaryDirectory() as tmp:
            args.translation_checkpoint = Path(tmp) / "translation.parts.json"
            with patch.object(app, "chat", side_effect=['[{"id":0,"text":"один"}]', KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    app.translate_utterances(items, "ru", args)
            with patch.object(app, "chat", return_value='[{"id":1,"text":"два"}]') as chat:
                self.assertEqual(app.translate_utterances(items, "ru", args), [{"text": "один"}, {"text": "два"}])
                chat.assert_called_once()
                self.assertEqual(json.loads(chat.call_args.args[2][1]["content"])[0]["id"], 1)

    def test_interrupted_slides_reuse_only_completed_decisions(self):
        args = app.parser().parse_args(["test.mp4", "--slides", "--slides-mode", "vision"])
        frames = [(t, np.zeros((20, 20, 3), dtype=np.uint8)) for t in (1, 5)]
        with tempfile.TemporaryDirectory() as tmp, patch("cv2.VideoCapture"), \
                patch.object(app, "slide_candidates", return_value=frames):
            folder = Path(tmp)
            with patch.object(app, "vision_decision", side_effect=[{"keep": True}, KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    app.extract_slides(args.file, folder, [], args)
            with patch.object(app, "vision_decision", return_value={"keep": True}) as decision:
                slides = app.extract_slides(args.file, folder, [], args)
                decision.assert_called_once()
                self.assertEqual([s["time"] for s in slides], [1, 5])

    def test_refuse_unknown_folder_and_wrong_engine(self):
        args = app.parser().parse_args(["test.wav", "--asr", "whisper"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertIsNone(resume.read_run(folder, {}))
            (folder / "other").write_text("keep")
            with self.assertRaises(RuntimeError):
                resume.read_run(folder, {})
            app.write_json(folder / "raw-transcript.json", {"segments": [], "source": {}, "backend": "gigaam"})
            with self.assertRaises(RuntimeError):
                resume.validate_run(resume.read_run(folder, {}), args, "key")

    def test_setup_installs_missing_components_in_order(self):
        with patch.object(bootstrap, "model_ready", side_effect=[False, False, True, True, True]), \
                patch.object(bootstrap, "confirm", return_value=True), \
                patch.object(bootstrap, "configure_media_path"), \
                patch.object(bootstrap.shutil, "which", side_effect=[None, None, "ffmpeg", "ffprobe"]), \
                patch.object(Path, "is_file", return_value=False), \
                patch.object(bootstrap.subprocess, "run") as run:
            def execute(command, **kwargs):
                failed_probe = "--probe" in command and not any(
                    "requirements-gigaam.txt" in c.args[0] and "install" in c.args[0] for c in run.call_args_list)
                return app.subprocess.CompletedProcess(command, int(failed_probe))
            run.side_effect = execute
            self.assertTrue(bootstrap.setup("both", True, True))
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual(commands[0][1:], ["-m", "venv", ".venv"])
            self.assertEqual(len([c for c in commands if "--probe" in c]), 2)
            self.assertEqual({c[0] for c in commands[1:] if c[0] not in ("ffmpeg", "ffprobe")},
                             {str(Path(".venv") / ("Scripts/python.exe" if app.os.name == "nt" else "bin/python"))})
            self.assertEqual(commands[-2][1:], ["prepare.py", "--asr", "whisper"])
            install = next(c for c in commands if "install" in c and "requirements-gigaam.txt" in c)
            self.assertIn("requirements-speakers.txt", install)
            self.assertTrue(any(c[-2:] == ["pip", "check"] for c in commands))
            self.assertTrue(any("ffmpeg-binaries-compat==1.1.0" in c for c in commands))
            self.assertEqual(commands[-1][1:], ["prepare.py", "--asr", "gigaam"])

    def test_check_mode_never_installs(self):
        with patch("sys.argv", ["bootstrap.py", "--check", "--asr", "both"]), \
                patch.object(bootstrap.shutil, "which", return_value=None), \
                patch.object(Path, "is_file", return_value=False), \
                patch("builtins.input", side_effect=AssertionError), \
                patch.object(bootstrap.subprocess, "run", side_effect=AssertionError):
            self.assertEqual(bootstrap.main(), 1)
