from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import transcribe as app


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(app, "ROOT", self.folder))
        self.enterContext(patch.object(app, "GIGAAM_DIR", self.folder / "models/gigaam"))
        self.enterContext(patch.object(app, "LAST_ASR", self.folder / "models/.last-asr"))
        self.args = app.parser().parse_args(["recording.wav"])

    def install(self, name):
        folder, files = app.model_files(name)
        folder.mkdir(parents=True)
        for file in files:
            (folder / file).write_bytes(b"test")
        return folder

    def select(self, raw=None):
        return app.select_asr(self.args, self.folder, raw)

    def test_no_models_or_incomplete_download(self):
        with self.assertRaisesRegex(RuntimeError, "setup.sh"):
            self.select()
        folder = self.install("gigaam")
        (folder / "model.safetensors").write_bytes(b"")
        with self.assertRaisesRegex(RuntimeError, "setup.sh"):
            self.select()
        self.install("whisper")
        app.remember_asr("gigaam")
        self.assertEqual(self.select(), "whisper")

    def test_only_gigaam_then_both_then_switch(self):
        self.install("gigaam")
        self.assertEqual(self.select(), "gigaam")
        app.remember_asr(self.select())
        self.install("whisper")
        self.assertEqual(self.select(), "gigaam")
        self.args.asr = "whisper"
        self.assertEqual(self.select(), "whisper")
        # Selection alone must not update history before successful recognition.
        self.args.asr = "auto"
        self.assertEqual(self.select(), "gigaam")
        app.remember_asr("whisper")
        self.assertEqual(self.select(), "whisper")

    def test_both_require_explicit_first_choice(self):
        self.install("whisper")
        self.install("gigaam")
        for value in (None, b"unknown", b"\xff"):
            if value:
                app.LAST_ASR.write_bytes(value)
            with self.assertRaisesRegex(RuntimeError, "--asr whisper.*--asr gigaam"):
                self.select()

    def test_resume_preserves_backend_without_reselecting(self):
        app.remember_asr("whisper")
        self.assertEqual(self.select({"backend": "gigaam"}), "gigaam")
        app.write_json(self.folder / "recognition.parts.json", {"raw": {"backend": "gigaam"}})
        self.assertEqual(self.select(), "gigaam")
        self.assertEqual(app.LAST_ASR.read_text().strip(), "whisper")
