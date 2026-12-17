"""macOS ALAC decoding regression checks using generated audio only."""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

spec = importlib.util.spec_from_file_location('app', Path(__file__).parents[1] / 'transcribe.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


@unittest.skipUnless(sys.platform == 'darwin' and Path('/usr/bin/afconvert').is_file(),
                     'Requires the macOS audio converter')
class ALACDecodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='alac-regression-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pcm = self.root / 'synthetic.wav'
        self.alac = self.root / 'Синтетическая запись.m4a'
        self.output = self.root / 'normalized.wav'
        with wave.open(str(self.pcm), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(bytes(4800 * 2))
        subprocess.run(['/usr/bin/afconvert', '-f', 'm4af', '-d', 'alac',
                        str(self.pcm), str(self.alac)], check=True, capture_output=True)

    def test_alac_to_python_readable_pcm_preserves_source(self):
        original = hashlib.sha256(self.alac.read_bytes()).digest()
        with mock.patch('subprocess.run', wraps=subprocess.run) as native:
            app.decode_audio(self.alac, self.output, 0)
        native.assert_called_once()
        with wave.open(str(self.output), 'rb') as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 16000))
            self.assertLessEqual(abs(w.getnframes() - 1600), 1)
        self.assertEqual(hashlib.sha256(self.alac.read_bytes()).digest(), original)

    def test_pcm_keeps_pyav_path(self):
        with mock.patch('subprocess.run') as native:
            app.decode_audio(self.pcm, self.output, 0)
        native.assert_not_called()
        with wave.open(str(self.output), 'rb') as w:
            self.assertEqual(w.getframerate(), 16000)

    def test_native_error_is_not_silently_ignored(self):
        with mock.patch('subprocess.run', side_effect=subprocess.CalledProcessError(1, 'afconvert')):
            with self.assertRaises(subprocess.CalledProcessError):
                app.decode_audio(self.alac, self.output, 0)
        self.assertFalse(self.output.exists())

    def test_invalid_track_rejected_before_native_decode(self):
        with mock.patch('subprocess.run') as native:
            with self.assertRaisesRegex(ValueError, '1 audio tracks'):
                app.decode_audio(self.alac, self.output, 1)
        native.assert_not_called()
