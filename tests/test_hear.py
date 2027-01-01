"""Tests that need no speech model: python -m unittest discover tests"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hear"))
import hear  # noqa: E402

RATE = hear.RATE


def write_wav(path, audio, rate=RATE):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def tone(seconds, volume=0.5, rate=RATE):
    return volume * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate)


class Reading(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_blocks_keep_every_sample(self):
        path = self.folder / "a.wav"
        write_wav(path, tone(7.3))
        parts = list(hear.blocks(path, size=2 * RATE))
        self.assertEqual([len(p) for p in parts[:-1]], [2 * RATE] * 3)
        self.assertEqual(sum(map(len, parts)), int(7.3 * RATE))

    def test_start_and_end(self):
        path = self.folder / "a.wav"
        write_wav(path, tone(10))
        self.assertEqual(sum(map(len, hear.blocks(path, 2, 5))), 3 * RATE)

    def test_other_sample_rate_is_converted(self):
        path = self.folder / "a.wav"
        write_wav(path, tone(3, rate=44100), rate=44100)
        self.assertAlmostEqual(sum(map(len, hear.blocks(path))) / RATE, 3, delta=0.01)

    def test_silence_across_block_border(self):
        levels = hear.Levels()
        audio = np.concatenate([tone(2), np.zeros(2 * RATE), tone(2)]).astype(np.float32)
        for first in range(0, len(audio), 3 * RATE):
            levels.add(audio[first : first + 3 * RATE])
        self.assertEqual(levels.result(0)["silences"], [(2.0, 4.0)])

    def test_clipping_is_counted(self):
        levels = hear.Levels()
        levels.add(np.ones(RATE, np.float32))
        self.assertEqual(levels.result(0)["clipped_samples"], RATE)


class Helpers(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(hear.clock(0), "0:00.0")
        self.assertEqual(hear.clock(59.96), "1:00.0")
        self.assertEqual(hear.clock(3725.5), "1:02:05.5")

    def test_subtitles(self):
        text = hear.subtitles([{"start": 1.5, "end": 3661.25, "text": "hoi"}])
        self.assertEqual(text, "1\n00:00:01,500 --> 01:01:01,250\nhoi\n\n")

    def test_cut_falls_in_the_quiet_part(self):
        audio = np.concatenate([tone(15), np.zeros(RATE), tone(4)]).astype(np.float32)
        self.assertTrue(15 * RATE <= hear.quiet_cut(audio) <= 16 * RATE)

    def test_model_follows_the_machine(self):
        cases = [((500, 16, 60), "tiny"), ((1200, 16, 60), "base"), ((8000, 2, 60), "base"),
                 ((8000, 4, 3600), "base"), ((8000, 4, 60), "small"), ((None, 16, 3600), "small")]
        for (free, cores, seconds), expected in cases:
            self.assertEqual(hear.choose_model("auto", free, cores, seconds)[0], expected)
        self.assertEqual(hear.choose_model("medium", 100, 1, 60)[0], "medium")

    def test_picture_stays_small(self):
        picture = hear.Picture()
        for _ in range(10):
            picture.add(np.zeros(60 * RATE, np.float32))
        self.assertLess(len(picture.columns), picture.LIMIT)

    def test_wrong_options_are_refused(self):
        for options in (["--start", "5", "--end", "2"], ["--find", "dog", "--no-sounds"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                hear.parse(["x.wav", *options])


class EndToEnd(unittest.TestCase):
    """Downloads the 7 MB sound model on first use."""

    def test_tone_without_voice_skips_whisper(self):
        with tempfile.TemporaryDirectory() as folder:
            path, out = Path(folder) / "tone.wav", Path(folder) / "report.json"
            write_wav(path, tone(5))
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                args = hear.parse([str(path), "--json", str(out)])
                report = hear.analyse(path, args)
            self.assertNotIn("speech", report)
            self.assertIn("transcription skipped", text.getvalue())
            json.dumps(report)  # everything must be plain data
            self.assertTrue(report["sounds"])


if __name__ == "__main__":
    unittest.main()
