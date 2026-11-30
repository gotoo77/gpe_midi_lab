"""Runtime boundary regressions with local model-free fake predictions."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pretty_midi

from experiments.basic_pitch.lab import smoke_input, transcribe
from experiments.basic_pitch.generate_corpus import sha256


class RuntimeTests(unittest.TestCase):
    def test_numpy_midi_scalars(self):
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(0)
        instrument.notes.append(pretty_midi.Note(velocity=np.int64(80), pitch=np.int64(62),
                                                 start=np.float64(.3), end=np.float64(.8)))
        midi.instruments.append(instrument)
        with tempfile.TemporaryDirectory() as directory, patch(
            "experiments.basic_pitch.lab.predict",
            return_value=({"note": np.zeros((1, 1))}, midi, [(.3, .8, np.int64(62), .8, None)]),
        ):
            events, _, _ = transcribe(object(), Path("unused.wav"), Path(directory) / "out.mid")
        self.assertEqual(events[0]["pitch"], 62)

    def test_empty_prediction_is_valid(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "experiments.basic_pitch.lab.predict",
            return_value=({"note": np.zeros((1, 1))}, pretty_midi.PrettyMIDI(), []),
        ):
            events, _, _ = transcribe(object(), Path("unused.wav"), Path(directory) / "out.mid")
        self.assertEqual(events, [])

    def test_nonfinite_output_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "experiments.basic_pitch.lab.predict",
            return_value=({"note": np.array([np.nan])}, pretty_midi.PrettyMIDI(), []),
        ), self.assertRaises(ValueError):
            transcribe(object(), Path("unused.wav"), Path(directory) / "out.mid")

    def test_midi_offset_mismatch_rejected(self):
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(0)
        instrument.notes.append(pretty_midi.Note(80, 60, .3, 7.0))
        midi.instruments.append(instrument)
        with tempfile.TemporaryDirectory() as directory, patch(
            "experiments.basic_pitch.lab.predict",
            return_value=({"note": np.zeros((1, 1))}, midi, [(.3, .8, 60, .8, None)]),
        ), self.assertRaises(ValueError):
            transcribe(object(), Path("unused.wav"), Path(directory) / "out.mid")

    def test_stale_smoke_script_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "smoke-000"
            run.mkdir()
            audio = run / "reference.wav"
            audio.write_bytes(b"audio")
            (run / "complete.json").write_text(json.dumps({
                "audio": str(audio), "audio_sha256": sha256(audio), "script_sha256": "stale",
                "metrics": {"reference": []}}))
            with patch("experiments.basic_pitch.lab.ARTIFACTS", root), self.assertRaises(ValueError):
                smoke_input()


if __name__ == "__main__":
    unittest.main()
