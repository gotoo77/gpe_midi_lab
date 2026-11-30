"""MIDI-P0.1: deterministic synthetic audio-to-MIDI experiment."""

import hashlib
import json
import resource
import time
from pathlib import Path

import basic_pitch
import numpy as np
import onnxruntime as ort
import pretty_midi
import soundfile as sf
from basic_pitch.inference import Model, predict

SAMPLE_RATE = 22050
DURATION = 8.0

# Ground truth: start, end, MIDI pitch.
NOTES = [
    (0.2, 0.8, 60),
    (1.0, 1.8, 64),
    (2.0, 2.8, 67),
    (3.0, 3.8, 72),
    (4.0, 5.8, 60),
    (4.0, 5.8, 64),
    (4.0, 5.8, 67),
    (6.0, 6.8, 69),
    (7.0, 7.8, 72),
]

output = Path("artifacts/basic_pitch_smoke")
output.mkdir(parents=True, exist_ok=True)

audio_path = output / "reference.wav"
reference_path = output / "reference.mid"
prediction_path = output / "predicted.mid"

# Generate deterministic harmonic audio.
audio = np.zeros(
    int(SAMPLE_RATE * DURATION),
    dtype=np.float64,
)

reference = pretty_midi.PrettyMIDI()
instrument = pretty_midi.Instrument(program=0)

for start, end, pitch in NOTES:
    first = round(start * SAMPLE_RATE)
    last = round(end * SAMPLE_RATE)

    t = np.arange(last - first) / SAMPLE_RATE
    frequency = 440.0 * 2 ** ((pitch - 69) / 12)

    tone = sum(
        amplitude * np.sin(
            2 * np.pi * harmonic * frequency * t
        )
        for harmonic, amplitude in (
            (1, 1.0),
            (2, 0.35),
            (3, 0.18),
            (4, 0.08),
        )
    )

    attack = np.minimum(t / 0.015, 1.0)
    release = np.clip(
        (end - start - t) / 0.04, 0.0, 1.0
    )

    audio[first:last] += tone * attack * release

    instrument.notes.append(
        pretty_midi.Note(
            velocity=80,
            pitch=pitch,
            start=start,
            end=end,
        )
    )

audio *= 0.8 / np.max(np.abs(audio))

sf.write(
    audio_path,
    audio,
    SAMPLE_RATE,
    subtype="PCM_16",
)

reference.instruments.append(instrument)
reference.write(str(reference_path))

# Explicit ONNX model selection.
model_path = (
    Path(basic_pitch.__file__).parent
    / "saved_models"
    / "icassp_2022"
    / "nmp.onnx"
)

assert model_path.is_file()

load_start = time.perf_counter()
model = Model(model_path)
load_seconds = time.perf_counter() - load_start

assert model.model_type == Model.MODEL_TYPES.ONNX
assert isinstance(model.model, ort.InferenceSession)
assert model.model.get_providers() == [
    "CPUExecutionProvider"
]

print("Backend:", model.model_type.name)
print("Providers:", model.model.get_providers())
print("Model bytes:", model_path.stat().st_size)

# Actual transcription.
start_time = time.perf_counter()

model_output, midi, events = predict(
    audio_path,
    model_or_model_path=model,
)

elapsed = time.perf_counter() - start_time

midi.write(str(prediction_path))

detected = [
    {
        "start": float(start),
        "end": float(end),
        "pitch": int(pitch),
        "amplitude": float(amplitude),
    }
    for start, end, pitch, amplitude, _ in events
]

detected.sort(key=lambda n: (n["start"], n["pitch"]))

assert detected, "No notes detected"
assert prediction_path.stat().st_size > 0

# Verify that the generated MIDI can be parsed.
parsed = pretty_midi.PrettyMIDI(str(prediction_path))
assert any(i.notes for i in parsed.instruments)

for name, values in model_output.items():
    assert np.isfinite(values).all(), name

report = {
    "backend": model.model_type.name,
    "providers": model.model.get_providers(),
    "model_sha256": hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest(),
    "audio_duration_seconds": DURATION,
    "model_load_seconds": load_seconds,
    "transcription_seconds": elapsed,
    "real_time_factor": elapsed / DURATION,
    "process_peak_rss_mib": (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024
    ),
    "expected_note_count": len(NOTES),
    "detected_note_count": len(detected),
    "expected_notes": [
        {"start": s, "end": e, "pitch": p}
        for s, e, p in NOTES
    ],
    "detected_notes": detected,
}

report_path = output / "report.json"
report_path.write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n",
    encoding="utf-8",
)

print(json.dumps(report, indent=2))
print("SMOKE_TEST=PASS")
