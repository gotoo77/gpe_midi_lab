"""Deterministic original additive test signals; no samples or downloads."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

SAMPLE_RATE = 22050
DURATION = 8.0
MASTER_GAIN = 0.18
ATTACK_SECONDS = 0.015
RELEASE_SECONDS = 0.040
TIMBRES = {"mellow": [1.0, .22, .09, .04],
           "rich": [1.0, .8, .65, .5, .35, .25, .2, .15]}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8")


def note(start, duration, pitch, amplitude=.8, timbre="mellow"):
    # Truth is anchored to the exact PCM sample boundaries.
    return {"start": round(start * SAMPLE_RATE) / SAMPLE_RATE,
            "end": round((start + duration) * SAMPLE_RATE) / SAMPLE_RATE,
            "pitch": pitch, "amplitude": amplitude,
            "velocity": max(1, round(amplitude * 100)), "timbre": timbre}


def cases():
    """Fixed, deliberately non-random score definitions (not a musical dataset)."""
    return [
        ("S01", "monophonic melody", [note(.3 + .8*i, .55, p) for i, p in
                                       enumerate([62, 65, 69, 67, 64, 71, 68, 74])]),
        ("S02", "major and minor chords", [note(.3 + 1.8*i, 1.25, p) for i, chord in
            enumerate([(60, 64, 67), (62, 65, 69), (57, 60, 64), (63, 67, 70)]) for p in chord]),
        ("S03", "fast arpeggios", [note(.4 + .19*i, .145, [60, 64, 67, 71, 74, 67][i % 6])
                                  for i in range(24)]),
        ("S04", "repeated notes", [note(.3 + .48*i, .28, 67) for i in range(12)]),
        ("S05", "harmonic-rich timbre", [note(.3 + 1.1*i, .75, p, timbre="rich") for i, p in
                                        enumerate([48, 55, 60, 64, 67, 72])]),
        ("S06", "strong and weak notes", [note(.3 + .8*i, .55, p, 1.0 if i % 2 == 0 else .14)
            for i, p in enumerate([60, 60, 64, 64, 67, 67, 72, 72])]),
        ("S07", "quiet melody over loud accompaniment",
            [note(.3 + 1.8*i, 1.4, p, .85) for i, chord in
             enumerate([(48, 55, 60), (50, 57, 62), (45, 52, 57), (51, 58, 63)]) for p in chord]
            + [note(.45 + .8*i, .5, p, .16) for i, p in
               enumerate([74, 77, 76, 81, 79, 75, 78, 83])]),
        ("S08", "low register", [note(.3 + 1.1*i, .8, p) for i, p in
                                enumerate([28, 31, 35, 40, 43, 47])]),
        ("S09", "high register", [note(.3 + 1.1*i, .8, p) for i, p in
                                 enumerate([88, 91, 95, 100, 103, 106])]),
        ("S10", "silence", []),
    ]


def _render(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "sample_rate": SAMPLE_RATE, "channels": 1,
                "subtype": "PCM_16", "duration_seconds": DURATION, "master_gain": MASTER_GAIN,
                "attack_seconds": ATTACK_SECONDS, "release_seconds": RELEASE_SECONDS,
                "timbres": TIMBRES, "cases": []}
    for case_id, description, notes in cases():
        audio = np.zeros(round(SAMPLE_RATE * DURATION), dtype=np.float64)
        midi = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=SAMPLE_RATE)
        instrument = pretty_midi.Instrument(program=0)
        for n in notes:
            first, last = (round(n[k] * SAMPLE_RATE) for k in ("start", "end"))
            if not 0 <= first < last <= len(audio):
                raise ValueError("Note outside corpus audio")
            t = np.arange(last - first, dtype=np.float64) / SAMPLE_RATE
            frequency = 440.0 * 2 ** ((n["pitch"] - 69) / 12)
            tone = np.zeros_like(t)
            for harmonic, coefficient in enumerate(TIMBRES[n["timbre"]], 1):
                if harmonic * frequency < SAMPLE_RATE / 2:
                    tone += coefficient * np.sin(2 * np.pi * harmonic * frequency * t)
            envelope = np.minimum(t / ATTACK_SECONDS, 1) * np.clip(
                ((last - first) / SAMPLE_RATE - t) / RELEASE_SECONDS, 0, 1)
            audio[first:last] += MASTER_GAIN * n["amplitude"] * tone * envelope
            instrument.notes.append(pretty_midi.Note(velocity=n["velocity"], pitch=n["pitch"],
                                                      start=n["start"], end=n["end"]))
        peak = float(np.max(np.abs(audio)))
        if not np.isfinite(audio).all() or peak >= 1:
            raise ValueError(f"Nonfinite or clipping signal: {case_id}, {peak}")
        midi.instruments.append(instrument)
        wav, mid, truth = (root / f"{case_id}.{ext}" for ext in ("wav", "mid", "json"))
        sf.write(wav, audio, SAMPLE_RATE, subtype="PCM_16")
        midi.write(str(mid))
        decoded, sr = sf.read(wav)
        info = sf.info(wav)
        parsed = pretty_midi.PrettyMIDI(str(mid))
        parsed_notes = sorted((n.start, n.end, n.pitch, n.velocity)
                              for i in parsed.instruments for n in i.notes)
        expected_notes = sorted((n["start"], n["end"], n["pitch"], n["velocity"]) for n in notes)
        if len(parsed_notes) != len(notes) or any(
            abs(a[0]-b[0]) > 1 / SAMPLE_RATE or abs(a[1]-b[1]) > 1 / SAMPLE_RATE
            or a[2:] != b[2:] for a, b in zip(parsed_notes, expected_notes)
        ):
            raise ValueError(f"Reference MIDI round-trip mismatch: {case_id}")
        if sr != SAMPLE_RATE or info.channels != 1 or info.subtype != "PCM_16":
            raise ValueError("Invalid WAV format")
        write_json(truth, {"case_id": case_id, "description": description,
                           "duration_seconds": DURATION, "notes": notes,
                           "float_peak": peak, "pcm_peak": float(np.max(np.abs(decoded))),
                           "pcm_rms": float(np.sqrt(np.mean(decoded**2)))})
        manifest["cases"].append({"case_id": case_id, "description": description,
                                  "note_count": len(notes), "files": {
                                      p.name: sha256(p) for p in (wav, mid, truth)}})
    write_json(root / "manifest.json", manifest)
    return manifest


def generate_corpus(output):
    """Create once; if present, compare a fresh rendering without overwriting it."""
    output = Path(output)
    with tempfile.TemporaryDirectory(prefix="midi-p02-corpus-") as temporary:
        fresh = Path(temporary) / "corpus"
        manifest = _render(fresh)
        if output.exists():
            expected = {p.relative_to(fresh): p.read_bytes() for p in fresh.rglob("*") if p.is_file()}
            actual = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
            if expected != actual:
                raise ValueError(f"Existing corpus differs; preserved without overwrite: {output}")
        else:
            import shutil
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(fresh, output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/midi_p02/corpus"))
    args = parser.parse_args()
    manifest = generate_corpus(args.output)
    print(f"CORPUS=PASS: {len(manifest['cases'])} cases in {args.output}")


if __name__ == "__main__":
    main()
