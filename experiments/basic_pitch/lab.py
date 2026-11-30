"""Small shared runtime for the qualification and benchmark experiments."""

import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# Basic Pitch imports TensorFlow opportunistically; the selected backend is ONNX CPU.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import basic_pitch
import numpy as np
import onnxruntime as ort
import pretty_midi
from basic_pitch.inference import Model, predict

from .evaluate import canonical_notes, evaluate
from .generate_corpus import sha256, write_json

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "midi_p02"
MODEL_SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"


def new_run(kind):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return Path(tempfile.mkdtemp(prefix=f"{kind}-{stamp}-", dir=ARTIFACTS))


def load_model():
    path = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
    digest = sha256(path)
    if path.name != "nmp.onnx" or digest != MODEL_SHA256:
        raise ValueError("Unexpected ONNX model/hash")
    start = time.perf_counter()
    model = Model(path)
    seconds = time.perf_counter() - start
    if model.model_type != Model.MODEL_TYPES.ONNX or not isinstance(model.model, ort.InferenceSession):
        raise ValueError("Expected Basic Pitch ONNX InferenceSession")
    if model.model.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Only CPUExecutionProvider is permitted")
    defaults = {k: v.default for k, v in inspect.signature(predict).parameters.items()
                if k not in ("audio_path", "model_or_model_path")}
    cpuinfo = Path("/proc/cpuinfo")
    cpu_model = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                      if line.startswith("model name")), "unknown") if cpuinfo.exists() else "unknown"
    sources = [ROOT / "pyproject.toml", ROOT / "uv.lock", ROOT / ".python-version",
               *sorted((ROOT / "experiments/basic_pitch").glob("*.py"))]
    metadata = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version, "platform": platform.platform(),
                "cpu_model": cpu_model, "cpu_count": os.cpu_count(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                "versions": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
                "model_path": str(path), "model_sha256": digest, "model_bytes": path.stat().st_size,
                "backend": model.model_type.name, "providers": model.model.get_providers(),
                "model_load_seconds": seconds, "predict_defaults": defaults,
                "onnx_threads": {"intra_op_num_threads": model.model.get_session_options().intra_op_num_threads,
                                 "inter_op_num_threads": model.model.get_session_options().inter_op_num_threads},
                "environment": {k: os.environ.get(k) for k in
                                ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                 "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")},
                "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
                "timing_scope": "predict(): audio loading + preprocessing + ONNX inference + postprocessing; excludes output checks/writes",
                "threshold_tuning": False, "onset_tolerance_seconds": .05}
    return model, metadata


def transcribe(model, audio_path, midi_path):
    start = time.perf_counter()
    outputs, midi, raw_events = predict(audio_path, model_or_model_path=model)
    seconds = time.perf_counter() - start
    for name, values in outputs.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite model output: {name}")
    events = []
    for start, end, pitch, amplitude, bends in raw_events:
        # Validate pitch before casting: a malformed fractional pitch must not be truncated.
        event = {"start": float(start), "end": float(end), "pitch": float(pitch),
                 "amplitude": float(amplitude),
                 "pitch_bends": None if bends is None else [float(b) for b in bends]}
        canonical_notes([event])
        event["pitch"] = int(pitch)
        events.append(event)
    events = canonical_notes(events)
    for instrument in midi.instruments:
        canonical_notes([{"start": float(n.start), "end": float(n.end),
                          "pitch": float(n.pitch), "velocity": float(n.velocity)}
                         for n in instrument.notes])
        if any(not np.isfinite(b.time) or not np.isfinite(b.pitch) for b in instrument.pitch_bends):
            raise ValueError("Nonfinite MIDI bend")
    midi.write(str(midi_path))
    parsed = pretty_midi.PrettyMIDI(str(midi_path))  # Empty MIDI is valid.
    parsed_notes = [{"start": n.start, "end": n.end, "pitch": n.pitch, "velocity": n.velocity}
                    for instrument in parsed.instruments for n in instrument.notes]
    canonical_notes(parsed_notes)
    roundtrip = evaluate(events, parsed_notes, tolerance=.005)
    if roundtrip["fp"] or roundtrip["fn"]:
        raise ValueError("Predicted MIDI/event round-trip mismatch")
    if any(abs(roundtrip["reference"][i]["end"] - roundtrip["predicted"][j]["end"]) > .005
           for i, j in roundtrip["matches"]):
        raise ValueError("Predicted MIDI/event offset mismatch")
    fingerprint = hashlib.sha256(json.dumps(events, sort_keys=True, separators=(",", ":"),
                                             allow_nan=False).encode()).hexdigest()
    return events, seconds, fingerprint


def run_smoke():
    """Run unmodified P0.1 script in a new cwd, preserving all previous artifacts."""
    run = new_run("smoke")
    script = ROOT / "experiments/basic_pitch/smoke_test.py"
    with (run / "smoke.log").open("w") as log:
        subprocess.run([sys.executable, str(script)], cwd=run, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    output = run / "artifacts/basic_pitch_smoke"
    report = json.loads((output / "report.json").read_text())
    if report["backend"] != "ONNX" or report["providers"] != ["CPUExecutionProvider"]:
        raise ValueError("Unexpected smoke backend")
    if report["model_sha256"] != MODEL_SHA256:
        raise ValueError("Unexpected smoke model")
    metrics = evaluate(report["expected_notes"], report["detected_notes"])
    pretty_midi.PrettyMIDI(str(output / "predicted.mid"))
    write_json(run / "metrics.json", metrics)
    write_json(run / "complete.json", {"audio": str(output / "reference.wav"),
                                       "audio_sha256": sha256(output / "reference.wav"),
                                       "script_sha256": sha256(script),
                                       "report_sha256": sha256(output / "report.json"),
                                       "metrics": metrics})
    print(f"SMOKE=PASS: {run}")
    return run


def smoke_input():
    runs = sorted(ARTIFACTS.glob("smoke-*/complete.json"))
    complete = runs[-1] if runs else run_smoke() / "complete.json"
    data = json.loads(complete.read_text())
    if data["script_sha256"] != sha256(ROOT / "experiments/basic_pitch/smoke_test.py"):
        raise ValueError("Cached smoke belongs to a different script version; run make smoke")
    audio = Path(data["audio"])
    if sha256(audio) != data["audio_sha256"]:
        raise ValueError("Smoke audio changed")
    report_path = audio.parent / "report.json"
    if data.get("report_sha256") != sha256(report_path):
        raise ValueError("Smoke report changed or provenance missing; run make smoke")
    report = json.loads(report_path.read_text())
    if evaluate(report["expected_notes"], report["detected_notes"]) != data["metrics"]:
        raise ValueError("Cached smoke truth/metrics differ from its report")
    data["complete_path"] = str(complete)
    data["complete_sha256"] = sha256(complete)
    return audio, data
