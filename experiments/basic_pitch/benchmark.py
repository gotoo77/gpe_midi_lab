"""Six identical smoke-audio passes: first pass plus five warm passes."""

import json
import statistics

import soundfile as sf

from .evaluate import evaluate
from .generate_corpus import sha256, write_json
from .lab import load_model, new_run, smoke_input, transcribe


def main():
    audio, smoke = smoke_input()
    run = new_run("benchmark")
    model, metadata = load_model()
    passes = []
    duration = sf.info(audio).duration
    for index in range(6):
        midi_path = run / f"pass-{index + 1}.mid"
        events, seconds, fingerprint = transcribe(model, audio, midi_path)
        write_json(run / f"pass-{index + 1}.events.json", events)
        passes.append({"pass": index + 1, "kind": "first" if index == 0 else "warm",
                       "seconds": seconds, "real_time_factor": seconds / duration,
                       "fingerprint": fingerprint, "midi_sha256": sha256(midi_path),
                       "metrics": evaluate(smoke["metrics"]["reference"], events)})
    fingerprints = [p["fingerprint"] for p in passes]
    warm = [p["seconds"] for p in passes[1:]]
    identical = len(set(fingerprints)) == 1
    report = {"metadata": metadata, "audio_path": str(audio), "audio_sha256": sha256(audio),
              "smoke_provenance": {k: v for k, v in smoke.items() if k != "metrics"},
              "audio_duration_seconds": duration, "passes": passes,
              "first_run_seconds": passes[0]["seconds"], "warm_runs_seconds": warm,
              "warm_median_seconds": statistics.median(warm), "warm_min_seconds": min(warm),
              "warm_max_seconds": max(warm), "warm_median_rtf": statistics.median(warm) / duration,
              "identical_predictions": identical, "prediction_fingerprints": fingerprints,
              "pipeline_status": "PASS" if identical else "FAIL"}
    write_json(run / "report.json", report)
    print(json.dumps({k: report[k] for k in ("first_run_seconds", "warm_median_seconds",
                                            "warm_min_seconds", "warm_max_seconds",
                                            "warm_median_rtf", "identical_predictions")}, indent=2))
    if not identical:
        raise ValueError(f"Event fingerprints differ; report preserved: {run}")
    print(f"BENCHMARK=PASS: {run}")


if __name__ == "__main__":
    main()
