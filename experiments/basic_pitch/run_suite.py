"""Run the fixed ten-case MIDI-P0.2 ONNX CPU qualification campaign."""

import argparse
import json
from pathlib import Path

from .evaluate import aggregate, evaluate
from .generate_corpus import generate_corpus, sha256, write_json
from .lab import ARTIFACTS, load_model, new_run, run_smoke, transcribe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ARTIFACTS / "corpus")
    parser.add_argument("--smoke", action="store_true", help="Run preserved P0.1 in a fresh directory")
    args = parser.parse_args()
    if args.smoke:
        run_smoke()
        return
    manifest = generate_corpus(args.corpus)
    run = new_run("qualify")
    model, metadata = load_model()  # Exactly one model instance for all ten cases.
    reports = []
    for position, case in enumerate(manifest["cases"]):
        case_id = case["case_id"]
        truth = json.loads((args.corpus / f"{case_id}.json").read_text())
        events, seconds, fingerprint = transcribe(model, args.corpus / f"{case_id}.wav",
                                                   run / f"{case_id}.predicted.mid")
        write_json(run / f"{case_id}.events.json", events)
        metrics = evaluate(truth["notes"], events)
        report = {"case_id": case_id, "description": case["description"], "metrics": metrics,
                  "duration_seconds": truth["duration_seconds"], "transcription_seconds": seconds,
                  "real_time_factor": seconds / truth["duration_seconds"],
                  "pass_kind": "first" if position == 0 else "warm",
                  "event_fingerprint": fingerprint, "reference_sha256": case["files"],
                  "predicted_midi_sha256": sha256(run / f"{case_id}.predicted.mid"),
                  "events_sha256": sha256(run / f"{case_id}.events.json")}
        write_json(run / f"{case_id}.metrics.json", report)
        reports.append(report)
        print(f"{case_id}: TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} F1={metrics['f1']:.4f}")
    metadata.update(corpus_path=str(args.corpus.resolve()),
                    corpus_manifest_sha256=sha256(args.corpus / "manifest.json"))
    summary = {"metadata": metadata, "cases": reports,
               "micro": aggregate(r["metrics"] for r in reports),
               "first_pass_seconds": reports[0]["transcription_seconds"],
               "warm_case_seconds": [r["transcription_seconds"] for r in reports[1:]],
               "pipeline_status": "PASS", "musical_quality_gate": "not defined; descriptive scores only"}
    write_json(run / "report.json", summary)
    print(f"QUALIFY=PASS: {run}")


if __name__ == "__main__":
    main()
