PYTHON := $(CURDIR)/.venv/bin/python
export CUDA_VISIBLE_DEVICES := -1

.PHONY: check smoke corpus qualify benchmark

check:
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -m compileall -q experiments/basic_pitch tests

smoke:
	$(PYTHON) -m experiments.basic_pitch.run_suite --smoke

corpus:
	$(PYTHON) -m experiments.basic_pitch.generate_corpus

qualify:
	$(PYTHON) -m experiments.basic_pitch.run_suite

benchmark:
	$(PYTHON) -m experiments.basic_pitch.benchmark
