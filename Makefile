PY := .venv/bin/python
VIZ_TESTS := $(wildcard viz/tests)
# Tests run with one BLAS thread, as the generate workers do: the test arrays are small, and waking BLAS
# threads for them cost more than the arithmetic (Phase 2 review). CI sets the same variables.
TEST_ENV := OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

.PHONY: setup lint test-fast check-fast check regression regression-record golden-record run data-smoke data-consistency data-sta-off exp-smoke demo demo-skel

# marker_tracking has no [project] table, so it is not installable: its tests run from its folder
# (pythonpath = ["."]) and only its requirements are installed. Torch and SKEL only with the licensed models.
# Pins match requirements.txt and CI, so the byte-exact regression holds on every Mac setup.
setup:
	python3.12 -m venv .venv
	$(PY) -m pip install -U pip
	if [ -d models/skel ]; then $(PY) -m pip install -r requirements.txt; fi
	$(PY) -m pip install -e calibrated_kabsch -r marker_tracking/requirements.txt \
		scipy==1.17.1 pandas==3.0.6 matplotlib==3.11.2 pytest==9.2.0 pytest-xdist==3.9.0 ruff==0.17.7 hypothesis
	if [ -d viz ]; then $(PY) -m pip install -e viz; fi

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

test-fast:
	$(TEST_ENV) $(PY) -m pytest -q -m "not slow" calibrated_kabsch/tests
	cd marker_tracking && $(TEST_ENV) ../$(PY) -m pytest -q
	if [ -n "$(VIZ_TESTS)" ]; then $(TEST_ENV) $(PY) -m pytest -q -m "not slow" viz/tests; fi

check-fast: lint test-fast

check: lint
	$(TEST_ENV) $(PY) -m pytest -q calibrated_kabsch/tests
	cd marker_tracking && $(TEST_ENV) ../$(PY) -m pytest -q
	if [ -n "$(VIZ_TESTS)" ]; then $(TEST_ENV) $(PY) -m pytest -q viz/tests; fi

regression:
	$(TEST_ENV) $(PY) -m pytest -q calibrated_kabsch/tests/regression

regression-record:
	$(PY) calibrated_kabsch/tests/regression/record.py

# Viewer payloads: viz/tests/viewers/test_golden.py. Re-record only after a deliberate change to a viewer.
golden-record:
	$(PY) viz/tests/viewers/record_golden.py

# One saved trial: numbers (calibrated_kabsch, default settings), then figures (knee_viz) from the run folder.
# make run TRIAL=<trial name> [RUN=<run name>]
RUN ?= oracle
run:
	@test -n "$(TRIAL)" || { echo 'usage: make run TRIAL=<trial name> [RUN=<run name>]'; exit 2; }
	$(PY) -m calibrated_kabsch run --trial $(TRIAL) --name $(RUN)
	$(PY) -m knee_viz report $(TRIAL)/$(RUN)

data-smoke:
	$(PY) -m calibrated_kabsch generate --config configs/datasets/smoke.json --overwrite

# M8c consistency variants (0, 0.5, 0.9; six holds): SKEL needs the licensed models in models/skel/.
data-consistency:
	for c in c00 c05 c09; do \
		$(PY) -m calibrated_kabsch generate --config configs/datasets/standin_pop64_$$c.json --overwrite || exit 1; \
		$(PY) -m calibrated_kabsch generate --config configs/datasets/skel_pop32_$$c.json --overwrite || exit 1; \
	done

# M8c STA-off diagnostic: skel_pop32_c00 with every artefact amplitude 0 (SKEL skinning is the only Kabsch error).
data-sta-off:
	$(PY) -m calibrated_kabsch generate --config configs/datasets/skel_pop32_sta_off.json --overwrite

exp-smoke: data-smoke
	$(PY) -m calibrated_kabsch compare --config configs/experiments/smoke.json

# Stand-in fallback for machines without the SKEL licence: a tiny end-to-end run (generate 16 stand-in bodies,
# learning files and the viewer, the runner with Kabsch, holds only, row A and the floor, then the dashboard).
# Every page label says STAND-IN DEMO; panels this run has no data for say "Not shown".
DEMO_NOTE := STAND-IN DEMO: stand-in bodies (not SKEL), the CI and no-licence fallback; tiny run (16 bodies, exam motion, K 0 to 2). Not the main result: make demo-skel.
demo:
	$(PY) -m calibrated_kabsch generate --config configs/datasets/standin_demo.json --overwrite
	$(PY) -m calibrated_kabsch learning --dataset output/calibrated_kabsch/datasets/standin_demo --holds 0 1 2
	$(PY) -m calibrated_kabsch.experiments run configs/experiments/demo.json
	$(PY) -m knee_viz dashboard --dataset standin_demo --e0 demo --coverage none --sta-off none --story none \
		--note "$(DEMO_NOTE)" --out outputs/viz/demo_standin.html $(OPEN)

# Main demo (needs the saved strict SKEL results of M13b and M14 on this machine): the dashboard from saved files
# only, no recompute. OPEN= builds the page without opening the browser (timing, CI).
OPEN ?= --open
SKEL_LEARNING := output/calibrated_kabsch/learning/skel_pop32_strict_c00
demo-skel:
	@test -d $(SKEL_LEARNING) -a -d outputs/experiments/e0_strict || { \
		echo 'make demo-skel needs the saved strict SKEL results ($(SKEL_LEARNING), outputs/experiments/e0_strict*).'; \
		echo 'Without the SKEL licence run make demo (stand-in fallback).'; exit 2; }
	$(PY) -m knee_viz dashboard --out outputs/viz/demo_skel.html $(OPEN)
