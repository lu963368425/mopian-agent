PYTHON ?= .venv/bin/python
RUN ?= run-$(shell git rev-parse --short HEAD 2>/dev/null || echo local)
WORKERS ?= 4
PROFILE ?= both
BEFORE ?= $(RUN)/visual
AFTER ?= $(RUN)/hybrid
OUT ?= $(RUN)-report

.PHONY: eval-help eval-prepare eval-run eval-report eval-check eval-paired eval-test
eval-help:
	$(PYTHON) -m eval --help

.PHONY: performance performance-report
performance:
	PYTHON_DOTENV_DISABLED=1 $(PYTHON) -B -m eval.performance

performance-report:
	$(PYTHON) -B -m eval.performance_report --output docs/p0-report.html

.PHONY: storage-plan storage-clean
storage-plan:
	$(PYTHON) -B scripts/storage_cleanup.py

storage-clean:
	$(PYTHON) -B scripts/storage_cleanup.py --apply

.PHONY: export-marketing export-ads
export-marketing:
	$(PYTHON) -B scripts/report_bundle.py marketing-release

export-ads:
	$(PYTHON) -B scripts/report_bundle.py ad-verified

eval-prepare:
	$(PYTHON) -m eval prepare

eval-run: eval-prepare
	$(PYTHON) -m eval run "$(RUN)" --profile "$(PROFILE)" --workers "$(WORKERS)"

eval-report:
	$(PYTHON) -m eval compare "$(BEFORE)" "$(AFTER)" --out "$(OUT)"

eval-check:
	$(PYTHON) -m eval compare "$(BEFORE)" "$(AFTER)" --out "$(OUT)" --check

eval-paired: eval-run
	$(MAKE) eval-check

eval-test:
	PYTHON_DOTENV_DISABLED=1 $(PYTHON) -m pytest -q tests/test_eval_regression.py tests/test_eval_calibration.py tests/test_multimodal_quality.py

.PHONY: demo-up demo-test demo-down
demo-up:
	docker compose up --build -d --wait --wait-timeout 1800

demo-test: demo-up
	@for kind in bottle speaker tote; do \
		docker compose exec -T studio python -m scripts.smoke_demo --kind $$kind || exit 1; \
	done

demo-down:
	docker compose down
