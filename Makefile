.PHONY: help install test eval eval-clickhouse gate demo-bugs demo-fixed prefilter dataset opik eval-current eval-current-live clean

help:
	@echo "make install     - install dependencies (optional; the repo runs stdlib-only)"
	@echo "make test        - unit tests for the metrics and instrumentation"
	@echo "make eval        - run the Step 1 evaluation, write artifacts/"
	@echo "make eval-clickhouse - evaluate traces fetched from ClickHouse"
	@echo "make gate        - run the CI gate exactly as CI runs it"
	@echo "make demo-bugs   - run with both known defects ON (the gate should go RED)"
	@echo "make demo-fixed  - run with both defects OFF   (the gate should go GREEN)"
	@echo "make prefilter   - run in production mode: semantic pre-filter routes the judge"
	@echo "make dataset     - print the golden dataset as JSON"
	@echo "make opik        - push the dataset and run through opik.evaluation.evaluate()"
	@echo "make eval-current - deterministic correctness checks for the current agents"
	@echo "make eval-current-live - live Ollama intent checks with LangSmith output"

install:
	pip install -r requirements.txt

test:
	python -m pytest eval/tests -q

eval:
	python -m eval.run_step1_eval

eval-clickhouse:
	python -m eval.run_step1_eval --clickhouse

gate:
	python -m pytest eval/ci -q

demo-bugs:
	SEQUENCE_BUG_ENABLED=1 FABRICATION_BUG_ENABLED=1 python -m eval.run_step1_eval || true
	@echo ""
	@echo "^ Expected: exact_match, tool_call_correctness and tool_input_groundedness all below threshold."

demo-fixed:
	SEQUENCE_BUG_ENABLED=0 FABRICATION_BUG_ENABLED=0 python -m eval.run_step1_eval

prefilter:
	python -m eval.run_step1_eval --prefilter 0.92

dataset:
	python -m eval.datasets.step1_golden_dataset

opik:
	python -m eval.run_step1_eval --opik

clean:
	rm -rf artifacts/*.json artifacts/*.md artifacts/*.html .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
eval-current:
	python -m pytest eval/current_agents

eval-current-live:
	powershell -NoProfile -Command "$$env:RUN_LIVE_AGENT_EVALS='1'; python -m pytest eval/current_agents/test_live_intent_eval.py --langsmith-output"
