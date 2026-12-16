PY ?= python
MODEL ?= qwen3:8b

.PHONY: setup test eval eval-fixture serve web

setup:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -r requirements-ml.txt
	$(PY) -m pip install -e . --no-deps
	cd web && npm install

test:
	$(PY) -m pytest
	cd web && npm test

eval-fixture:
	$(PY) -m ragfusion.eval --dry-fixture

eval:
	$(PY) scripts/fetch_data.py
	$(PY) -m ragfusion.eval --dataset scifact --seed 1337 --model $(MODEL)

serve:
	$(PY) -m uvicorn ragfusion.api:app --host 127.0.0.1 --port 8000

web:
	cd web && npm run dev
