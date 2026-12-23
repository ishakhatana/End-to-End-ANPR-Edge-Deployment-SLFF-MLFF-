.PHONY: evaluate infer setup setup-train data data-extras eda train test lint fmt typecheck pylint cov check docker-eda docker-test
PY ?= python3

setup:        ## install dev dependencies into the current environment
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install --no-deps -e .
setup-train:  ## add Task 2 deps (CPU torch wheels)
	$(PY) -m pip install -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cpu
train:        ## Task 2: train OCR, plate and vehicle detectors, export ONNX
	bash scripts/train_all.sh
data:         ## download datasets into ./datasets
	$(PY) -m anpr.data.download --data-root datasets
data-extras:  ## download the two CC0 detector-only plate sources (plate detector v2)
	$(PY) -m anpr.data.download --data-root datasets --sources kedarsai_plates deepakat002_highway
eda:          ## run the EDA into ./reports/eda
	$(PY) -m anpr.eda.run --data-root datasets --out reports/eda
test:
	$(PY) -m pytest
lint:         ## ruff (style, imports, docstrings, annotations) + black
	ruff check . && black --check .
typecheck:    ## mypy static type check (anpr, scripts, tests)
	mypy
pylint:       ## pylint on the package and scripts (fails under 9.5/10)
	pylint anpr scripts
cov:          ## tests with a coverage report (fails under 80%)
	$(PY) -m pytest --cov=anpr --cov-report=term-missing:skip-covered --cov-fail-under=80
check: lint typecheck pylint cov  ## every quality gate CI runs
fmt:
	black . && ruff check --fix .
evaluate:     ## Task 3 end to end with the committed checkpoints (download, EDA tables, eval, figures)
	bash scripts/run_evaluation.sh
infer:        ## annotate every image in ./input -> reports/infer
	$(PY) -m anpr.models.infer input --out reports/infer
docker-eda:   ## everything in Docker, zero local setup
	docker compose run --rm eda
docker-test:
	docker compose run --rm tests
