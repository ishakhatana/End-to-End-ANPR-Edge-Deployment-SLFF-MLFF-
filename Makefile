.PHONY: setup data eda test lint fmt docker-eda docker-test
PY ?= python3

setup:        ## install dev dependencies into the current environment
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install --no-deps -e .
data:         ## download datasets into ./datasets
	$(PY) -m anpr.data.download --data-root datasets
eda:          ## run the EDA into ./reports/eda
	$(PY) -m anpr.eda.run --data-root datasets --out reports/eda
test:
	$(PY) -m pytest
lint:
	ruff check . && black --check .
fmt:
	black . && ruff check --fix .
docker-eda:   ## everything in Docker, zero local setup
	docker compose run --rm eda
docker-test:
	docker compose run --rm tests
