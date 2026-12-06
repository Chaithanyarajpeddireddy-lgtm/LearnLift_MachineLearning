.PHONY: install dev test cov lint audit docker-build

PYTHON ?= python

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

dev:
	FLASK_DEBUG=true LL_DEV=1 $(PYTHON) app.py

lint:
	$(PYTHON) -m ruff check learnlift tests app.py train.py scripts

test:
	$(PYTHON) -m pytest -v -m "not e2e"

cov:
	$(PYTHON) -m pytest --cov=learnlift/web --cov-report=term-missing -m "not e2e"

audit:
	$(PYTHON) -m pip_audit

docker-build:
	docker build -t learnlift-ml .
