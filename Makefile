ifeq ($(OS),Windows_NT)
    PYTHON = .venv\Scripts\python.exe
    PIP    = .venv\Scripts\pip.exe
else
    PYTHON = .venv/bin/python3
    PIP    = .venv/bin/pip3
endif

.PHONY: init install install-dev freeze format test

init:
	python -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -r requirements-dev.txt

install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -r requirements-dev.txt

freeze:
	$(PIP) freeze > requirements.txt

format:
	$(PYTHON) -m black src
	$(PYTHON) -m isort src

test:
	$(PYTHON) -m pytest
