OS := $(shell uname -s)

ifeq ($(OS),Windows_NT)
    ACTIVATE = .venv\Scripts\activate
else
    ACTIVATE = . .venv/bin/activate
endif

init:
    python -m venv .venv
    $(ACTIVATE) && pip install --upgrade pip && pip install -r requirements.txt

install:
    $(ACTIVATE) && pip install -r requirements.txt

freeze:
    $(ACTIVATE) && pip freeze > requirements.txt

format:
    $(ACTIVATE) && black src && isort src

test:
    $(ACTIVATE) && pytest
