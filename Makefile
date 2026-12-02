# Every target runs the same python commands that README lists.
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python
else
PY ?= .venv/bin/python
endif
AS ?= E-0005

.PHONY: install run test guards lint chat eval report

install:
	python -m venv .venv
	$(PY) -m pip install -r requirements.txt

# no API key and no search models needed
test:
	$(PY) -m pytest -q

guards:
	$(PY) scripts/check_guards.py

lint:
	$(PY) main.py lint

# these need OPENROUTER_API_KEY in .env; the first run downloads about 2.7 GB of search models
run: chat

chat:
	$(PY) main.py --as $(AS)

eval:
	$(PY) main.py eval

# make report RUN=evals/results/final_2026-12-02
report:
	$(PY) main.py report $(RUN)
