.PHONY: help uv install download-data lint format test score ocr predict evaluate check-submission app
export PATH := $(HOME)/.local/bin:$(PATH)
COMPETITION ?= hackapertus-artificialy
GROUND_TRUTHS ?= data/train.csv
PREDICTIONS ?= train_submission.csv
ONLY_SUBMITTED ?= false

help: # list the commands
	@awk -F ':.*# ' '/^[a-z-]+:.*# /{printf "%-14s %s\n", $$1, $$2}' Makefile

uv: # install uv, unless it is there
	@command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

install: uv # install the dependencies into .venv
	uv sync

download-data: # download the data of the competition from Kaggle into data/
	uv run kaggle competitions download $(COMPETITION) -p data
	uv run python -m zipfile -e data/$(COMPETITION).zip data
	rm data/$(COMPETITION).zip

lint: # check the code with ruff
	uv run ruff check

format: # format the code with ruff
	uv run ruff format

test: # run the tests of utils/, and yours if you add them to tests/
	uv run pytest tests

score: # score your train PREDICTIONS, against train's GROUND_TRUTHS; ONLY_SUBMITTED=true leaves out the invoices you did not predict
	uv run python -m utils.score "$(PREDICTIONS)" "$(GROUND_TRUTHS)" $(if $(filter true,$(ONLY_SUBMITTED)),--only-submitted)

# ---- our pipeline (see technical_report.md) ---------------------------------------------
SPLIT ?= test
MODE ?= apertus

ocr: # OCR the PDFs of data/$(SPLIT) into ocr_output/$(SPLIT) (resumes where it stopped)
	uv run python -m invoice.ocr data/$(SPLIT) ocr_output/$(SPLIT)

predict: # PDFs -> out/submission.csv with Apertus (needs LLM_NAME, LLM_BASE_URL, LLM_API_KEY)
	uv run python -m invoice.pipeline --split test --mode $(MODE)

evaluate: # dev split of train (60 invoices), scored with the organisers' scorer; MODE=rules for the baseline
	uv run python -m invoice.pipeline --split train --ids docs/splits/dev_ids.txt --mode $(MODE) --score --out out/dev_$(MODE).csv

check-submission: # read out/submission.csv back with the organisers' reader
	uv run python -m invoice.submission check out/submission.csv

app: # the local web app: upload invoices, follow each stage, download the validated JSON
	uv run python -m webapp.server
