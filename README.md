# Hack Apertus Basel — Challenge Partner: Artificialy

`team name`

Template repository for [Hack Apertus](https://hackapertus.ch/) submissions.
Every project keeps the same layout, so organizers and judges find the same
things in the same place.

Submissions must use the v1.5 Apertus model family.
The submission must comply with the [HackApertus T&C](https://hackapertus.ch/terms-and-conditions) and the [model and challenge requirements](https://hackapertus.notion.site/basel-challenges-model-requirements)

## Our solution in short

Deterministic reading (PDF text layer, open-weights EasyOCR for scans, the Swiss QR-bill)
→ **Apertus v1.5** extracts the fields from the page images and text → deterministic checks
(check digits, arithmetic) → pay / not_pay by nine rules against the company database, each
decision with its reasons. Details, models and numbers: [technical_report.md](technical_report.md).

```shell
make install && make download-data
export LLM_NAME=swiss-ai/Apertus-v1.5-70B LLM_BASE_URL=... LLM_API_KEY=...
make predict          # data/test/*.pdf -> out/submission.csv, checked with utils/
make evaluate         # 60 dev invoices of train, scored with utils/ (MODE=rules: baseline)
make app              # optional web app: http://127.0.0.1:8765
```

Our code is in `src/invoice` (pipeline) and `src/webapp` (app); notes in `docs/`.

Example of the structured JSON built for one invoice (a training invoice, scanned):
[docs/example_structured.json](docs/example_structured.json) — invoice, supplier, customer,
line items, tax summary, totals, payment, validation, the evidence of every value and the raw OCR.
The structured JSON of all 200 test invoices is in [structured/test/](structured/test/), one file per
invoice (same name as the PDF); `uv run python -m invoice.structure --ocr ocr_output/test --pdfs
data/test --out structured/test` rebuilds it.

## 🎯 The Challenge

**To Pay, or Not to Pay, that is the question.**

Elsinore Research AG, a fictional company in Basel, receives invoices from its vendors in
German, French, Italian and English, as PDFs, scans and phone photos. Some of them must not
be paid. Your system reads each invoice and answers two questions:

1. **What does it say?** Return the fields a payment needs, as structured data.
2. **Do we pay it?** Answer `pay` or `not_pay`.

You receive 400 invoices with their answers, 200 without, and the company's records. Your
answers for the 200 go to Kaggle as one CSV file, and the leaderboard ranks them by how well
you read times how well you decide.

| Where | What you find there |
| --- | --- |
| [The competition on Kaggle](https://www.kaggle.com/competitions/hackapertus-artificialy) | The story, the data, the format of a submission, how it is scored, the rules and the leaderboard |
| [challenge_description.md](challenge_description.md) | The deliverables, and what we judge beyond the leaderboard |
| [discord](https://discord.com/channels/1496448433265840189/1576926102708949062) | The Artificialy's challenge discord. |

## 🔧 Resources & Tools

Check our resources & tools page for detailed information:
[Resources & Tools](https://hackapertus.notion.site/basel-resources-tools)

| Models           | URL                                      |
|------------------|------------------------------------------|
| Apertus v1.5 8B  | [huggingface.co/swiss-ai/Apertus-v1.5-8B](https://huggingface.co/swiss-ai/Apertus-v1.5-8B)  |
| Apertus v1.5 70B | [huggingface.co/swiss-ai/Apertus-v1.5-70B](https://huggingface.co/swiss-ai/Apertus-v1.5-70B) |

## The structure

Keep the files and directories as shown below — don't rename or move them.

| Path | What it is |
| --- | --- |
| `README.md` | The submission requirements |
| `technical_report.md` | The deeper write-up: architecture, evaluation, limitations |
| `challenge_description.md` | Complete Challenge description incl. deliverables |
| `LICENSE` | Apache-2.0 |
| `src/` | Your code |
| `utils/` | What we give you to start from: the model of an extraction and the scoring code |
| `tests/` | The tests of `utils/`, which `make test` runs |
| `pyproject.toml`, `uv.lock` | The Python environment, managed with [uv](https://docs.astral.sh/uv/) |
| `Makefile` | The commands; `make help` lists them |
| `data/` | The data of the competition, on your machine only: Git ignores it |

## Environment

- Include instructions for running the project in your technical report.
- Use the following environment variables:
```
LLM_NAME — name and version of the model
LLM_BASE_URL — endpoint base URL
LLM_API_KEY — your API key
```

## 📦 Submission Requirements & Deliverables

The submission must:
1. follow the template repo and include all prerequisite files and definitions
2. run end-to-end when judges try to run it

### Git repo (URL)
- Create your repo from this template (**Use this template**).
- Keep the layout as it is: don't rename or move its files.
- Set the repo to PUBLIC (Settings --> Collaborators --> Manage Visibility)
- Submit the URL of YOUR Git repo.

### Technical Report (pdf)
- Update [technical_report.md](technical_report.md) in this repository with all the details for your submission.
- Upload a pdf of your technical report to the root of the repo, named as `TeamName_Report.pdf`.
- Format: pdf, max. 6 pages w/o references
- Submit the pdf of the technical report.

### Demo video (URL)
- Max. 2 min demo video of your prototype
- Add the link to the **Demo** field at the top of [technical_report.md](technical_report.md)
- Submit the URL of the video.

### Pitch deck (pdf)
- Max. 10 slides

## Getting started

You need `make` and `curl`, which most machines have. If yours does not:

| System | How to get them |
| --- | --- |
| Debian, Ubuntu | `sudo apt install make curl` |
| macOS | `xcode-select --install` |
| Windows | Work inside [WSL](https://learn.microsoft.com/en-us/windows/wsl/install), then as on Ubuntu |

1. Click **Use this template** to create your own repository, and clone it.
2. Run `make install`. It installs [uv](https://docs.astral.sh/uv/) if you do not have it,
   then the environment into `.venv`. Add what you need with `uv add <package>`.
3. Join [the competition on Kaggle](https://www.kaggle.com/competitions/hackapertus-artificialy) and accept its rules. Then run `make download-data`, which
   downloads the data into `data/`. It needs [your Kaggle API token](#your-kaggle-api-token);
   without one, download the data from the competition's Data tab and unzip it into `data/`.
4. Write your code in `src/`. A module or a package you put there, and `utils`, can be
   imported from anywhere in the environment.
5. Score your answers on train with `make score`, then submit the ones for test on Kaggle.

### Your Kaggle API token

`make download-data` downloads the data with Kaggle's command line tool, which acts as your
Kaggle account and so needs a token of yours.

1. Open <https://www.kaggle.com/settings/api> and click **Generate New Token**, under
   **API**. Copy the token Kaggle shows.
2. Save it in the file the tool reads:

   ```shell
   mkdir -p ~/.kaggle
   echo "<your token>" > ~/.kaggle/access_token
   chmod 600 ~/.kaggle/access_token
   ```

   To keep it out of a file, set it in the terminal you work in instead:
   `export KAGGLE_API_TOKEN="<your token>"`.
3. Run `make download-data`.

The token is a password to your account: keep it out of your repository. If the download
answers `403 Forbidden`, your account has not joined the competition and accepted its rules.

## 🧰 Utilities

`utils/` holds the code Kaggle scores a submission with, so that you start from the model
of an answer instead of writing it, and measure yourself before you submit.

| Module | What it holds |
| --- | --- |
| `constants.py` | The columns of a submission, the values of a currency, a country and a decision, the fields that are scored and their weights |
| `models.py` | `InvoiceExtraction`, the model of an extraction, a prediction, a ground truth and the scores |
| `metric.py` | How a submission is read and scored |
| `score.py` | The command behind `make score` |
| `logging_setup.py` | `setup_logger`, the logging of a run: to the console, and to a file when you give it a directory |


### The model of an extraction

`InvoiceExtraction` is the extraction as a Pydantic model, with the fields and the types the
scoring reads.

```python
import pandas as pd

from utils.models import InvoiceExtraction

# What to ask the model for, as a JSON Schema.
schema = InvoiceExtraction.model_json_schema()

# Read an answer of the model; a value of the wrong type raises a ValidationError.
extraction = InvoiceExtraction.model_validate_json('{"number": "00015", "total": 204.31}')

# Write the rows of a submission. pandas doubles the quotes of the JSON for you.
row = {"id": "doc-0123456789ab", "extraction": extraction.model_dump_json(), "disposition": "pay"}
pd.DataFrame([row]).to_csv("submission.csv", index=False)
```

### Your scores on train

Kaggle returns one number per submission. On train you have the answers, so you can see
the two scores that number is made of.

```shell
make score PREDICTIONS=train_submission.csv
```

`train_submission.csv` is a file of your own, with the columns of `submission.csv` and your
predictions for invoices of train. Every invoice of train is scored, and one the file does
not hold scores 0. To score only the invoices the file holds, and so keep a part of train
aside, add `ONLY_SUBMITTED=true`. The command logs the extraction score, the
classification score and their product, and warns of the rows it
could not read. To see each value it could not read, run it with `-v`:
`uv run python -m utils.score -v train_submission.csv data/train.csv`.

## License

All Hack Apertus projects are open-sourced. Please check our Terms & Conditions for specific licensing details (6. What you build is open source): https://hackapertus.ch/terms-and-conditions

## Support

### FAQ
💡 https://hackapertus.ch/faq

### Contact

💬 In case you have questions, join the conversation on Discord. Alternatively, send an email to “hello@hackapertus.ch”.
