# 1. Challenge Overview

## Challenge Title

To Pay, or Not to Pay, that is the question

## Sector / Domain

Document information extraction and validation in financial domain

## Summary (2-sentences)

Teams build a system on Apertus that reads the invoices a company receives, in four languages and as PDFs, scans or phone photos, and decides for each one whether to pay it.
A Kaggle leaderboard ranks them on how well they read and how well they decide, and we also judge how the system was built.

## Context and Background

Elsinore Research AG, a fictional company in Basel, receives a huge number of invoices from vendors.
Until now, for each invoice an employee decided whether to pay it or hold it for manual inspection. The employee has left, and the company wants to automate this process.

Invoices arrive in German, French, Italian and English, as generated PDFs, scans or phone photos, and some of them must not be paid.
Which ones, and why, is for the teams to find: the training data shows which invoices were refused, not the reason.

The system must extract the fields as printed and return a single `pay` / `not_pay` decision. Data is sensitive and multilingual, so it runs on-prem on Apertus. Invoices are generated synthetically so the dataset is reproducible and shared.

## Problem Description

The problem: Every month the accounts-payable team receives a large volume of vendor invoices, in several languages and several formats. Some arrive as clean digital PDFs; others as scans or phone photos. Add to that the reality of invoice data: some invoices carry clerical errors, and some are attempts at fraud. Spotting these by eye is slow, and a single missed error can mean paying something that should have been blocked.

The goal: The company wants to automate the triage: read each incoming invoice, extract what it says, and decide whether it is safe to pay automatically or whether it must be held for a human. 

The constraint: Invoice data is sensitive and multilingual, so the solution must run on-premises. Apertus is the choice.

The challenge: For the purposes of the event, we generate the invoices synthetically. That lets us control the composition, reproduce the dataset exactly, and distribute the same input to every team, while still including the realistic errors and fraud signals that real accounts-payable work involves.

## Main Objective

Each participant should focus on:
- understanding data composition: which invoices were paid, which were refused, and why
- extract the information each invoice prints, as a JSON object of the published schema
- validate the extracted information against what the company knows. To take these decisions, participants need to interact with the company database, which comes with the data
- take a decision on what to do with the invoice.

The final output `submission.csv` must include, for each invoice of the test set, the extracted JSON object + the decision `pay` | `not_pay`

# 2. Resources, Tools & Support

## Datasets (type, format, access)

Type: synthetic invoices from a controlled fictional world; all fictional/non-payable.

Format: one PDF file per invoice, which is a generated PDF, a scan or a phone photo. The answers are a CSV file.
Additionally, a structured reference file: a dump of the company db, as an SQLite file.

Access: on Kaggle, at https://www.kaggle.com/competitions/hackapertus-artificialy, two splits:
- train (400 invoices + their answers). This data is used by individual teams for internal evaluations, few shot prompting or for post-training.
- test (200 invoices only). This data is used for the evaluation. One half populates the public leaderboard, visible during the challenge.
The other half will be used at the end of the event for the private leaderboard, which is the final one. The two halves are provided in a merged state, and teams will not be able to distinguish which sample belongs to which half.
The public score is shown during the hackathon, the private one is disclosed at the end of the event.

## Available APIs & Services

Offline, on Kaggle.
The only interface is the submission file + published schema.
Teams submit their solutions at https://www.kaggle.com/competitions/hackapertus-artificialy and see a live score on the public leaderboard, up to the number of submissions a day its rules state.
The evaluation script runs on Kaggle, against the private ground truth.

## Supporting Materials

Minimalistic: the JSON Schema of the expected extraction, as well as the schema of the tables available in the db dump.

# 3. Technical Preferences

## Preferred Programming Languages / Frameworks

Python, open-source libraries

## Recommended Platforms

- Visual Studio Code
- uv package manager
- Python

## Specific AI Models

Apertus 1.5 8B or 70B

## Model Sources

Apertus v1.5 (8B or 70B) from Hugging Face (huggingface.co/swiss-ai), accessed via the CSCS / Keera Gateway.

Check the specific model requirements here:
https://hackapertus.notion.site/basel-challenges-model-requirements

# 4. Outputs & Evaluation

## Expected Outputs

- submission.csv, submitted on Kaggle: for each invoice of the test set, the extracted JSON object and the decision label
- Source code, test results including the tested artefacts in a public Git repository based on template: https://github.com/HackApertus/basel-artificialy
- URL Hugging Face hub in case models are produced (e.g. fine-tuned models)
- Technical report (max. 6 pages, pdf): architecture and data flow showing that no data leaves the on-premises environment, the guardrail and context-restriction patterns used, and a list of every model used (development and runtime) with version
- Short demo video (max. 2 min)
- Pitch deck (max. 10 slides, pdf)

## Success Criteria

We expect teams to implement solutions that:
- achieve high extraction accuracy across languages, layouts, and capture quality;
- correctly validates of the extracted fields and the payment decision.

The message we want to convey: LLMs do an impressive job on documents, but a real production AP system needs high reliability, to be enforced with deterministic and verifiable processes.

## Evaluation Criteria

The leaderboard evaluation has two main components:

1. Extraction accuracy: per-field correctness of the extracted values, judged against what the invoice prints. A field is right or wrong, and the fields a payment depends on most weigh more.
2. Decision correctness: whether the `pay` or `not_pay` decision is right, as a balanced accuracy over the invoices to pay and the invoices to refuse.

The leaderboard ranks teams by the product of the two, so a system needs both: one that reads every field and pays every invoice gets half the score.

The extraction is judged against the printed values, and a team never corrects one. For example, in case an invoice reports a wrong total, the wrong total is the right extraction; whether to pay that invoice is the other question.

Teams are evaluated on the test split, which is delivered as invoices only (no answers). Teams submit a single CSV file of predictions covering the whole split. From this set the organizer selects two secret, balanced subsets:

- public: scored live during the event (a feedback leaderboard);
- private: scored at the end for the final leaderboard.

The membership of each subset is not disclosed, so teams cannot know which inputs are ranked live vs. final, nor tune to a specific subset.

Beyond the numbers, the leaderboard is not the whole story. We also weigh how the solution was built:

- Apertus gives the answers: they come from a model of the Apertus family.
- Reproducibility and automation: running the pipeline again gives the same submission, from the PDF files to the CSV file with no manual step.
- Evaluation procedure: how the team measured progress: the experiments they ran, how they tracked them, and how they moved from a baseline to a more advanced solution. This is the process that makes a real system succeed and mitigates its risk, the most important metric.
- Project structure and code quality: the codebase is readable, maintainable, and engineered rather than hacked together (with exceptions due to time constraints). 
- Trade-offs and decision-making: the judgement shown in what to optimize, what to leave out, and how to reason about the choices made.

# 5. Ethics & Compliance

## Ethical Guidelines

No guidelines needed. The data provided is synthetically generated from a ficticious world, moreover, it will be open-sourced

## Legal & Compliance Requirements

No legal or compliance requirements necessary as the data is synthetically generated from a ficticious world, moreover, it will be open-sourced.
