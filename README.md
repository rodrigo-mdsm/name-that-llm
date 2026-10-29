# Name That LLM

A portfolio project for the Kaggle competition **Name That LLM – Identify the Model Behind the Text**.

## Objective

The competition asks participants to identify which of 18 language models produced each anonymous text passage. The examples are authentic, self-contained responses to prompts on varied topics, including philosophy, science, mathematics, computer science, and creative writing. The challenge is to recognize stylistic patterns across unseen prompts and passages of varying lengths.

## Evaluation

Predictions are scored using **balanced accuracy**: the recall for each model is calculated, then averaged across all classes. This gives every model equal weight even when the number of examples per model differs. The public leaderboard may use a different model mix from the private leaderboard, which determines final placement.

## Target models

The competition accepts these 18 labels:

- OpenAI: `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`
- Google: `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`
- Anthropic: `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`
- Qwen: `qwen3.8-max`
- ZAI: `glm-5.3`, `glm-5.3-flash`
- Moonshot AI: `kimi-k3`

## Submission format

This is a Kaggle notebook competition. A submission must produce `submission.parquet` with `id` and `model` columns, containing exactly one valid prediction for each `id`, with no missing or duplicate values. The scoring environment has no internet access, and notebook runtime is limited to nine hours on either CPU or GPU. External data and pretrained models are allowed subject to the organizer's access, cost, and licensing requirements.

## Relevant rules

- Up to five submissions per day and up to two final submissions for judging.
- Teams may have up to five members.
- Competition data may only be used as permitted by the rules. Do not redistribute the data or include competition data files or examples in this repository.
- Winning solutions must be released under an Open Source Initiative-approved license that permits commercial use. Winners must also provide the code and documentation needed to reproduce their solution.

See the [official competition rules](https://www.kaggle.com/competitions/name-that-llm/rules) and [competition overview](https://www.kaggle.com/competitions/name-that-llm/overview) for the current terms and timeline.

## Prizes

Each of the top ten entries is eligible for a $5,000 prize, for a total prize pool of $50,000, subject to the official rules and eligibility verification.

## Repository contents

This repository is intended to document the solution approach and code. Competition data, generated submissions, and other local artifacts should not be published here.
