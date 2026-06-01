# shlam-ai-recognizer

Sequential batch analyzer for drilled rock material images. The app sends images to a custom OpenAI-compatible server through the Responses API and writes one JSON analysis file per image.

## Requirements

- Homebrew Python available as `python3.14`
- `uv`
- OpenAI-compatible server that supports `POST /v1/responses` with image inputs

## Setup

```bash
uv sync --python python3.14
cp .env.example .env
cp config.example.toml config.toml
```

Set `OPENAI_API_KEY` in `.env`, then edit `config.toml` with your server URL and model.

## Inputs

Place images in:

```text
input/images
```

Create the system prompt configured by `paths.instruction_file`, normally:

```text
input/instructions/system.md
```

The prompt should instruct the model to return valid JSON. The application validates JSON syntax but does not enforce a material schema.

## Run

```bash
uv run shlam-ai-recognizer run --config config.toml
```

The app processes images sequentially in sorted order. Existing output files are skipped by default. To regenerate them:

```bash
uv run shlam-ai-recognizer run --config config.toml --overwrite
```

Disable the progress bar explicitly:

```bash
uv run shlam-ai-recognizer run --config config.toml --no-progress
```

## Outputs

For an input file named `sample.jpg`, the output is:

```text
output/sample.jpg-анализ.json
```

Only the parsed model answer is saved. If one image fails or returns invalid JSON, the app continues with the next image and exits with a nonzero status at the end.

## Context

Context is configured in `config.toml`. When enabled, each request includes the last successful analyses from the same run, limited by `context.last_results_limit`. Set `context.enabled = false` to disable it completely.
