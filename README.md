# recognizer-ai

Sequential batch analyzer for drilled rock material images. The app sends images to a custom OpenAI-compatible server through the Chat Completions API and writes one JSON analysis file per image.

## Requirements

- Homebrew Python available as `python3.14`
- `uv`
- OpenAI-compatible server that supports `POST /v1/chat/completions` with image inputs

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

Create the prompt files configured by `paths.instruction_files`, normally:

```text
input/instructions/system.md
```

Prompt files are injected into each request in the same order they appear in `config.toml`, alongside the image. The prompts should instruct the model to return valid JSON. The application validates JSON syntax but does not enforce a material schema.

## Run

```bash
uv run recognizer-ai run --config config.toml
```

The app processes images sequentially in sorted order. Existing output files are skipped by default. To regenerate them:

```bash
uv run recognizer-ai run --config config.toml --overwrite
```

Disable the progress bar explicitly:

```bash
uv run recognizer-ai run --config config.toml --no-progress
```

Run in detached non-interactive mode:

```bash
uv run recognizer-ai run --config config.toml --detached
```

Default mode is interactive: it shows a progress bar plus timestamped per-image messages. Detached mode suppresses per-image console messages and writes run details to the log file in the output directory.

## Outputs

For an input file named `sample.jpg`, the output is:

```text
output/sample.jpg-анализ.json
```

Only the parsed model answer is saved. If one image fails or returns invalid JSON, the app continues with the next image and exits with a nonzero status at the end.

Errors and debug details are written to:

```text
output/recognizer-ai.log
```

For invalid JSON responses, the log includes the raw assistant response.

## Context

Context is configured in `config.toml`. When enabled, each request includes the last successful analyses from the same run, limited by `context.last_results_limit`. Set `context.enabled = false` to disable it completely.
