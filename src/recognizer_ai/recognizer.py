from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
from json import JSONDecodeError
import mimetypes
import os
from pathlib import Path
import re
import sys
import traceback
from typing import Any, Protocol

from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

from .config import AppConfig


OUTPUT_SUFFIX = "-анализ.json"
LOG_FILE_NAME = "recognizer-ai.log"
FENCED_JSON_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class MessageProtocol(Protocol):
    content: str | None


class ChoiceProtocol(Protocol):
    message: MessageProtocol
    finish_reason: str | None


class ResponseProtocol(Protocol):
    choices: Sequence[ChoiceProtocol]


class CompletionsProtocol(Protocol):
    def create(self, **kwargs: Any) -> ResponseProtocol: ...


class ChatProtocol(Protocol):
    completions: CompletionsProtocol


class ClientProtocol(Protocol):
    chat: ChatProtocol


@dataclass(frozen=True)
class ImageResult:
    image: Path
    output: Path
    status: str
    error: str | None = None
    debug: str | None = None


@dataclass(frozen=True)
class BatchResult:
    results: list[ImageResult]
    log_file: Path | None = None

    @property
    def failed_count(self) -> int:
        return sum(1 for result in self.results if result.status == "failed")

    @property
    def exit_code(self) -> int:
        return 1 if self.failed_count else 0


def build_client(config: AppConfig) -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env or the environment.")

    return OpenAI(
        api_key=api_key,
        base_url=config.server.base_url,
        timeout=config.server.timeout_seconds,
        max_retries=config.server.max_retries,
    )


def run_batch(
    config: AppConfig,
    *,
    overwrite: bool = False,
    no_progress: bool = False,
    detached: bool = False,
    client_factory: Callable[[AppConfig], ClientProtocol] = build_client,
    console: Console | None = None,
) -> BatchResult:
    console = console or Console(stderr=True)
    _validate_inputs(config)
    config.paths.output_dir.mkdir(parents=True, exist_ok=True)
    log_file = config.paths.output_dir / LOG_FILE_NAME
    _write_log(log_file, "Run started")
    _write_log(log_file, f"Images directory: {config.paths.images_dir}")
    _write_log(log_file, f"Output directory: {config.paths.output_dir}")
    _write_log(log_file, f"Model: {config.server.model}")

    prompt_texts = _read_prompt_files(config.paths.instruction_files)

    images = discover_images(config.paths.images_dir, config.processing.supported_extensions)
    if not images:
        message = f"No supported images found in {config.paths.images_dir}"
        _write_log(log_file, message)
        if not detached:
            console.print(message)
        return BatchResult(results=[], log_file=log_file)

    client = client_factory(config)
    previous_answers: list[Any] = []
    results: list[ImageResult] = []

    use_progress = not detached and not no_progress and console.is_terminal
    if use_progress:
        progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        )
        with progress:
            task_id = progress.add_task("Analyzing images", total=len(images))
            for image in images:
                progress.console.print(
                    f"{_time_marker()} [{len(results) + 1}/{len(images)}] {image.name}"
                )
                result = _process_one(
                    config,
                    client,
                    prompt_texts,
                    image,
                    previous_answers,
                    overwrite=overwrite,
                )
                _record_result(result, previous_answers, results, log_file=log_file)
                _print_interactive_result(progress.console, result, log_file)
                progress.advance(task_id)
    else:
        for index, image in enumerate(images, start=1):
            if not detached:
                console.print(f"{_time_marker()} [{index}/{len(images)}] {image.name}")
            result = _process_one(
                config,
                client,
                prompt_texts,
                image,
                previous_answers,
                overwrite=overwrite,
            )
            _record_result(result, previous_answers, results, log_file=log_file)
            if not detached:
                _print_interactive_result(console, result, log_file)

    _write_log(log_file, _summary_line(results))
    return BatchResult(results=results, log_file=log_file)


def discover_images(images_dir: Path, supported_extensions: Sequence[str]) -> list[Path]:
    extensions = {extension.lower() for extension in supported_extensions}
    return sorted(
        (
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
        ),
        key=lambda path: path.name.casefold(),
    )


def output_path_for(output_dir: Path, image: Path) -> Path:
    return output_dir / f"{image.stem}{OUTPUT_SUFFIX}"


def _validate_inputs(config: AppConfig) -> None:
    if not config.paths.images_dir.exists():
        raise RuntimeError(f"Images directory does not exist: {config.paths.images_dir}")
    if not config.paths.images_dir.is_dir():
        raise RuntimeError(f"Images path is not a directory: {config.paths.images_dir}")
    for prompt_file in config.paths.instruction_files:
        if not prompt_file.exists():
            raise RuntimeError(f"Instruction file does not exist: {prompt_file}")
        if not prompt_file.is_file():
            raise RuntimeError(f"Instruction path is not a file: {prompt_file}")


def _process_one(
    config: AppConfig,
    client: ClientProtocol,
    prompt_texts: Sequence[str],
    image: Path,
    previous_answers: Sequence[Any],
    *,
    overwrite: bool,
) -> ImageResult:
    output_path = output_path_for(config.paths.output_dir, image)
    if output_path.exists() and config.processing.skip_existing and not overwrite:
        return ImageResult(image=image, output=output_path, status="skipped")

    try:
        payload = _build_input_content(config, prompt_texts, image, previous_answers)
        request = _chat_completion_request(config, payload)
        response = client.chat.completions.create(
            **request,
        )
        finish_reason = _finish_reason(response)
        if finish_reason == "length":
            return ImageResult(
                image=image,
                output=output_path,
                status="failed",
                error=(
                    "Response was truncated by the server/model token limit "
                    "(finish_reason=length). Increase server.max_tokens in config.toml."
                ),
                debug=_response_debug(response),
            )
        answer_text = _completion_content(response)
        try:
            answer = parse_json_answer(answer_text)
        except JSONDecodeError as exc:
            return ImageResult(
                image=image,
                output=output_path,
                status="failed",
                error=f"Invalid JSON response: {exc}. Response preview: {_preview(answer_text)}",
                debug=_response_debug(response),
            )
        output_path.write_text(
            json.dumps(answer, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return ImageResult(image=image, output=output_path, status="processed")
    except Exception as exc:  # noqa: BLE001 - batch mode must continue after per-image failures.
        return ImageResult(
            image=image,
            output=output_path,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            debug=traceback.format_exc(),
        )


def _chat_completion_request(
    config: AppConfig,
    payload: list[dict[str, Any]],
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model": config.server.model,
        "messages": [
            {"role": "user", "content": payload},
        ],
    }

    if config.server.max_tokens is not None:
        request["max_tokens"] = config.server.max_tokens
    if config.server.temperature is not None:
        request["temperature"] = config.server.temperature
    if config.server.response_format_json:
        request["response_format"] = {"type": "json_object"}

    return request


def _build_input_content(
    config: AppConfig,
    prompt_texts: Sequence[str],
    image: Path,
    previous_answers: Sequence[Any],
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt_text} for prompt_text in prompt_texts
    ]

    context = _context_payload(config, previous_answers)
    if context is not None:
        content.append({"type": "text", "text": context})

    content.append({"type": "image_url", "image_url": {"url": _image_data_url(image)}})
    return content


def _read_prompt_files(prompt_files: Sequence[Path]) -> list[str]:
    prompt_texts: list[str] = []
    for prompt_file in prompt_files:
        prompt_text = prompt_file.read_text(encoding="utf-8").strip()
        if not prompt_text:
            raise RuntimeError(f"Instruction file is empty: {prompt_file}")
        prompt_texts.append(prompt_text)
    return prompt_texts


def parse_json_answer(answer_text: str) -> Any:
    text = answer_text.strip()
    fenced = FENCED_JSON_RE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    return json.loads(text)


def _completion_content(response: ResponseProtocol) -> str:
    if not response.choices:
        raise RuntimeError("Chat completions response did not include any choices")

    content = response.choices[0].message.content
    if content is None:
        raise RuntimeError("Chat completions response message did not include text content")

    return content


def _finish_reason(response: ResponseProtocol) -> str | None:
    if not response.choices:
        return None
    return getattr(response.choices[0], "finish_reason", None)


def _response_debug(response: ResponseProtocol) -> str:
    try:
        answer_text = _completion_content(response)
    except RuntimeError as exc:
        return f"Could not read assistant response: {exc}"

    return f"Raw assistant response:\n{answer_text}"


def _context_payload(config: AppConfig, previous_answers: Sequence[Any]) -> str | None:
    if not config.context.enabled or config.context.last_results_limit == 0 or not previous_answers:
        return None
    limited = list(previous_answers[-config.context.last_results_limit :])
    return (
        "Previous successful analyses from this run are provided as context. "
        "Use them only when they help keep terminology consistent:\n"
        f"{json.dumps(limited, ensure_ascii=False)}"
    )


def _image_data_url(image: Path) -> str:
    mime_type, _encoding = mimetypes.guess_type(image.name)
    if mime_type is None or not mime_type.startswith("image/"):
        raise RuntimeError(f"Cannot determine image MIME type for {image}")

    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _record_result(
    result: ImageResult,
    previous_answers: list[Any],
    results: list[ImageResult],
    *,
    log_file: Path,
) -> None:
    results.append(result)
    _write_result_log(log_file, result)
    if result.status != "processed":
        return
    try:
        previous_answers.append(json.loads(result.output.read_text(encoding="utf-8")))
    except json.JSONDecodeError:
        message = f"Could not reload output JSON for context: {result.output}"
        _write_log(log_file, message)
        print(message, file=sys.stderr)


def _print_interactive_result(console: Console, result: ImageResult, log_file: Path) -> None:
    if result.status == "processed":
        console.print(f"{_time_marker()} OK {result.image.name} -> {result.output}")
    elif result.status == "skipped":
        console.print(f"{_time_marker()} SKIP {result.image.name} -> {result.output}")
    else:
        console.print(f"{_time_marker()} FAILED {result.image.name}: {result.error}")
        console.print(f"{_time_marker()} See log: {log_file}")


def _write_result_log(log_file: Path, result: ImageResult) -> None:
    if result.status == "processed":
        _write_log(log_file, f"PROCESSED image={result.image} output={result.output}")
    elif result.status == "skipped":
        _write_log(log_file, f"SKIPPED image={result.image} output={result.output}")
    else:
        _write_log(
            log_file,
            f"FAILED image={result.image} output={result.output} error={result.error}",
        )
        if result.debug:
            _write_log(log_file, result.debug)


def _write_log(log_file: Path, message: str) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as file:
        file.write(f"{_time_marker()} {message}\n")


def _time_marker() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _summary_line(results: Sequence[ImageResult]) -> str:
    processed = sum(1 for result in results if result.status == "processed")
    skipped = sum(1 for result in results if result.status == "skipped")
    failed = sum(1 for result in results if result.status == "failed")
    return f"Run finished. processed={processed} skipped={skipped} failed={failed}"


def _preview(value: str, *, limit: int = 2000) -> str:
    compact = value.replace("\n", "\\n")
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}..."
