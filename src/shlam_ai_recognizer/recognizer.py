from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import mimetypes
import os
from pathlib import Path
import sys
from typing import Any, Protocol

from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

from .config import AppConfig


OUTPUT_SUFFIX = "-анализ.json"


class ResponseProtocol(Protocol):
    output_text: str


class ResponsesProtocol(Protocol):
    def create(self, **kwargs: Any) -> ResponseProtocol: ...


class ClientProtocol(Protocol):
    responses: ResponsesProtocol


@dataclass(frozen=True)
class ImageResult:
    image: Path
    output: Path
    status: str
    error: str | None = None


@dataclass(frozen=True)
class BatchResult:
    results: list[ImageResult]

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
    client_factory: Callable[[AppConfig], ClientProtocol] = build_client,
    console: Console | None = None,
) -> BatchResult:
    console = console or Console(stderr=True)
    _validate_inputs(config)
    config.paths.output_dir.mkdir(parents=True, exist_ok=True)

    instruction = config.paths.instruction_file.read_text(encoding="utf-8").strip()
    if not instruction:
        raise RuntimeError(f"Instruction file is empty: {config.paths.instruction_file}")

    images = discover_images(config.paths.images_dir, config.processing.supported_extensions)
    if not images:
        console.print(f"No supported images found in {config.paths.images_dir}")
        return BatchResult(results=[])

    client = client_factory(config)
    previous_answers: list[Any] = []
    results: list[ImageResult] = []

    use_progress = not no_progress and console.is_terminal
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
                result = _process_one(
                    config,
                    client,
                    instruction,
                    image,
                    previous_answers,
                    overwrite=overwrite,
                )
                _record_result(result, previous_answers, results)
                progress.advance(task_id)
    else:
        for index, image in enumerate(images, start=1):
            console.print(f"[{index}/{len(images)}] {image.name}")
            result = _process_one(
                config,
                client,
                instruction,
                image,
                previous_answers,
                overwrite=overwrite,
            )
            _record_result(result, previous_answers, results)
            if result.status == "failed":
                console.print(f"FAILED {image.name}: {result.error}")

    return BatchResult(results=results)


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
    return output_dir / f"{image.name}{OUTPUT_SUFFIX}"


def _validate_inputs(config: AppConfig) -> None:
    if not config.paths.images_dir.exists():
        raise RuntimeError(f"Images directory does not exist: {config.paths.images_dir}")
    if not config.paths.images_dir.is_dir():
        raise RuntimeError(f"Images path is not a directory: {config.paths.images_dir}")
    if not config.paths.instruction_file.exists():
        raise RuntimeError(f"Instruction file does not exist: {config.paths.instruction_file}")
    if not config.paths.instruction_file.is_file():
        raise RuntimeError(f"Instruction path is not a file: {config.paths.instruction_file}")


def _process_one(
    config: AppConfig,
    client: ClientProtocol,
    instruction: str,
    image: Path,
    previous_answers: Sequence[Any],
    *,
    overwrite: bool,
) -> ImageResult:
    output_path = output_path_for(config.paths.output_dir, image)
    if output_path.exists() and config.processing.skip_existing and not overwrite:
        return ImageResult(image=image, output=output_path, status="skipped")

    try:
        payload = _build_input_content(config, image, previous_answers)
        response = client.responses.create(
            model=config.server.model,
            instructions=instruction,
            input=[{"role": "user", "content": payload}],
        )
        answer = json.loads(response.output_text.strip())
        output_path.write_text(
            json.dumps(answer, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return ImageResult(image=image, output=output_path, status="processed")
    except Exception as exc:  # noqa: BLE001 - batch mode must continue after per-image failures.
        return ImageResult(image=image, output=output_path, status="failed", error=str(exc))


def _build_input_content(
    config: AppConfig,
    image: Path,
    previous_answers: Sequence[Any],
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": "Recognize the material of the drilled rock shown in this image. Return valid JSON only.",
        }
    ]

    context = _context_payload(config, previous_answers)
    if context is not None:
        content.append({"type": "input_text", "text": context})

    content.append({"type": "input_image", "image_url": _image_data_url(image)})
    return content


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
) -> None:
    results.append(result)
    if result.status != "processed":
        return
    try:
        previous_answers.append(json.loads(result.output.read_text(encoding="utf-8")))
    except json.JSONDecodeError:
        print(f"Could not reload output JSON for context: {result.output}", file=sys.stderr)
