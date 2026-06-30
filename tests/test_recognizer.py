from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from recognizer_ai.config import (
    AppConfig,
    ContextConfig,
    PathsConfig,
    ProcessingConfig,
    ServerConfig,
)
from recognizer_ai.recognizer import discover_images, output_path_for, run_batch
from recognizer_ai.recognizer import parse_json_answer


@dataclass
class FakeMessage:
    content: str | None


@dataclass
class FakeChoice:
    message: FakeMessage
    finish_reason: str | None = None


@dataclass
class FakeCompletionResponse:
    choices: list[FakeChoice]


class FakeCompletions:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> FakeCompletionResponse:
        self.calls.append(kwargs)
        output = self.outputs.pop(0)
        if output == "__raise__":
            raise RuntimeError("server failed")
        if output == "__length__":
            return FakeCompletionResponse(
                choices=[
                    FakeChoice(
                        message=FakeMessage(content='{"material": "truncated"'),
                        finish_reason="length",
                    )
                ]
            )
        return FakeCompletionResponse(choices=[FakeChoice(message=FakeMessage(content=output))])


class FakeChat:
    def __init__(self, outputs: list[str]) -> None:
        self.completions = FakeCompletions(outputs)


class FakeClient:
    def __init__(self, outputs: list[str]) -> None:
        self.chat = FakeChat(outputs)


def make_config(
    tmp_path: Path,
    *,
    context_enabled: bool = True,
    prompt_texts: tuple[str, ...] = ("Return JSON only.",),
) -> AppConfig:
    images_dir = tmp_path / "input/images"
    output_dir = tmp_path / "output"
    instructions_dir = tmp_path / "input/instructions"
    images_dir.mkdir(parents=True)
    output_dir.mkdir()
    instructions_dir.mkdir(parents=True)
    instruction_files: list[Path] = []
    for index, prompt_text in enumerate(prompt_texts, start=1):
        instruction_file = instructions_dir / f"prompt-{index}.md"
        instruction_file.write_text(prompt_text, encoding="utf-8")
        instruction_files.append(instruction_file)

    return AppConfig(
        server=ServerConfig(base_url="https://example.test/v1", model="vision-model"),
        paths=PathsConfig(
            images_dir=images_dir,
            output_dir=output_dir,
            instruction_files=tuple(instruction_files),
        ),
        context=ContextConfig(enabled=context_enabled, last_results_limit=1),
        processing=ProcessingConfig(supported_extensions=(".jpg", ".png"), skip_existing=True),
    )


def write_image(path: Path) -> None:
    path.write_bytes(b"not really an image but enough for base64 tests")


def test_output_path_preserves_extension_before_suffix(tmp_path: Path) -> None:
    assert output_path_for(tmp_path, Path("sample.jpg")) == tmp_path / "sample.jpg-анализ.json"


def test_discover_images_sorts_and_filters(tmp_path: Path) -> None:
    write_image(tmp_path / "b.png")
    write_image(tmp_path / "A.jpg")
    (tmp_path / "ignore.txt").write_text("x", encoding="utf-8")

    assert [path.name for path in discover_images(tmp_path, (".jpg", ".png"))] == [
        "A.jpg",
        "b.png",
    ]


def test_parse_json_answer_accepts_markdown_json_fence() -> None:
    assert parse_json_answer('```json\n{"material": "argillite"}\n```') == {
        "material": "argillite"
    }


def test_run_batch_writes_answer_only_json_and_context(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    write_image(config.paths.images_dir / "one.jpg")
    write_image(config.paths.images_dir / "two.jpg")
    client = FakeClient(['{"material": "sandstone"}', '{"material": "limestone"}'])

    result = run_batch(
        config,
        no_progress=True,
        client_factory=lambda _config: client,
        console=Console(file=None, force_terminal=False),
    )

    assert result.exit_code == 0
    first_output = config.paths.output_dir / "one.jpg-анализ.json"
    second_output = config.paths.output_dir / "two.jpg-анализ.json"
    assert json.loads(first_output.read_text(encoding="utf-8")) == {"material": "sandstone"}
    assert json.loads(second_output.read_text(encoding="utf-8")) == {"material": "limestone"}
    second_call = client.chat.completions.calls[1]
    assert len(second_call["messages"]) == 1
    assert second_call["messages"][0]["role"] == "user"
    second_content = second_call["messages"][0]["content"]
    assert second_content[0] == {"type": "text", "text": "Return JSON only."}
    assert any("sandstone" in part.get("text", "") for part in second_content)
    assert second_content[-1]["type"] == "image_url"
    assert second_content[-1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_run_batch_injects_instruction_files_in_config_order(tmp_path: Path) -> None:
    config = make_config(
        tmp_path,
        prompt_texts=("First prompt.", "Second prompt.", "Third prompt."),
    )
    write_image(config.paths.images_dir / "one.jpg")
    client = FakeClient(['{"material": "sandstone"}'])

    result = run_batch(
        config,
        no_progress=True,
        client_factory=lambda _config: client,
        console=Console(file=None, force_terminal=False),
    )

    assert result.exit_code == 0
    content = client.chat.completions.calls[0]["messages"][0]["content"]
    assert content[:3] == [
        {"type": "text", "text": "First prompt."},
        {"type": "text", "text": "Second prompt."},
        {"type": "text", "text": "Third prompt."},
    ]
    assert content[-1]["type"] == "image_url"


def test_run_batch_fails_for_empty_instruction_file(tmp_path: Path) -> None:
    config = make_config(tmp_path, prompt_texts=("",))
    write_image(config.paths.images_dir / "one.jpg")
    client = FakeClient(['{"material": "sandstone"}'])

    with pytest.raises(RuntimeError, match="Instruction file is empty"):
        run_batch(
            config,
            no_progress=True,
            client_factory=lambda _config: client,
            console=Console(file=None, force_terminal=False),
        )

    assert client.chat.completions.calls == []


def test_run_batch_fails_for_missing_instruction_file(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.paths.instruction_files[0].unlink()
    write_image(config.paths.images_dir / "one.jpg")
    client = FakeClient(['{"material": "sandstone"}'])

    with pytest.raises(RuntimeError, match="Instruction file does not exist"):
        run_batch(
            config,
            no_progress=True,
            client_factory=lambda _config: client,
            console=Console(file=None, force_terminal=False),
        )

    assert client.chat.completions.calls == []


def test_run_batch_skips_existing_by_default(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    write_image(config.paths.images_dir / "one.jpg")
    output = config.paths.output_dir / "one.jpg-анализ.json"
    output.write_text('{"existing": true}\n', encoding="utf-8")
    client = FakeClient(['{"material": "new"}'])

    result = run_batch(
        config,
        no_progress=True,
        client_factory=lambda _config: client,
        console=Console(file=None, force_terminal=False),
    )

    assert result.results[0].status == "skipped"
    assert client.chat.completions.calls == []
    assert json.loads(output.read_text(encoding="utf-8")) == {"existing": True}


def test_run_batch_continues_after_invalid_json_and_exits_nonzero(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    write_image(config.paths.images_dir / "one.jpg")
    write_image(config.paths.images_dir / "two.jpg")
    client = FakeClient(["not json", '{"material": "basalt"}'])

    result = run_batch(
        config,
        no_progress=True,
        client_factory=lambda _config: client,
        console=Console(file=None, force_terminal=False),
    )

    assert result.exit_code == 1
    assert result.log_file == config.paths.output_dir / "recognizer-ai.log"
    assert [item.status for item in result.results] == ["failed", "processed"]
    assert not (config.paths.output_dir / "one.jpg-анализ.json").exists()
    assert (config.paths.output_dir / "two.jpg-анализ.json").exists()
    log_text = result.log_file.read_text(encoding="utf-8")
    assert "Invalid JSON response" in log_text
    assert "Raw assistant response:" in log_text
    assert "not json" in log_text


def test_run_batch_reports_truncated_response(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    write_image(config.paths.images_dir / "one.jpg")
    client = FakeClient(["__length__"])

    result = run_batch(
        config,
        no_progress=True,
        client_factory=lambda _config: client,
        console=Console(file=None, force_terminal=False),
    )

    assert result.exit_code == 1
    assert result.results[0].status == "failed"
    assert "finish_reason=length" in (result.results[0].error or "")
    log_text = result.log_file.read_text(encoding="utf-8")
    assert "Raw assistant response:" in log_text
    assert "truncated" in log_text
