from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib


DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


@dataclass(frozen=True)
class ServerConfig:
    base_url: str
    model: str
    timeout_seconds: float = 120
    max_retries: int = 2


@dataclass(frozen=True)
class PathsConfig:
    images_dir: Path = Path("input/images")
    output_dir: Path = Path("output")
    instruction_file: Path = Path("input/instructions/system.md")


@dataclass(frozen=True)
class ContextConfig:
    enabled: bool = True
    last_results_limit: int = 5


@dataclass(frozen=True)
class ProcessingConfig:
    supported_extensions: tuple[str, ...] = field(default_factory=lambda: DEFAULT_EXTENSIONS)
    skip_existing: bool = True


@dataclass(frozen=True)
class AppConfig:
    server: ServerConfig
    paths: PathsConfig = field(default_factory=PathsConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)


class ConfigError(ValueError):
    """Raised when configuration is missing or invalid."""


def load_config(path: Path) -> AppConfig:
    config_path = path.expanduser().resolve()
    if not config_path.exists():
        raise ConfigError(f"Config file does not exist: {config_path}")

    with config_path.open("rb") as file:
        raw = tomllib.load(file)

    server_raw = raw.get("server", {})
    base_url = _required_str(server_raw, "base_url", "server")
    model = _required_str(server_raw, "model", "server")

    base_dir = config_path.parent
    paths_raw = raw.get("paths", {})
    context_raw = raw.get("context", {})
    processing_raw = raw.get("processing", {})

    return AppConfig(
        server=ServerConfig(
            base_url=base_url,
            model=model,
            timeout_seconds=float(server_raw.get("timeout_seconds", 120)),
            max_retries=int(server_raw.get("max_retries", 2)),
        ),
        paths=PathsConfig(
            images_dir=_resolve_path(base_dir, paths_raw.get("images_dir", "input/images")),
            output_dir=_resolve_path(base_dir, paths_raw.get("output_dir", "output")),
            instruction_file=_resolve_path(
                base_dir,
                paths_raw.get("instruction_file", "input/instructions/system.md"),
            ),
        ),
        context=ContextConfig(
            enabled=bool(context_raw.get("enabled", True)),
            last_results_limit=_non_negative_int(
                context_raw.get("last_results_limit", 5),
                "context.last_results_limit",
            ),
        ),
        processing=ProcessingConfig(
            supported_extensions=_extensions(
                processing_raw.get("supported_extensions", DEFAULT_EXTENSIONS)
            ),
            skip_existing=bool(processing_raw.get("skip_existing", True)),
        ),
    )


def _required_str(raw: dict[str, object], key: str, section: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Missing required config value: {section}.{key}")
    return value.strip()


def _resolve_path(base_dir: Path, value: object) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("Configured paths must be non-empty strings")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _extensions(value: object) -> tuple[str, ...]:
    if not isinstance(value, list | tuple) or not value:
        raise ConfigError("processing.supported_extensions must be a non-empty list")

    extensions: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError("processing.supported_extensions must contain strings")
        extension = item.lower().strip()
        if not extension.startswith("."):
            extension = f".{extension}"
        extensions.append(extension)
    return tuple(dict.fromkeys(extensions))


def _non_negative_int(value: object, name: str) -> int:
    integer = int(value)
    if integer < 0:
        raise ConfigError(f"{name} must be greater than or equal to 0")
    return integer
