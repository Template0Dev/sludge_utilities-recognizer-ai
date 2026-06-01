from pathlib import Path

import pytest

from shlam_ai_recognizer.config import ConfigError, load_config


def test_load_config_resolves_paths_relative_to_config(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
[server]
base_url = "https://example.test/v1"
model = "vision-model"
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.server.base_url == "https://example.test/v1"
    assert config.server.model == "vision-model"
    assert config.paths.images_dir == tmp_path / "input/images"
    assert config.paths.output_dir == tmp_path / "output"
    assert config.paths.instruction_file == tmp_path / "input/instructions/system.md"
    assert config.context.enabled is True
    assert config.context.last_results_limit == 5


def test_load_config_requires_server_values(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("[server]\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="server.base_url"):
        load_config(config_path)
