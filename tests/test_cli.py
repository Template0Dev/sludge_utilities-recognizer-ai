from pathlib import Path

import pytest

from shlam_ai_recognizer.cli import main


def test_cli_help_returns_zero() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0


def test_cli_missing_config_returns_usage_error(tmp_path: Path) -> None:
    assert main(["run", "--config", str(tmp_path / "missing.toml"), "--no-progress"]) == 2


def test_cli_accepts_detached_flag_with_missing_config(tmp_path: Path) -> None:
    assert main(["run", "--config", str(tmp_path / "missing.toml"), "--detached"]) == 2
