from __future__ import annotations

import argparse
from pathlib import Path
import sys

from rich.console import Console

from .config import ConfigError, load_config
from .recognizer import run_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shlam-ai-recognizer",
        description="Analyze drilled rock material images with an OpenAI-compatible server.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Process configured image batch.")
    run_parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.toml"),
        help="Path to TOML config file. Defaults to config.toml.",
    )
    run_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate analyses even when output files already exist.",
    )
    run_parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable rich progress rendering.",
    )
    run_parser.add_argument(
        "--detached",
        action="store_true",
        help="Run in non-interactive mode: no progress bar or per-image console messages.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console(stderr=True)

    if args.command == "run":
        try:
            config = load_config(args.config)
            result = run_batch(
                config,
                overwrite=args.overwrite,
                no_progress=args.no_progress,
                detached=args.detached,
                console=console,
            )
        except (ConfigError, RuntimeError) as exc:
            console.print(f"Error: {exc}")
            return 2

        processed = sum(1 for item in result.results if item.status == "processed")
        skipped = sum(1 for item in result.results if item.status == "skipped")
        failed = result.failed_count
        console.print(f"Done. processed={processed} skipped={skipped} failed={failed}")
        if result.log_file is not None:
            console.print(f"Log: {result.log_file}")
        return result.exit_code

    parser.print_help(sys.stderr)
    return 2
