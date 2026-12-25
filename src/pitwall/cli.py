"""Command line entry point."""

from __future__ import annotations

import argparse
import sys

from . import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pitwall", description="Terminal motorsport strategy game")
    parser.add_argument("--version", action="version", version=f"pitwall {__version__}")
    parser.parse_args(argv)
    from .ui.app import PitWallApp

    PitWallApp().run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
