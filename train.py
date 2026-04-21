"""Backward-compatible script entrypoint delegating to `python -m gptforge` CLI."""

from gptforge.cli import main

if __name__ == "__main__":
    main()
