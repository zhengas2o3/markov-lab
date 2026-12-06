"""Allow ``python -m markov_lab`` to run the CLI."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
