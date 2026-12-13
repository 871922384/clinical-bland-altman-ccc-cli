"""Allow ``python -m clinical_bland_altman``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
