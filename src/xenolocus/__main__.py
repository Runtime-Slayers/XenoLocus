"""Allow running XenoLocus CLI via `python -m xenolocus`."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
