# Contributing to XenoLocus

Thank you for your interest in contributing to **XenoLocus**! We welcome contributions from computational biology researchers, clinical bioinformaticians, and students.

## Development Setup

```bash
git clone https://github.com/xenolocus-org/xenolocus.git
cd xenolocus
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev,viz]"
```

## Running Tests & Code Quality Checks

```bash
pytest -v
ruff check src tests
mypy src/xenolocus
```

## Contribution Guidelines

1. **Zero External Heavy Dependencies:** Keep core runtime dependencies restricted to `numpy`, `scipy`, `pandas`, and the Python standard library so `xenolocus` installs cleanly on Linux, macOS (Apple Silicon & Intel), and Windows without C/C++ toolchains.
2. **Mathematical Transparency:** Every new scoring kernel or statistical calibrator must include NumPy-style docstrings stating mathematical definitions, complexity bounds, and biological interpretation, paired with invariant tests in `tests/test_algorithms.py`.
3. **Deterministic Reproducibility:** Any randomized routine must accept an explicit `seed: int | None` argument routed through `np.random.default_rng(seed)`.
4. **Pull Request Checklist:**
   - All existing and new tests pass (`pytest -v`).
   - New public functions are exported via `__all__` in the appropriate `__init__.py`.
   - Changes are noted under `Unreleased` in `CHANGELOG.md`.
