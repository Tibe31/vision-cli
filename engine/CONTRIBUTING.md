# Contributing to Vision CLI

Thank you for your interest in contributing. This document describes the
conventions and workflow for making changes to the codebase.

---

## Branching strategy

| Branch | Purpose |
|---|---|
| `main` | Stable production releases only. |
| `develop` | Integration branch — all feature branches are merged here. |
| `feature/<short-description>` | New capabilities or significant refactors. |
| `fix/<short-description>` | Bug fixes. |
| `chore/<short-description>` | Tooling, CI, documentation updates. |

Create branches from `develop` and target `develop` in pull requests.

---

## Commit messages

Follow the [Conventional Commits](https://www.conventionalcommits.org/) spec:

```
<type>(<optional scope>): <imperative summary in present tense>

[optional body]

[optional footer]
```

**Types**: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`, `perf`

**Examples**:

```
feat(segmentation): add NEAREST interpolation for binary masks
fix(classification): add __main__ guard to prevent import-time training
chore(ci): upgrade actions/checkout to v4
```

---

## Development setup

```bash
# 1. Clone and move to the engine directory
git clone https://github.com/Tibe31/vision-cli.git
cd vision-cli/engine

# 2. Provision the dev tooling (ruff, mypy, pre-commit) in the engine env
uv sync --project . --group dev

# 3. Install pre-commit hooks
uv run --project . pre-commit install

# 4. Run the test suite (syncs the envs/tests environment on first use)
scripts\bat\run_pytest.bat   # Windows
# or directly:
uv run --project envs/tests pytest tests --ignore=tests/mocks
```

---

## Code quality standards

- **Linter**: `ruff check scripts/ tests/`
- **Formatter**: `ruff format scripts/ tests/`
- **Type checker**: `mypy scripts/` (optional, but encouraged for new modules)
- **Style**: PEP 8, max line length 100
- **Docstrings**: Google-style for all public functions and classes
- **Type hints**: Required on all public function signatures
- **Language**: English for docstrings, log messages, and comments.
  User-facing interactive prompts may remain in Italian.

---

## Pull request checklist

- [ ] Branch created from `develop`
- [ ] `pre-commit` passes (`pre-commit run --all-files`)
- [ ] Tests pass (`pytest tests --ignore=tests/mocks`)
- [ ] New features covered by at least one test
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] PR description explains the *why*, not just the *what*

---

## Reporting bugs

Open a GitHub issue using the bug report template and include:

1. Steps to reproduce
2. Expected vs. actual behaviour
3. Environment (`uv pip list`, Windows version, GPU if applicable)
4. Relevant log output or stack trace
