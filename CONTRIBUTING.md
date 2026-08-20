# Contributing

## Development setup

1. Create and activate a Python 3.11+ virtual environment.
2. Run `python -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and configure only required integrations.
4. Run `python -m pytest -q` before making changes.

## Pull requests

- Keep changes focused and explain their user-visible effect.
- Add or update tests for every behavior change and bug fix.
- Preserve safe defaults, validation, bounded external I/O, and error redaction.
- Never commit `.env`, credentials, databases, traces, or generated reports.
- Run the complete suite and deterministic gate before requesting review.

```bash
python -m pytest -q
python -m pytest eval/ci -q
```

## Commit messages

Use concise imperative subjects such as `Harden POS write confirmation flow`.

## Security issues

Follow `SECURITY.md`; do not disclose suspected vulnerabilities in public issues.
