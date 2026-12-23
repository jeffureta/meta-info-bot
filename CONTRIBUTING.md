# Contributing

Thank you for your interest in contributing to **meta-info-bot**!

## Workflow
1. Fork the repository and create a feature branch from `main`.
2. Make your changes, keeping dependencies minimal (stdlib-only CLI).
3. Run the offline test suite before opening a pull request:
   ```bash
   python3 -m unittest discover -s tests -v
   ```
4. Open a pull request with a clear description of the change and test results.

## Code Hygiene
- Never commit API keys, tokens, or local database files (`data/meta.db`).
- Keep `ZeroCostGuard` checks intact so non-free models remain blocked.
