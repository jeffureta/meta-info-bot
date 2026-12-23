# Security Policy

## Reporting a Vulnerability
If you discover a security vulnerability in **meta-info-bot**, please report it privately via GitHub Security Advisories on this repository rather than opening a public issue.

## Secret Handling
- Never commit Groq or OpenRouter API keys to the repository.
- Keys are stored locally under `$HOME/.config/metactl/` with `chmod 600` permissions.
