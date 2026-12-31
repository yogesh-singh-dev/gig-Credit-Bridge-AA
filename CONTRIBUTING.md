# Contributing to CredBridge

Thank you for your interest in CredBridge — a consent-based gig income evidence platform. This guide explains how to contribute safely and usefully.

## Before you start

- CredBridge is a prototype. Account Aggregator and DigiLocker integrations are simulated; do not submit code or claims implying live integration.
- Never commit secrets, API keys, tokens, real Aadhaar/PAN numbers, or real user financial data. Use synthetic data only.
- Demo/mock endpoints must stay disabled outside development.

## Development setup

1. Fork and clone the repository.
2. Copy `.env.example` files to `.env` and fill in your own local values. Never commit `.env`.
3. Backend: Python + FastAPI (see `credbridge/backend/requirements.txt`).
4. Frontend: React + TypeScript (see `credbridge/frontend/package.json`).
5. Run the backend test suite before opening a pull request and report the result.

## Making changes

- Keep changes small, focused, and testable. One concern per pull request.
- Add or update tests for behaviour you change, especially consent, security, and report-verification logic.
- Match the existing code style. Do not reformat unrelated files.
- Update the README or docs when behaviour, setup, or claims change. Claims must match what the code actually does.

## Pull requests

- Describe what changed, why, and how you tested it.
- Link the related issue if one exists.
- Confirm no secrets or real personal/financial data are included.
- Maintainers may request changes; please respond to review comments rather than opening duplicate PRs.

## Reporting bugs and requesting features

Use the issue templates. For security vulnerabilities, do not open a public issue — see `SECURITY.md`.

## Code of conduct

By participating, you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
