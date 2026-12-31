# Security Policy

## Supported versions

CredBridge is an actively developed prototype. Only the latest commit on the `main` branch is supported with security fixes.

## Reporting a vulnerability

Please do not report security vulnerabilities through public GitHub issues.

Instead, contact the repository owner privately (GitHub profile: yogesh-singh-dev) with:

- A description of the vulnerability and its impact
- Steps to reproduce, using synthetic data only
- Affected files, endpoints, or versions if known

We will acknowledge reports as soon as possible, investigate, and coordinate a fix and disclosure timeline with you. Please give us reasonable time to fix the issue before public disclosure.

## Scope notes

- Account Aggregator and DigiLocker providers are simulated in this prototype; findings about the real providers are out of scope.
- Demo/mock endpoints are intended to return 404 outside development. A report showing them reachable in a production configuration is in scope and welcome.
- Never include real Aadhaar, PAN, bank, or other personal/financial data in a report. Synthetic examples only.
