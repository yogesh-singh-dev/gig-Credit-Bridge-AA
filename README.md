# CredBridge

**Turn gig income into trusted financial evidence.**

CredBridge is a working prototype that helps gig workers turn fragmented platform payouts into a standardized, mathematically reconciled **Verified Gig Income Report** for lender review.

> Status: prototype with simulated providers. Live Account Aggregator and DigiLocker integrations are pending. Demo data is synthetic and watermarked.

## Problem

Gig workers often earn across multiple platforms, but lenders see scattered bank credits instead of a clear income picture. CredBridge organizes consented cashflow evidence into one deterministic report.

## What it does

- **Worker portal:** select accounts, analyze 12 months of cashflow, generate a verified income report PDF.
- **Lender portal:** review consented reports, inspect consistency metrics, run deterministic what-if cashflow checks.
- **Admin portal:** manage users and lenders, view audit logs and system health.
- **Report verification:** QR-linked report ID, IST timestamps, Indian currency formatting, tamper-evident PDF.

## Trust boundaries

- Simulated DigiLocker and mock Account Aggregator in demo mode.
- Demo endpoints return `404` outside development.
- Sponsored ranking is **off**; no sponsored code is enabled.
- CredBridge is **not** a bank, NBFC, credit bureau, or lender. It does not approve or reject loans.
- Synthetic model results, where shown, are not real-world accuracy claims.

## Core invariants

```text
sum(verified sources) = total verified income
sum(12 monthly breakdowns) = total verified income
average monthly income = total verified income / 12
```

The database record, frontend, and PDF use the same `FinalReportSnapshot`, validated server-side before persistence and rendering.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 18, Vite, TypeScript, Tailwind CSS |
| Backend | Python, FastAPI, SQLAlchemy, Pydantic |
| Database | SQLite for local demo, PostgreSQL supported |
| PDF | ReportLab, QR code, Ed25519 signing |
| Tests | Pytest, 84 tests in suite |
| DevOps | Docker Compose, Windows `run.bat` |

## Quick start

Windows:

```cmd
run.bat
```

- Frontend: `http://localhost:5173`
- Backend API: `http://localhost:8001`
- API docs: `http://localhost:8001/docs`

Manual backend:

```bash
cd credbridge/backend
python -m venv .venv
pip install -r requirements.txt
# Set SECRET_KEY, JWT_SECRET_KEY, DATABASE_URL, APP_ENV=development
alembic upgrade head
uvicorn app.main:app --port 8001 --reload
```

Manual frontend:

```bash
cd credbridge/frontend
npm install
npm run dev
```

## Demo mode

Demo accounts exist only when `APP_ENV=development`. Use the login screen demo worker, demo lender, or demo admin options. Never use demo credentials in production, and set `APP_ENV` explicitly in real deployments.

## Tests

```bash
cd credbridge
python -m pytest backend/tests intelligence/tests -v
```

Current suite: **84 tests** — 56 backend and 28 intelligence. Last independently verified full run: 77 tests at commit `12d5707`; full rerun on current main is pending, so 84 is the suite size, not yet a verified pass count.

## Repository structure

```text
credbridge/
  backend/       FastAPI API, models, services, tests
  frontend/      React + TypeScript app
  intelligence/  Analytics and consistency scoring
  docs/          Architecture and setup notes
docker-compose.yml
run.bat
README.md
```

## Roadmap

- Live Account Aggregator integration with consent revocation proof.
- Production credential issuance and secret management.
- Frontend tests and CI gate.
- Lender pilot with real user feedback.

## Disclaimer

CredBridge provides deterministic analytical evidence for lender decision support. It does not issue credit guarantees, underwrite loans, or make approval decisions.

## Engineering standards

- Deterministic calculations before generative features.
- Consent, auditability, and refusal paths are product requirements.
- No live-provider claim without integration proof.
- Every public claim should map to code, tests, or a dated verification note.

## Synthetic model pipeline

`credbridge/model/` contains a reproducible synthetic credit-risk demo pipeline: data generation, training code, metrics, and model card. Logistic Regression reached AUC 0.8169 on synthetic held-out data. This is not real-world accuracy and must not be used for real credit decisions.
