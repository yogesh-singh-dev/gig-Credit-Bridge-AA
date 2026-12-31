"""Council guards 2026-12-31: watermark fail-closed, lender consent negative,
mock DigiLocker 404 outside development."""
import io
from datetime import date
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.main import app
from app.core.config import settings, Settings
from app.services.pdf_service import generate_report_pdf, _ensure_snapshot
from app.services.lender_portal_service import get_lender_report_detail
from tests.conftest import TestingSessionLocal
from app.models.income_report import IncomeReport
from app.models.user import User
from app.models.enums import UserRole
from app.models.lender_profile import LenderProfile
from app.models.worker_profile import WorkerProfile

client = TestClient(app)


def test_pdf_watermark_fail_closed_when_is_demo_missing():
    assert _ensure_snapshot({"report_id": "CBR-2026-TEST0001"}).is_demo is True
    pdf = generate_report_pdf({"report_id": "CBR-2026-TEST0001"})
    text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(pdf)).pages)
    assert "SYNTHETIC / DEMO DATA" in text


def test_lender_detail_denied_without_consent():
    db = TestingSessionLocal()
    try:
        lender = User(name="L", email="council.lender@example.com",
                      role=UserRole.LENDER, is_active=True)
        worker_u = User(name="W", email="council.worker@example.com",
                        role=UserRole.WORKER, is_active=True)
        db.add_all([lender, worker_u]); db.flush()
        profile = LenderProfile(user_id=lender.id, organization_name="Council Bank")
        worker = WorkerProfile(user_id=worker_u.id)
        db.add_all([profile, worker]); db.flush()
        db.add(IncomeReport(
            report_id="CBR-2026-NOCONSENT1", report_number="CBR-2026-NOCONSENT1",
            worker_id=worker.id, analysis_start_date=date(2025, 1, 1),
            analysis_end_date=date(2025, 12, 31), is_demo=False,
            canonical_hash="x" * 64, signature="y" * 32))
        db.commit()
        with pytest.raises(HTTPException) as exc:
            get_lender_report_detail(db, "CBR-2026-NOCONSENT1", lender, profile)
        assert exc.value.status_code == 403
    finally:
        db.close()


@pytest.mark.parametrize("env", ["production", "staging", ""])
def test_mock_digilocker_404_outside_development(env, monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", env)
    for path in ("/api/v1/auth/digilocker/session", "/api/v1/auth/digilocker",
                 "/api/v1/auth/digilocker-login", "/api/v1/auth/demo-login",
                 "/api/v1/auth/demo-users"):
        r = client.get(path) if path.endswith(("session","demo-users")) else client.post(path, json={"role": "LENDER", "name": "T", "masked_aadhaar": "XXXXXXXX0000"})
        assert r.status_code == 404, f"{path} env={env!r} -> {r.status_code}"


def test_app_env_unset_defaults_production_mock_404(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)
    fresh = Settings(_env_file=None, SECRET_KEY="test-secret", JWT_SECRET_KEY="test-jwt")
    assert fresh.APP_ENV == "production"
    monkeypatch.setattr(settings, "APP_ENV", fresh.APP_ENV)
    assert client.get("/api/v1/auth/digilocker/session").status_code == 404
    assert client.post("/api/v1/auth/demo-login", json={"role": "LENDER"}).status_code == 404
