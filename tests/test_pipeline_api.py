"""End-to-end through the API with offline backends (rules tier only, mock LLM)."""
import shutil

from fastapi.testclient import TestClient


def test_pipeline_end_to_end_and_api(seeded, world, tmpdir_session, monkeypatch):
    db, p = seeded
    import invoiceiq.api.main as api
    from invoiceiq.config import get_settings

    monkeypatch.setattr(get_settings(), "database_url", db)
    from invoiceiq.db import session as sess

    sess.get_engine.cache_clear()
    sess._factory.cache_clear()
    api.pipeline.cache_clear()
    monkeypatch.setattr(api, "pipeline", lambda: p)
    client = TestClient(api.app)
    assert client.get("/health").json()["llm_mode"] == "mock"

    case = next(c for c in world.cases if c.injected == ["price_mismatch"])
    pdf = tmpdir_session / "inbox" / f"{case.case_id}.pdf"
    with pdf.open("rb") as fh:
        r = client.post("/api/invoices", files={"file": ("inv.pdf", fh, "application/pdf")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "price_mismatch" in body["gate"]["exceptions"]
    assert body["status"] == "awaiting_approval"
    assert body["agent"]["root_cause"] == "price_mismatch"
    assert body["metrics"]["llm"]["live_calls"] == 0

    assert client.get("/").status_code == 200
    assert client.get(f"/invoices/{body['id']}").status_code == 200
    r = client.post(f"/api/invoices/{body['id']}/decision", data={"decision": "approve", "user": "qa"})
    assert r.status_code == 200 and r.json()["status"] == "approved"
    r = client.post(f"/api/invoices/{body['id']}/decision", data={"decision": "approve", "user": "qa"})
    assert r.status_code == 409  # cannot approve twice

    r = client.post("/api/invoices", files={"file": ("x.png", b"123", "image/png")})
    assert r.status_code == 415
