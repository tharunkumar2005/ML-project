from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.dashboard_service import build_dashboard_payload, build_optimizer_payload, build_simulation_payload


app = FastAPI(title="Smart Energy Analytics API", version="1.0.0")
FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/dashboard")
def dashboard(horizon: int = 48) -> dict:
    try:
        return build_dashboard_payload(horizon=horizon)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/dashboard/upload")
async def dashboard_upload(horizon: int = Form(48), file: UploadFile = File(...)) -> dict:
    try:
        content = await file.read()
        return build_dashboard_payload(horizon=horizon, file_bytes=content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/optimizer")
async def optimizer(
    horizon: int = Form(48),
    appliance: str = Form(...),
    duration: int = Form(...),
    power_kw: float = Form(...),
    file: UploadFile | None = File(None),
) -> dict:
    try:
        content = await file.read() if file is not None else None
        return build_optimizer_payload(horizon=horizon, appliance=appliance, duration=duration, power_kw=power_kw, file_bytes=content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/simulate")
def simulate(current_daily_kwh: float = Form(...), reduction_percent: float = Form(...), tariff_per_kwh: float = Form(...)) -> dict:
    return build_simulation_payload(current_daily_kwh, reduction_percent, tariff_per_kwh)


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/")
    def frontend_index():
        return FileResponse(FRONTEND_DIST / "index.html")
