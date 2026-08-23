"""FastAPI Web Application server for Scan2CAD interactive reconstruction."""

from __future__ import annotations
import os
import io
import uuid
import json
import base64
from typing import Optional, Dict, Any
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request
import cv2

from scan2cad.pipeline import FloorPlanReconstructor
from scan2cad.models import UnitType, FloorPlanData

app = FastAPI(title="Scan2CAD Web Studio", version="1.0.0")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
TEMP_DIR = os.path.join(BASE_DIR, "temp_sessions")
os.makedirs(TEMP_DIR, exist_ok=True)

templates = Jinja2Templates(directory=TEMPLATES_DIR)

# In-memory session cache for quick interactive adjustments
sessions: Dict[str, Dict[str, Any]] = {}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/process")
async def process_file(
    file: UploadFile = File(...),
    deskew: bool = Form(True),
    unit: str = Form("m"),
    orthogonal_snap: float = Form(8.0),
    endpoint_snap: float = Form(18.0),
):
    try:
        content = await file.read()
        session_id = str(uuid.uuid4())
        session_dir = os.path.join(TEMP_DIR, session_id)
        os.makedirs(session_dir, exist_ok=True)

        target_unit = UnitType(unit)
        reconstructor = FloorPlanReconstructor(
            deskew=deskew,
            target_unit=target_unit,
            orthogonal_snap_deg=orthogonal_snap,
            endpoint_snap_dist_px=endpoint_snap,
        )

        dxf_path = os.path.join(session_dir, "plan.dxf")
        export_res = reconstructor.process_and_export(content, dxf_path)
        floor_plan: FloorPlanData = export_res["floor_plan"]

        # Generate SVG
        svg_content = reconstructor.generate_svg_preview(floor_plan)
        svg_path = os.path.join(session_dir, "plan.svg")
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg_content)

        # Base64 encoded original image for canvas overlay
        prep_orig = export_res["debug"]["preprocessed"]["original_bgr"]
        _, buffer = cv2.imencode(".jpg", prep_orig)
        orig_base64 = base64.b64encode(buffer).decode("utf-8")

        # Save session data
        sessions[session_id] = {
            "reconstructor": reconstructor,
            "raw_bytes": content,
            "floor_plan": floor_plan,
            "session_dir": session_dir,
            "files": export_res["files"],
            "dxf_path": dxf_path,
            "svg_path": svg_path,
        }

        return JSONResponse({
            "session_id": session_id,
            "success": True,
            "data": floor_plan.to_dict(),
            "svg": svg_content,
            "original_image_base64": f"data:image/jpeg;base64,{orig_base64}",
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/calibrate")
async def calibrate_scale(
    session_id: str = Form(...),
    p1_x: float = Form(...),
    p1_y: float = Form(...),
    p2_x: float = Form(...),
    p2_y: float = Form(...),
    real_distance: float = Form(...),
    unit: str = Form("m"),
):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    sess = sessions[session_id]
    reconstructor: FloorPlanReconstructor = sess["reconstructor"]
    content = sess["raw_bytes"]
    session_dir = sess["session_dir"]
    target_unit = UnitType(unit)

    manual_calib = {
        "p1": (p1_x, p1_y),
        "p2": (p2_x, p2_y),
        "real_distance": real_distance,
        "unit": target_unit,
    }

    dxf_path = os.path.join(session_dir, "plan.dxf")
    export_res = reconstructor.process_and_export(
        content, dxf_path, manual_calibration=manual_calib
    )
    floor_plan: FloorPlanData = export_res["floor_plan"]

    svg_content = reconstructor.generate_svg_preview(floor_plan)
    svg_path = os.path.join(session_dir, "plan.svg")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg_content)

    sess["floor_plan"] = floor_plan
    sess["files"] = export_res["files"]

    return JSONResponse({
        "session_id": session_id,
        "success": True,
        "data": floor_plan.to_dict(),
        "svg": svg_content,
    })


@app.get("/api/download/{fmt}/{session_id}")
async def download_file(fmt: str, session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    sess = sessions[session_id]
    session_dir = sess["session_dir"]

    if fmt == "dxf":
        path = os.path.join(session_dir, "plan.dxf")
        if os.path.exists(path):
            return FileResponse(path, filename="reconstructed_plan.dxf", media_type="application/dxf")
    elif fmt == "dwg":
        dwg_file = sess["files"].get("dwg")
        if dwg_file and os.path.exists(dwg_file) and dwg_file.endswith(".dwg"):
            return FileResponse(dwg_file, filename="reconstructed_plan.dwg", media_type="application/acad")
        else:
            # Provide the DXF formatted file which AutoCAD opens natively
            path = os.path.join(session_dir, "plan.dxf")
            return FileResponse(path, filename="reconstructed_plan.dxf", media_type="application/dxf")
    elif fmt == "svg":
        path = os.path.join(session_dir, "plan.svg")
        if os.path.exists(path):
            return FileResponse(path, filename="reconstructed_plan.svg", media_type="image/svg+xml")
    elif fmt == "png":
        png_file = sess["files"].get("png")
        if png_file and os.path.exists(png_file):
            return FileResponse(png_file, filename="reconstructed_plan.png", media_type="image/png")
    elif fmt == "jpg" or fmt == "jpeg":
        jpg_file = sess["files"].get("jpg")
        if jpg_file and os.path.exists(jpg_file):
            return FileResponse(jpg_file, filename="reconstructed_plan.jpg", media_type="image/jpeg")
    elif fmt == "comparison":
        cmp_file = sess["files"].get("comparison")
        if cmp_file and os.path.exists(cmp_file):
            return FileResponse(cmp_file, filename="plan_comparison.jpg", media_type="image/jpeg")
    elif fmt == "json":
        data = sess["floor_plan"].to_dict()
        return JSONResponse(data, headers={"Content-Disposition": "attachment; filename=reconstructed_plan.json"})

    raise HTTPException(status_code=404, detail=f"Format {fmt} not found.")


@app.get("/benchmark")
async def view_benchmark():
    report_path = os.path.abspath("examples/benchmark_results/benchmark_report.html")
    if os.path.exists(report_path):
        return FileResponse(report_path, media_type="text/html")
    return HTMLResponse("<h1>No benchmark report found. Run `python -m scan2cad.self_improvement.runner` first.</h1>")


@app.get("/benchmark_results/{filename}")
async def view_benchmark_image(filename: str):
    img_path = os.path.abspath(os.path.join("examples/benchmark_results", filename))
    if os.path.exists(img_path):
        return FileResponse(img_path)
    raise HTTPException(status_code=404, detail="File not found")


def run_server(host: str = "127.0.0.1", port: int = 8000):
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
