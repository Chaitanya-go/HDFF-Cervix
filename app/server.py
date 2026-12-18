"""FastAPI backend for the HDFF-Cervix Clinical Screening Web UI."""

import base64
import json
import os
import sys
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.model_engine import (
    ARTIFACTS_DIR,
    BASE_DIR,
    HDFFInferenceManager,
)

app = FastAPI(title="HDFF-Cervix Clinical Screening UI", version="1.0.0")
engine = HDFFInferenceManager()

STATIC_DIR = os.path.join(BASE_DIR, "app", "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
REPORT_TPL_DIR = os.path.join(BASE_DIR, "BE Project Report Template (1) (2)")


def _rgb_to_data_uri(rgb_arr: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _load_sample_manifest() -> list:
    path = os.path.join(ARTIFACTS_DIR, "sample_cells.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _clinical_guidance(pred_3c: str, pred_2c: str, pred_5c: str) -> dict:
    if pred_3c == "Abnormal" or pred_2c == "Abnormal":
        return {
            "level": "high",
            "badge": "REFER FOR CYTOPATHOLOGIST REVIEW",
            "summary": (
                f"Dysplastic morphology detected ({pred_5c.replace('-', ' ').title()}). "
                "Recommend immediate pathologist verification and Bethesda TBS grading / colposcopy follow-up."
            ),
        }
    if pred_3c == "Benign":
        return {
            "level": "medium",
            "badge": "BENIGN REACTIVE / ROUTINE FOLLOW-UP",
            "summary": (
                "Benign reactive metaplastic changes detected without high-grade nuclear dysplasia. "
                "Recommend routine clinician correlation."
            ),
        }
    return {
        "level": "low",
        "badge": "NILM / CLEAR NORMAL SQUAMOUS",
        "summary": (
            f"Normal squamous cytology ({pred_5c.replace('-', ' ').title()}) with low nuclear-to-cytoplasmic ratio. "
            "No abnormal lesion markers detected."
        ),
    }


@app.on_event("startup")
def _startup_load():
    engine.load_all()


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/health")
def health():
    engine.load_all()
    return {
        "status": "ready",
        "loaded_3c": list(engine.models["3c"].keys()),
        "loaded_2c": list(engine.models["2c"].keys()),
        "loaded_5c": list(engine.models["5c"].keys()),
        "hdff_3c_ready": "3c" in engine.hdff_heads,
        "hdff_2c_ready": "2c" in engine.hdff_heads,
    }


@app.get("/api/samples")
def list_samples():
    manifest = _load_sample_manifest()
    enriched = []
    for item in manifest:
        full_p = os.path.join(BASE_DIR, "dataset_and_models", item["rel_path"].replace("/", os.sep))
        thumb_uri = ""
        if os.path.exists(full_p):
            bgr = cv2.imread(full_p)
            if bgr is not None:
                rgb = cv2.cvtColor(cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                thumb_uri = _rgb_to_data_uri(rgb)
        enriched.append({**item, "thumb": thumb_uri})
    return {"samples": enriched}


@app.get("/api/benchmarks")
def benchmarks():
    engine.load_all()
    return {
        "published_5fold": {
            "5_class_champion": {"model": "Custom IDCNN+CBAM + EfficientNet-B0 + BiLSTM", "acc": "98.86%", "raw_dim": 1792, "pca_dim": 101},
            "5_class_grand_elm": {"model": "5-Model Grand Fusion + Res-LSELM", "acc": "98.66%", "raw_dim": 5120, "pca_dim": 227},
            "3_class_grand": {"model": "5-Model Grand Fusion + BiLSTM / Res-LSELM", "acc": "98.36% / 98.27%", "raw_dim": 5120},
            "3_class_trackd": {"model": "EfficientNetV2-S + BPSO (FN Rate = 0.33%, 7/2,099)", "acc": "98.33%"},
            "2_class_champion": {"model": "5-Model Grand Fusion + BiLSTM (FN Rate = 1.86%, 39/2,099)", "acc": "98.46%", "raw_dim": 5120, "pca_dim": 427},
        },
        "local_fold1_hdff": {
            "3c": {
                "raw_dim": engine.hdff_heads["3c"]["raw_dim"],
                "pca_dim": engine.hdff_heads["3c"]["pca_dim"],
                "res_lselm_acc": engine.hdff_heads["3c"]["fold1_elm_acc"],
                "bilstm_acc": engine.hdff_heads["3c"]["fold1_bilstm_acc"],
            } if "3c" in engine.hdff_heads else None,
            "2c": {
                "raw_dim": engine.hdff_heads["2c"]["raw_dim"],
                "pca_dim": engine.hdff_heads["2c"]["pca_dim"],
                "res_lselm_acc": engine.hdff_heads["2c"]["fold1_elm_acc"],
                "bilstm_acc": engine.hdff_heads["2c"]["fold1_bilstm_acc"],
            } if "2c" in engine.hdff_heads else None,
        },
    }


@app.get("/api/chart/{name}")
def get_chart(name: str):
    allowed = {
        "hdff_2c": os.path.join(REPORTS_DIR, "SIPaKMeD_2Class_HDFF_Comparison_BarChart.png"),
        "cm_3tier": os.path.join(REPORT_TPL_DIR, "fig_confusion_matrices_3tier.png"),
        "arch": os.path.join(REPORT_TPL_DIR, "fig_architecture_visual.png"),
    }
    if name not in allowed or not os.path.exists(allowed[name]):
        raise HTTPException(status_code=404, detail="Chart not found")
    return FileResponse(allowed[name])


@app.post("/api/predict")
async def predict(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    apply_clahe: bool = Form(False),
):
    img_bgr = None
    source_name = ""
    ground_truth = None

    if sample_id:
        manifest = _load_sample_manifest()
        match = next((s for s in manifest if s["id"] == sample_id), None)
        if not match:
            raise HTTPException(status_code=404, detail="Sample cell not found")
        full_p = os.path.join(BASE_DIR, "dataset_and_models", match["rel_path"].replace("/", os.sep))
        img_bgr = cv2.imread(full_p)
        source_name = match["filename"]
        ground_truth = {
            "5c": match["true_5c"],
            "3c": match["true_3c"],
            "2c": match["true_2c"],
            "fold": match["fold"],
        }
    elif file is not None:
        raw = await file.read()
        arr = np.frombuffer(raw, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        source_name = file.filename or "uploaded_cell.png"
    else:
        raise HTTPException(status_code=400, detail="Provide either an uploaded file or sample_id")

    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image file")

    res = engine.predict(img_bgr, apply_clahe=apply_clahe)

    m3 = res["modes"]["3c"]
    m2 = res["modes"]["2c"]
    m5 = res["modes"]["5c"]

    p3 = m3["hdff"]["bilstm"]["prediction"] if m3["hdff"] else m3["backbones"][-1]["prediction"]
    p2 = m2["hdff"]["bilstm"]["prediction"] if m2["hdff"] else m2["backbones"][-1]["prediction"]
    guidance = _clinical_guidance(p3, p2, m5["prediction"])

    return {
        "source_name": source_name,
        "apply_clahe": apply_clahe,
        "ground_truth": ground_truth,
        "guidance": guidance,
        "images": {
            "original_128": _rgb_to_data_uri(res["resized_rgb"]),
            "clahe_128": _rgb_to_data_uri(res["clahe_rgb"]),
            "gradcam_3c": _rgb_to_data_uri(m3["gradcam_rgb"]),
            "gradcam_2c": _rgb_to_data_uri(m2["gradcam_rgb"]),
            "gradcam_5c": _rgb_to_data_uri(m5["gradcam_rgb"]),
        },
        "mode_3c": {
            "backbones": m3["backbones"],
            "hdff": m3["hdff"],
            "latency_ms": m3["latency_ms"],
        },
        "mode_2c": {
            "backbones": m2["backbones"],
            "hdff": m2["hdff"],
            "latency_ms": m2["latency_ms"],
        },
        "mode_5c": {
            "prediction": m5["prediction"],
            "clinical_label": m5["clinical_label"],
            "confidence": m5["confidence"],
            "probs": m5["probs"],
            "latency_ms": m5["latency_ms"],
        },
    }
