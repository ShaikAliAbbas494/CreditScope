"""CreditScope FastAPI application: prediction + read-only reporting APIs.

Run:  python -m creditscope.api        (binds 127.0.0.1:8000 by default)

Everything the app serves is loaded and verified ONCE at startup and then served from memory:
the model (full SHA-256), the frozen threshold, the Step 6/7 metrics (full SHA-256), the derived
app assets (manifest SHA-256), and the allow-listed reports and figures. Requests never touch
the filesystem, and nothing under data/ is ever opened by the app.

Privacy: request logs record method, path, status and duration only. Request bodies (customer
inputs) are never logged or stored.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from creditscope import __version__
from creditscope.api import constants as C
from creditscope.api import reports as R
from creditscope.api.config import Settings
from creditscope.api.schemas import (SECTIONS, CustomerInput, PredictionResponse)
from creditscope.api.service import (ExplanationVerificationError, IntegrityError, ModelService,
                                     _load_asset, read_verified)

log = logging.getLogger("creditscope.api")


class AppState:
    """Everything loaded and verified at startup."""

    def __init__(self, service: ModelService) -> None:
        self.service = service
        self.step6_bytes = read_verified(C.STEP6_METRICS_PATH, C.STEP6_METRICS_SHA256)
        self.step7_bytes = read_verified(C.STEP7_METRICS_PATH, C.STEP7_METRICS_SHA256)
        self.step6 = json.loads(self.step6_bytes)
        self.metadata = json.loads(read_verified(C.METADATA_PATH, C.METADATA_SHA256))
        self.visualization = _load_asset(C.VISUALIZATION_PATH)
        missing = R.missing_files()
        if missing:
            raise IntegrityError(f"Allow-listed report files missing: {missing}")
        self.reports = {rid: (C.REPORTS_DIR / r["file"]).read_bytes().decode("utf-8")
                        for rid, r in R.REPORTS.items()}
        self.figures = {name: (C.FIGURES_DIR / name).read_bytes() for name in R.FIGURES}


def _limitations(step6: dict) -> list[str]:
    blind = {row["PAY_0 group"]: row for row in step6["error_analysis"]}
    recall_m2 = next(v["recall"] for k, v in blind.items() if k.startswith("1)"))
    recall_0 = next(v["recall"] for k, v in blind.items() if k.startswith("3)"))
    return [
        "Educational prototype trained on 4,000 rows of a public 2005 Taiwanese credit-card dataset; "
        "not validated for current or other populations.",
        f"The threshold {C.XGB_THRESHOLD} was chosen to maximise F1 on validation data. It is an "
        "educational choice, not a lending policy.",
        f"Known blind spot (Step 6): recall is only {recall_m2:.3f} for customers whose September "
        f"status is -2 and {recall_0:.3f} for status 0; most missed defaulters were not recently late.",
        "SHAP values describe how this model uses its inputs. They are not causes and not reasons "
        "a lender could rely on.",
        "SEX is not a model input, but that does not guarantee equal outcomes across SEX groups. AGE "
        "and MARRIAGE are model inputs. See the fairness audit (Step 7): observed disparities are "
        "reported with unadjusted confidence intervals and are not proof of discrimination.",
        "Codes -2 and 0 (repayment status) and EDUCATION 0/5/6, MARRIAGE 0 have no documented meaning.",
    ]


def create_app(service_factory: Callable[[], ModelService] = ModelService,
               settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.s = AppState(service_factory())   # any failure here stops startup
        yield

    app = FastAPI(title="CreditScope API", version=__version__, lifespan=lifespan,
                  description="Explainable credit-default risk scoring. " + C.DISCLAIMER,
                  docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")

    if settings.cors_origin_list:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list,
                           allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.middleware("http")
    async def log_and_harden(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store" if request.url.path == "/api/predict" else \
            response.headers.get("Cache-Control", "no-cache")
        # Path only: no query string, no headers, no body.
        log.info("%s %s %d %.1fms", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - start) * 1000)
        return response

    @app.exception_handler(RequestValidationError)
    async def _invalid_input(_request: Request, exc: RequestValidationError):
        # Field location, message and type only. The submitted values are NOT echoed back
        # (privacy, and NaN/Infinity could not be encoded as JSON anyway).
        errors = [{"loc": [str(p) for p in e.get("loc", ())], "msg": e.get("msg", ""),
                   "type": e.get("type", "")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(ExplanationVerificationError)
    async def _explanation_failed(_request: Request, _exc: ExplanationVerificationError):
        return JSONResponse(status_code=500, content={
            "detail": "The explanation failed its verification checks, so no result was returned."})

    def state(request: Request) -> AppState:
        return request.app.state.s

    # ------------------------------------------------------------------ status / info
    @app.get("/api/health")
    def health(request: Request) -> dict:
        svc = state(request).service
        return {"status": "ok", "model_sha256": svc.model_sha256, "trees_used": svc.trees_used,
                "trees_stored": svc.trees_stored, "threshold": svc.threshold,
                "startup_checks": svc.startup_checks}

    @app.get("/api/model-info")
    def model_info(request: Request) -> dict:
        s = state(request)
        m = s.metadata
        return {
            "name": "CreditScope XGBoost", "version": __version__,
            "model_sha256": s.service.model_sha256,
            "trees_used": s.service.trees_used, "trees_stored": s.service.trees_stored,
            "threshold": C.XGB_THRESHOLD, "threshold_repr": repr(C.XGB_THRESHOLD),
            "threshold_source": "reports/step6_test_metrics.json (threshold_xgb_full_precision)",
            "comparison_threshold": C.COMPARISON_THRESHOLD,
            "inputs": m["raw_input_columns"], "excluded_from_inputs": m["excluded_from_features"],
            "engineered_features": len(m["feature_names"]),
            "training": {"rows_fit": m["fit_rows"], "rows_validation": m["validation_rows"],
                         "source": m["training_data"], "params": m["xgb_params"],
                         "best_iteration": m["best_iteration"]},
            "validation_metrics": m["validation_metrics"],
            "test_metrics": {"n": s.step6["n_test"], "n_default": s.step6["n_test_pos"],
                             "metrics": s.step6["xgb"]["metrics"], "ci": s.step6["xgb"]["ci"]},
            "versions": m["versions"],
            "dataset": {"name": "Default of Credit Card Clients (UCI)", "doi": "10.24432/C55S3H",
                        "license": "CC BY 4.0", "creator": "I-Cheng Yeh"},
            "limitations": _limitations(s.step6),
            "disclaimer": C.DISCLAIMER,
        }

    @app.get("/api/input-schema")
    def input_schema(request: Request) -> dict:
        return {"sections": SECTIONS, "fields": state(request).service.field_info(),
                "training_rows": 4000,
                "note": "Values outside the training range are accepted with a warning."}

    @app.get("/api/examples")
    def examples(request: Request) -> dict:
        ex = state(request).service.examples
        return {"description": ex["description"], "verification": ex["verification"],
                "customers": [{"id": c["id"], "label": c["label"], "inputs": c["inputs"],
                               "verified_probability": c["verified"]["probability"]}
                              for c in ex["customers"]]}

    # ------------------------------------------------------------------ prediction
    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(customer: CustomerInput, request: Request) -> dict:
        res = state(request).service.predict(customer.model_dump())
        res["decision"] = "flagged" if res["flagged"] else "not_flagged"
        res["model_sha256"] = C.MODEL_SHA256
        res["disclaimer"] = C.DISCLAIMER
        return res

    # ------------------------------------------------------------------ read-only results
    @app.get("/api/metrics/performance")
    def performance(request: Request) -> Response:
        return Response(state(request).step6_bytes, media_type="application/json")

    @app.get("/api/metrics/fairness")
    def fairness(request: Request) -> Response:
        return Response(state(request).step7_bytes, media_type="application/json")

    @app.get("/api/visualization/test-predictions")
    def visualization(request: Request) -> dict:
        return state(request).visualization

    @app.get("/api/reports")
    def list_reports() -> dict:
        return {"reports": [{"id": rid, "title": r["title"]} for rid, r in R.REPORTS.items()]}

    @app.get("/api/reports/{report_id}")
    def get_report(report_id: str, request: Request) -> dict:
        text = state(request).reports.get(report_id)
        if text is None:
            raise HTTPException(status_code=404, detail="Report not found")
        return {"id": report_id, "title": R.REPORTS[report_id]["title"], "markdown": text}

    @app.get("/api/figures")
    def list_figures() -> dict:
        return {"figures": [{"name": n, **f} for n, f in R.FIGURES.items()]}

    @app.get("/api/figures/{name}")
    def get_figure(name: str, request: Request) -> Response:
        data = state(request).figures.get(name)
        if data is None:
            raise HTTPException(status_code=404, detail="Figure not found")
        return Response(data, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})

    return app


app = create_app()
