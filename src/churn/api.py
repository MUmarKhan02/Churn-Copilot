"""The churn prediction service: a validated, versioned, logged FastAPI app."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.churn import registry
from src.churn.monitor import PredictionLog, drift_report, summarise
from src.churn.schemas import BatchRequest, BatchResponse, Customer, Prediction, to_frame

log = logging.getLogger("churn-api")


def create_app(registry_dir="models/registry", log_path="reports/predictions.jsonl", reference_path="models/reference.parquet"):
    @asynccontextmanager
    async def lifespan(app):
        bundle, meta = registry.load(registry_dir)
        app.state.model = bundle["model"]
        app.state.threshold = bundle["threshold"]
        app.state.meta = meta
        app.state.warnings = registry.env_warnings(meta)
        for w in app.state.warnings:
            log.warning("environment differs from training: %s", w)
        app.state.log = PredictionLog(log_path)
        ref = Path(reference_path)
        app.state.reference = pd.read_parquet(ref) if ref.exists() else None
        yield

    app = FastAPI(title="Churn API", version="1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def bad_input(request, exc):
        problems = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "(whole record)", "problem": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": "invalid input", "problems": problems})

    def score(customers):
        X = to_frame(customers)
        probs = app.state.model.predict_proba(X)[:, 1]
        out = []
        for c, p in zip(customers, probs):
            flagged = bool(p >= app.state.threshold)
            app.state.log.write(c.features(), float(p), flagged, app.state.meta["version"])
            out.append(Prediction(customer_id=c.customer_id, churn_probability=round(float(p), 4), flagged=flagged, threshold=app.state.threshold, model_version=app.state.meta["version"]))
        return out


    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": app.state.meta["version"], "warnings": app.state.warnings}

    @app.get("/version")
    def version():
        m = app.state.meta
        return {"version": m["version"], "created": m["created"], "sha256": m["sha256"][:12], "threshold": m["threshold"], "metrics": m["metrics"], "notes": m["notes"], "trained_with": {"sklearn": m["sklearn"], "xgboost": m["xgboost"], "python": m["python"]}}

    @app.post("/predict", response_model=Prediction)
    def predict(customer: Customer):
        return score([customer])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(batch: BatchRequest):
        return {"predictions": score(batch.customers)}

    @app.get("/monitor")
    def monitor(min_rows: int = 200):
        log_df = app.state.log.read()
        if app.state.reference is None:
            raise HTTPException(status_code=503, detail="no reference data was loaded")
        if len(log_df) < min_rows:
            return {"status": "not enough data", "rows": len(log_df), "needed": min_rows}
        report = drift_report(app.state.reference, log_df)
        out = summarise(log_df, app.state.meta["metrics"].get("flag_rate_test"))
        out.update({"status": report.iloc[0]["status"], "worst_feature": report.iloc[0]["feature"], "top": report.head(5)[["feature", "psi", "status"]].to_dict("records")})
        return out

    return app


app = create_app()


