
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from uuid import uuid4
import json
import tempfile

import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from app.config import (
    APP_NAME,
    APP_VERSION,
    CORS_ORIGINS,
    MAX_UPLOAD_MB,
    DANDI_MAX_IMPORT_MB,
)
from app.db import init_db, fetch_one, fetch_all, execute, now_iso
from app.schemas import *
from app.services.nwb_service import inspect_nwb, extract_trace
from app.services.ml_service import (
    preprocess_trace,
    train_model,
    load_model,
    FEATURES,
)
from app.services.report_service import create_report
from app.services.dandi_service import (
    list_nwb_assets,
    download_nwb_asset,
    DandiError,
)
from app.storage_service import (
    upload_file,
    download_file,
    delete_file,
)


# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

DATA_BUCKET = "opto-datasets"
ARTIFACT_BUCKET = "opto-artifacts"

# Supabase Free Storage has a limited maximum file size.
# Keep direct NWB uploads below that limit.
DIRECT_UPLOAD_LIMIT_MB = min(MAX_UPLOAD_MB, 45)


# --------------------------------------------------
# APPLICATION STARTUP
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="OptoPredict scientific ML backend",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# TEMPORARY FILE HELPERS
# --------------------------------------------------

@contextmanager
def local_dataset_path(row):
    """
    Provides a temporary local NWB path.

    DANDI datasets are downloaded from DANDI.
    Uploaded datasets are downloaded from Supabase Storage.
    """

    metadata = json.loads(row["metadata"])

    with tempfile.TemporaryDirectory() as temp_dir:

        target = Path(temp_dir) / "dataset.nwb"

        if metadata.get("source") == "DANDI":

            download_nwb_asset(
                metadata["dandiset_id"],
                metadata["dandi_version"],
                metadata["dandi_asset_id"],
                target,
                DANDI_MAX_IMPORT_MB,
            )

        else:

            download_file(
                DATA_BUCKET,
                row["path"],
                str(target),
            )

        yield target


@contextmanager
def local_storage_file(bucket, storage_path, suffix):
    """
    Downloads a stored artifact to a temporary local file.
    """

    with tempfile.TemporaryDirectory() as temp_dir:

        target = Path(temp_dir) / f"artifact{suffix}"

        download_file(
            bucket,
            storage_path,
            str(target),
        )

        yield target


# --------------------------------------------------
# DATASET HELPERS
# --------------------------------------------------

def dataset_dict(row):

    metadata = json.loads(row["metadata"])

    return {
        **metadata,
        "id": row["id"],
        "name": row["name"],
        "size_bytes": metadata.get("size_bytes"),
        "uploaded_at": row["uploaded_at"],
    }


def get_dataset(dataset_id):

    row = fetch_one(
        "SELECT * FROM datasets WHERE id=?",
        (dataset_id,),
    )

    if not row:
        raise HTTPException(404, "Dataset not found")

    return row


# --------------------------------------------------
# HEALTH
# --------------------------------------------------

@app.get("/health", response_model=HealthStatus)
def health():

    return {
        "status": "ok",
        "version": APP_VERSION,
    }


# --------------------------------------------------
# DATASETS
# --------------------------------------------------

@app.get("/datasets", response_model=list[DatasetSummary])
def list_datasets():

    rows = fetch_all(
        "SELECT * FROM datasets ORDER BY uploaded_at DESC"
    )

    return [dataset_dict(row) for row in rows]


@app.post("/datasets", response_model=DatasetSummary)
async def upload_dataset(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".nwb"):
        raise HTTPException(
            400,
            "Upload must be an .nwb file.",
        )

    dataset_id = str(uuid4())
    storage_path = f"datasets/{dataset_id}.nwb"
    size = 0

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            target = Path(temp_dir) / "dataset.nwb"

            with target.open("wb") as out:

                while chunk := await file.read(1024 * 1024):

                    size += len(chunk)

                    if size > DIRECT_UPLOAD_LIMIT_MB * 1024 * 1024:
                        raise HTTPException(
                            413,
                            f"Direct NWB uploads are limited to "
                            f"{DIRECT_UPLOAD_LIMIT_MB} MB. "
                            "For larger datasets, use DANDI import.",
                        )

                    out.write(chunk)

            metadata = inspect_nwb(str(target))

            meta = {
                key: metadata.get(key)
                for key in [
                    "session_id",
                    "subject_id",
                    "n_rois",
                    "n_trials",
                    "sampling_rate_hz",
                    "duration_s",
                ]
            }

            meta["n_trials"] = len(
                metadata.get("stimulation_epochs", [])
            )

            meta["size_bytes"] = size
            meta["source"] = "UPLOAD"

            upload_file(
                DATA_BUCKET,
                storage_path,
                str(target),
            )

        execute(
            """
            INSERT INTO datasets(id,name,path,metadata,uploaded_at)
            VALUES(?,?,?,?,?)
            """,
            (
                dataset_id,
                Path(file.filename).name,
                storage_path,
                json.dumps(meta),
                now_iso(),
            ),
        )

        return dataset_dict(
            fetch_one(
                "SELECT * FROM datasets WHERE id=?",
                (dataset_id,),
            )
        )

    except HTTPException:
        raise

    except Exception as e:

        try:
            delete_file(DATA_BUCKET, storage_path)
        except Exception:
            pass

        raise HTTPException(
            422,
            f"Could not upload or read this NWB file: {e}",
        )

    finally:
        await file.close()


# --------------------------------------------------
# DANDI DATASET IMPORT
# --------------------------------------------------

@app.get("/datasets/dandi/assets")
def list_dandi_assets(
    dandiset_id: str = "001528",
    version: str = "draft",
):

    try:

        assets = list_nwb_assets(dandiset_id, version)

        return {
            "dandiset_id": dandiset_id.zfill(6),
            "version": version,
            "count": len(assets),
            "assets": assets,
        }

    except DandiError as e:
        raise HTTPException(502, str(e))


@app.post(
    "/datasets/import-dandi",
    response_model=DatasetSummary,
)
def import_dandi_dataset(req: DandiImportRequest):

    limit_mb = min(
        req.max_size_mb,
        DANDI_MAX_IMPORT_MB,
    )

    dataset_id = str(uuid4())

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            target = Path(temp_dir) / "dataset.nwb"

            size, filename = download_nwb_asset(
                req.dandiset_id,
                req.version,
                req.asset_id,
                target,
                limit_mb,
            )

            metadata = inspect_nwb(str(target))

            meta = {
                key: metadata.get(key)
                for key in [
                    "session_id",
                    "subject_id",
                    "n_rois",
                    "n_trials",
                    "sampling_rate_hz",
                    "duration_s",
                ]
            }

            meta["n_trials"] = len(
                metadata.get("stimulation_epochs", [])
            )

            meta["size_bytes"] = size
            meta["source"] = "DANDI"
            meta["dandiset_id"] = req.dandiset_id.zfill(6)
            meta["dandi_version"] = req.version
            meta["dandi_asset_id"] = req.asset_id

        execute(
            """
            INSERT INTO datasets(id,name,path,metadata,uploaded_at)
            VALUES(?,?,?,?,?)
            """,
            (
                dataset_id,
                filename,
                "dandi",
                json.dumps(meta),
                now_iso(),
            ),
        )

        return dataset_dict(
            fetch_one(
                "SELECT * FROM datasets WHERE id=?",
                (dataset_id,),
            )
        )

    except DandiError as e:
        raise HTTPException(422, str(e))

    except Exception as e:
        raise HTTPException(
            422,
            f"Could not import or inspect this DANDI NWB asset: {e}",
        )


# --------------------------------------------------
# DATASET DETAILS
# --------------------------------------------------

@app.get(
    "/datasets/{dataset_id}",
    response_model=DatasetDetail,
)
def dataset_detail(dataset_id: str):

    row = get_dataset(dataset_id)

    try:

        with local_dataset_path(row) as target:

            meta = inspect_nwb(str(target))

        stimulation_epochs = meta.get(
            "stimulation_epochs",
            [],
        )

        stored_meta = json.loads(row["metadata"])
        stored_meta["n_trials"] = len(stimulation_epochs)

        execute(
            "UPDATE datasets SET metadata=? WHERE id=?",
            (
                json.dumps(stored_meta),
                dataset_id,
            ),
        )

        row = get_dataset(dataset_id)

        return {
            **dataset_dict(row),
            "description": meta.get("description"),
            "rois": meta["rois"],
            "stimulation_epochs": stimulation_epochs,
            "series": meta.get("series", []),
        }

    except Exception as e:
        raise HTTPException(422, str(e))


# --------------------------------------------------
# DELETE DATASET
# --------------------------------------------------

@app.delete(
    "/datasets/{dataset_id}",
    status_code=204,
)
def delete_dataset(dataset_id: str):

    row = get_dataset(dataset_id)
    metadata = json.loads(row["metadata"])

    if metadata.get("source") != "DANDI":

        delete_file(
            DATA_BUCKET,
            row["path"],
        )

    prep_rows = fetch_all(
        "SELECT id,result_path FROM preprocessing WHERE dataset_id=?",
        (dataset_id,),
    )

    for prep in prep_rows:

        if prep.get("result_path"):

            delete_file(
                ARTIFACT_BUCKET,
                prep["result_path"],
            )

        model_rows = fetch_all(
            """
            SELECT id,artifact_path
            FROM models
            WHERE preprocessing_run_id=?
            """,
            (prep["id"],),
        )

        for model in model_rows:

            if model.get("artifact_path"):

                delete_file(
                    ARTIFACT_BUCKET,
                    model["artifact_path"],
                )

            execute(
                "DELETE FROM predictions WHERE model_id=?",
                (model["id"],),
            )

        execute(
            "DELETE FROM models WHERE preprocessing_run_id=?",
            (prep["id"],),
        )

    execute(
        "DELETE FROM preprocessing WHERE dataset_id=?",
        (dataset_id,),
    )

    execute(
        "DELETE FROM datasets WHERE id=?",
        (dataset_id,),
    )


# --------------------------------------------------
# NEURONAL TRACE
# --------------------------------------------------

@app.get(
    "/datasets/{dataset_id}/traces/{roi_id}",
    response_model=Trace,
)
def dataset_trace(dataset_id: str, roi_id: str):

    row = get_dataset(dataset_id)

    try:

        with local_dataset_path(row) as target:

            t, y = extract_trace(
                str(target),
                roi_id,
            )

        trace_config = {
            "baseline_method": "percentile",
            "baseline_percentile": 20,
            "baseline_window_s": 1.0,
            "detrend": False,
            "smoothing_window_frames": 1,
            "normalization": "none",
        }

        dff = preprocess_trace(
            t,
            y,
            [],
            trace_config,
        )

        return {
            "roi_id": roi_id,
            "time_s": t,
            "dff": dff.tolist(),
        }

    except Exception as e:
        raise HTTPException(422, str(e))


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

@app.get(
    "/preprocessing/runs",
    response_model=list[PreprocessingRun],
)
def list_preprocessing():

    rows = fetch_all(
        "SELECT * FROM preprocessing ORDER BY created_at DESC"
    )

    return [prep_public(row) for row in rows]


def prep_public(row):

    return {
        "id": row["id"],
        "dataset_id": row["dataset_id"],
        "status": row["status"],
        "created_at": row["created_at"],
        "config": json.loads(row["config"]),
        "n_samples": row["n_samples"],
        "n_features": row["n_features"],
        "error": row["error"],
    }


@app.post(
    "/preprocessing/runs",
    response_model=PreprocessingRun,
)
def create_preprocessing(req: PreprocessingRequest):

    ds = get_dataset(req.dataset_id)

    rid = str(uuid4())
    created = now_iso()
    config = req.config.model_dump()

    execute(
        """
        INSERT INTO preprocessing(
            id,dataset_id,status,created_at,config
        )
        VALUES(?,?,?,?,?)
        """,
        (
            rid,
            req.dataset_id,
            "running",
            created,
            json.dumps(config),
        ),
    )

    try:

        if config.get("neuropil_correction"):
            raise ValueError(
                "Neuropil correction is not enabled until this NWB file "
                "provides a validated neuropil trace-to-ROI mapping."
            )

        if config.get("normalization") != "none":
            raise ValueError(
                "Training preserves physical ΔF/F units. "
                "Set normalization='none'; SVR scales input features internally."
            )

        with local_dataset_path(ds) as target:

            meta = inspect_nwb(str(target))
            epochs = meta["stimulation_epochs"]

            if not epochs:
                raise ValueError(
                    "No stimulation epochs were found in NWB interval tables. "
                    "Add/verify stimulation annotations before preprocessing."
                )

            rows = []

            for roi in meta["rois"]:

                t, signal = extract_trace(
                    str(target),
                    roi["id"],
                )

                t_arr = np.asarray(t, dtype=float)

                for ep in epochs:

                    start = float(ep["start_s"])
                    stop = float(ep["stop_s"])

                    try:

                        processed = preprocess_trace(
                            t,
                            signal,
                            [ep],
                            config,
                        )

                    except ValueError:
                        continue

                    mask = (
                        (t_arr >= stop)
                        & (
                            t_arr
                            <= stop + config["post_stimulus_s"]
                        )
                    )

                    if not np.any(mask):
                        continue

                    response_values = processed[mask]

                    if not np.all(np.isfinite(response_values)):
                        continue

                    params = {
                        key: ep.get(key)
                        for key in FEATURES
                    }

                    if params.get("duration_s") is None:
                        params["duration_s"] = stop - start

                    rows.append({
                        **params,
                        "target_dff": float(
                            np.max(response_values)
                        ),
                        "group_id": (
                            f"{round(start, 6)}_{round(stop, 6)}"
                        ),
                        "roi_id": roi["id"],
                    })

        rows = [
            row
            for row in rows
            if np.isfinite(
                row.get("target_dff", np.nan)
            )
        ]

        if len(rows) < 12:
            raise ValueError(
                f"Only {len(rows)} labelled ROI-by-stimulation "
                "samples were extracted; at least 12 are required for training."
            )

        available_features = [
            feature
            for feature in FEATURES
            if all(
                row.get(feature) is not None
                for row in rows
            )
        ]

        varying_features = [
            feature
            for feature in available_features
            if len({
                row.get(feature)
                for row in rows
            }) > 1
        ]

        storage_path = f"preprocessing/prep_{rid}.json"

        with tempfile.TemporaryDirectory() as temp_dir:

            result_path = Path(temp_dir) / "preprocessing.json"

            result_path.write_text(
                json.dumps(rows),
                encoding="utf-8",
            )

            upload_file(
                ARTIFACT_BUCKET,
                storage_path,
                str(result_path),
            )

        execute(
            """
            UPDATE preprocessing
            SET status='completed',
                result_path=?,
                n_samples=?,
                n_features=?
            WHERE id=?
            """,
            (
                storage_path,
                len(rows),
                len(varying_features),
                rid,
            ),
        )

    except Exception as e:

        execute(
            """
            UPDATE preprocessing
            SET status='failed',error=?
            WHERE id=?
            """,
            (
                str(e),
                rid,
            ),
        )

    return prep_public(
        fetch_one(
            "SELECT * FROM preprocessing WHERE id=?",
            (rid,),
        )
    )


# --------------------------------------------------
# MACHINE LEARNING MODELS
# --------------------------------------------------

@app.get(
    "/models",
    response_model=list[TrainedModel],
)
def list_models():

    rows = fetch_all(
        "SELECT * FROM models ORDER BY created_at DESC"
    )

    return [model_public(row) for row in rows]


def model_public(row):

    return {
        "id": row["id"],
        "name": row["name"],
        "algorithm": row["algorithm"],
        "status": row["status"],
        "created_at": row["created_at"],
        "preprocessing_run_id": row["preprocessing_run_id"],
        "hyperparameters": json.loads(row["hyperparameters"]),
        "metrics": (
            json.loads(row["metrics"])
            if row["metrics"]
            else None
        ),
        "feature_importances": (
            json.loads(row["feature_importances"])
            if row["feature_importances"]
            else None
        ),
        "error": row["error"],
    }


@app.post(
    "/models/train",
    response_model=TrainedModel,
)
def train(req: TrainRequest):

    prep = fetch_one(
        "SELECT * FROM preprocessing WHERE id=?",
        (req.preprocessing_run_id,),
    )

    if not prep:
        raise HTTPException(
            404,
            "Preprocessing run not found",
        )

    mid = str(uuid4())
    created = now_iso()
    params = req.hyperparameters

    execute(
        """
        INSERT INTO models(
            id,algorithm,status,created_at,
            preprocessing_run_id,hyperparameters
        )
        VALUES(?,?,?,?,?,?)
        """,
        (
            mid,
            req.algorithm,
            "running",
            created,
            req.preprocessing_run_id,
            json.dumps(params),
        ),
    )

    try:

        if prep["status"] != "completed" or not prep["result_path"]:
            raise ValueError(
                "Only completed preprocessing runs can be used for training."
            )

        artifact_storage_path = f"models/model_{mid}.joblib"

        with local_storage_file(
            ARTIFACT_BUCKET,
            prep["result_path"],
            ".json",
        ) as prep_path:

            rows = json.loads(
                prep_path.read_text(encoding="utf-8")
            )

            with tempfile.TemporaryDirectory() as temp_dir:

                artifact = Path(temp_dir) / f"model_{mid}.joblib"

                (
                    metrics,
                    observed,
                    predicted,
                    importances,
                ) = train_model(
                    rows,
                    req.algorithm,
                    params,
                    req.test_size,
                    req.random_seed,
                    req.cv_folds,
                    artifact,
                )

                upload_file(
                    ARTIFACT_BUCKET,
                    artifact_storage_path,
                    str(artifact),
                )

        execute(
            """
            UPDATE models
            SET status='completed',
                artifact_path=?,
                metrics=?,
                feature_importances=?,
                evaluation=?
            WHERE id=?
            """,
            (
                artifact_storage_path,
                json.dumps(metrics),
                (
                    json.dumps(importances)
                    if importances
                    else None
                ),
                json.dumps({
                    "observed": observed,
                    "predicted": predicted,
                }),
                mid,
            ),
        )

    except Exception as e:

        execute(
            """
            UPDATE models
            SET status='failed',error=?
            WHERE id=?
            """,
            (
                str(e),
                mid,
            ),
        )

    return model_public(
        fetch_one(
            "SELECT * FROM models WHERE id=?",
            (mid,),
        )
    )


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

@app.get(
    "/models/{model_id}/evaluation",
    response_model=ModelEvaluation,
)
def evaluation(model_id: str):

    row = fetch_one(
        "SELECT * FROM models WHERE id=?",
        (model_id,),
    )

    if not row:
        raise HTTPException(
            404,
            "Model not found",
        )

    if row["status"] != "completed" or not row["evaluation"]:
        raise HTTPException(
            409,
            "Model evaluation is available only for completed models.",
        )

    return {
        "model_id": model_id,
        **json.loads(row["evaluation"]),
    }


# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

@app.get(
    "/predictions",
    response_model=list[Prediction],
)
def list_predictions():

    out = []

    rows = fetch_all(
        "SELECT * FROM predictions ORDER BY created_at DESC"
    )

    for row in rows:

        out.append({
            "id": row["id"],
            "model_id": row["model_id"],
            "created_at": row["created_at"],
            "stimulation": json.loads(row["stimulation"]),
            **json.loads(row["result"]),
        })

    return out


@app.post(
    "/predictions",
    response_model=Prediction,
)
def predict(req: PredictionRequest):

    row = fetch_one(
        "SELECT * FROM models WHERE id=?",
        (req.model_id,),
    )

    if not row:
        raise HTTPException(
            404,
            "Model not found",
        )

    if row["status"] != "completed" or not row["artifact_path"]:
        raise HTTPException(
            409,
            "Only completed models can generate predictions.",
        )

    try:

        with local_storage_file(
            ARTIFACT_BUCKET,
            row["artifact_path"],
            ".joblib",
        ) as artifact:

            model, feature_names = load_model(str(artifact))

            stim = req.stimulation.model_dump()

            missing = [
                name
                for name in feature_names
                if name not in stim
            ]

            if missing:
                raise ValueError(
                    f"Prediction request is missing model features: {missing}"
                )

            x = np.asarray(
                [[float(stim[name]) for name in feature_names]],
                dtype=float,
            )

            peak = float(
                model.predict(x)[0]
            )

        if not np.isfinite(peak):
            raise ValueError(
                "Model returned a non-finite prediction."
            )

    except Exception as e:
        raise HTTPException(
            422,
            f"Prediction failed: {e}",
        )

    prediction_id = str(uuid4())
    created = now_iso()

    result = {
        "predicted_peak_dff": peak,
        "prediction_type": "peak_delta_f_over_f",
    }

    execute(
        """
        INSERT INTO predictions(
            id,model_id,created_at,stimulation,result
        )
        VALUES(?,?,?,?,?)
        """,
        (
            prediction_id,
            req.model_id,
            created,
            json.dumps(stim),
            json.dumps(result),
        ),
    )

    return {
        "id": prediction_id,
        "model_id": req.model_id,
        "created_at": created,
        "stimulation": stim,
        **result,
    }


# --------------------------------------------------
# REPORTS
# --------------------------------------------------

@app.post(
    "/reports",
    response_model=Report,
)
def create_report_endpoint(req: ReportRequest):

    if not req.model_ids:
        raise HTTPException(
            400,
            "Select at least one model.",
        )

    models = []

    for mid in req.model_ids:

        row = fetch_one(
            "SELECT * FROM models WHERE id=?",
            (mid,),
        )

        if not row:
            raise HTTPException(
                404,
                f"Model {mid} not found.",
            )

        models.append(model_public(row))

    rid = str(uuid4())
    created = now_iso()
    storage_path = f"reports/{rid}.{req.format}"

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / f"{rid}.{req.format}"

            create_report(
                path,
                req.format,
                req.title,
                models,
            )

            upload_file(
                ARTIFACT_BUCKET,
                storage_path,
                str(path),
            )

    except Exception as e:
        raise HTTPException(
            500,
            f"Report generation failed: {e}",
        )

    execute(
        """
        INSERT INTO reports(
            id,title,created_at,format,path
        )
        VALUES(?,?,?,?,?)
        """,
        (
            rid,
            req.title,
            created,
            req.format,
            storage_path,
        ),
    )

    return {
        "id": rid,
        "title": req.title,
        "created_at": created,
        "format": req.format,
        "download_url": f"/reports/{rid}/download",
    }


@app.get(
    "/reports",
    response_model=list[Report],
)
def list_reports():

    rows = fetch_all(
        "SELECT * FROM reports ORDER BY created_at DESC"
    )

    return [
        {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "format": row["format"],
            "download_url": f"/reports/{row['id']}/download",
        }
        for row in rows
    ]


@app.get("/reports/{report_id}/download")
def download_report(report_id: str):

    row = fetch_one(
        "SELECT * FROM reports WHERE id=?",
        (report_id,),
    )

    if not row:
        raise HTTPException(
            404,
            "Report not found.",
        )

    temp_dir = tempfile.TemporaryDirectory()

    try:

        path = Path(temp_dir.name) / f"{report_id}.{row['format']}"

        download_file(
            ARTIFACT_BUCKET,
            row["path"],
            str(path),
        )

        return FileResponse(
            path,
            filename=path.name,
            background=BackgroundTask(temp_dir.cleanup),
        )

    except Exception as e:

        temp_dir.cleanup()

        raise HTTPException(
            404,
            f"Could not retrieve report: {e}",
        )
