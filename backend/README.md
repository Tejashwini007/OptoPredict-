# OptoPredict Backend

Python/FastAPI research backend for importing NWB recordings, extracting neuronal or fiber-photometry signals, building stimulation-response samples, training regression models, and returning scalar peak-response predictions.

## Scientific scope and honest limits

- NWB ingestion supports common `Fluorescence/RoiResponseSeries` and common fiber-photometry `TimeSeries` layouts. For photometry, it prefers an explicit DFF/ΔF/F series; if unavailable, it prefers a calcium-sensitive channel and excludes obvious 405 nm/isosbestic reference channels. Every NWB layout must still be checked against a real file.
- Stimulation events are read from explicit NWB `trials` and `TimeIntervals` tables. Missing parameters are left missing; they are never guessed from filenames or replaced with zero.
- Each labelled sample is one ROI/channel × stimulation event. The target is the maximum ΔF/F during the stimulation interval plus the configured post-stimulation window, using that event's own pre-stimulation baseline.
- The first model predicts **trial-level peak ΔF/F**, not a time-resolved waveform. `POST /predictions` therefore returns `predicted_peak_dff`; it does not invent a time series.
- The training split groups all ROI observations from the same stimulation event together to reduce trial-level leakage. It is not a substitute for validation across independent animals, sessions, or laboratories. Reported metrics are exploratory unless that external validation is performed.
- The model pools ROI/channel observations. It is not an ROI-specific model. A future version can include ROI identity or train per-ROI models when enough repeated observations exist.
- Neuropil correction is not applied: a valid neuropil signal and ROI mapping must be present before that can be implemented scientifically.

## Local setup

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

Run tests:

```bash
python -m pytest -q
```

## Storage and deployment

Set `STORAGE_DIR` to a writable persistent volume. This directory stores NWB files, SQLite metadata, preprocessing JSON, trained model artifacts, and reports. If the hosting provider uses an ephemeral filesystem, those files can disappear after restarts/redeploys. Do not commit NWB data or generated model artifacts to Git.

Relevant environment variables:

| Variable | Default | Purpose |
|---|---:|---|
| `STORAGE_DIR` | `./storage` | Persistent application data root |
| `MAX_UPLOAD_MB` | `2048` | Maximum user-uploaded NWB size |
| `DANDI_MAX_IMPORT_MB` | `512` | Server-side cap for a single DANDI asset |
| `CORS_ORIGINS` | localhost origins | Comma-separated exact frontend origins |
| `APP_VERSION` | `0.2.0` | API version |

The Render blueprint uses `/var/data`; attach a persistent disk at that path in the Render service configuration. Hosting request timeouts, memory, and disk quotas may be lower than the application limits.

## DANDI import

The backend lists individual NWB assets and imports one selected asset. It never downloads an entire Dandiset.

1. `GET /datasets/dandi/assets?dandiset_id=001528&version=draft`
2. Choose an asset ID whose reported size is below the server cap.
3. `POST /datasets/import-dandi` with:

```json
{
  "dandiset_id": "001528",
  "version": "draft",
  "asset_id": "<asset UUID from the listing>",
  "max_size_mb": 512
}
```

DANDI documentation: https://docs.dandiarchive.org/api/rest-api/ and https://docs.dandiarchive.org/user-guide-using/accessing-data/downloading/.

An imported file is not automatically suitable for model training. Inspect `GET /datasets/{id}` and verify that the file contains usable neuronal signal series and stimulation epochs with enough varying, numeric stimulation metadata. Dataset 001528 is a fiber-photometry Dandiset and its NWB layout must be validated against the selected session before claiming compatibility.

## End-to-end workflow

1. Import a local NWB file with `POST /datasets` or a DANDI asset with `POST /datasets/import-dandi`.
2. Inspect `GET /datasets/{id}`. It returns detected channels/ROIs, signal-series information, and explicit stimulation epochs.
3. Retrieve a channel trace with `GET /datasets/{id}/traces/{roi_id}`.
4. Create a preprocessing run with `POST /preprocessing/runs`.
5. Train one of `random_forest`, `svr`, or `gradient_boosting` using `POST /models/train`.
6. Read evaluation data from `GET /models/{id}/evaluation` and model metrics from `GET /models`.
7. Predict a scalar peak response using `POST /predictions`.

## API endpoints

- `GET /health`
- `GET, POST /datasets`
- `GET /datasets/dandi/assets`
- `POST /datasets/import-dandi`
- `GET, DELETE /datasets/{id}`
- `GET /datasets/{id}/traces/{roi_id}`
- `GET, POST /preprocessing/runs`
- `GET /models`, `POST /models/train`
- `GET /models/{id}/evaluation`
- `GET, POST /predictions`
- `GET, POST /reports`
- `GET /reports/{id}/download`

All JSON fields use `snake_case`; errors use FastAPI's `{ "detail": "..." }` format.

## Security and production readiness

This is a single-tenant research prototype, not a hardened public service. Before public deployment, add authentication/authorization, rate limiting, upload quotas/scanning, request timeouts, background task execution for long imports/training, structured logs, database backups, and object storage for large NWB assets. Restrict CORS to the exact deployed frontend origin once the frontend exists.
