# OptoPredict backend API notes

- JSON fields use `snake_case`.
- Errors use FastAPI's `{ "detail": "..." }` format.
- Configure CORS with the exact deployed frontend origin when a frontend is connected.
- Preprocessing runs and models must have `status="completed"` before downstream use.
- The first ML target is trial-level peak ΔF/F, not a time-resolved waveform.
- `POST /predictions` and `GET /predictions` return `predicted_peak_dff` plus `prediction_type="peak_delta_f_over_f"`; there are no synthetic `time_s` or `predicted_dff` arrays.
- Model evaluation returns held-out observed and predicted peak ΔF/F values. Model metrics include R², RMSE, MAE, cross-validation R², sample counts, features used, and whether a grouped split was used.
- The backend groups all ROI/channel samples from the same stimulation epoch during train/test splitting when group identifiers are available.
- DANDI import is one NWB asset per request, bounded by `DANDI_MAX_IMPORT_MB`.
