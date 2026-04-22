# My Traffic System

This directory contains the custom application layer built on top of LibCity.
The current production path is intentionally narrow:

- Task: traffic flow prediction
- Model: `AGCRN`
- Dataset: `PEMSD4`
- Backend: FastAPI inference and LLM-assisted decision service
- Frontend: Vite + React + TypeScript dashboard

The code here is optimized for a runnable demo system rather than a generic
research launcher. Legacy compatibility remains in place where needed, but the
mainline workflow is `AGCRN + PEMSD4`.

## Key Components

- `api_server.py`
  FastAPI entrypoint. Exposes `/api/predict` and `/api/llm_decision`.
- `persistent_inference.py`
  Long-lived inference engine for the default `AGCRN + PEMSD4` path.
- `persistence.py`
  SQLite-based persistence for prediction records, decision records, and
  service logs.
- `data_generator.py`
  Synthetic point-traffic dataset generator for runtime demo scenarios.
- `engine/`
  Thin adapters around LibCity config, dataset, model, and executor loading.
- `frontend/`
  Dashboard UI for KPI cards, forecast curves, and spatial heatmaps.
- `weights/`
  Default exported weights and config snapshot used by the service.

## Quick Start

Install Python dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Start the backend:

```bash
uvicorn my_traffic_system.api_server:app --host 0.0.0.0 --port 8000
```

Start the frontend:

```bash
cd my_traffic_system/frontend
npm install
npm run dev
```

Backend docs are available at:

- `http://127.0.0.1:8000/docs`

## Training

Train and export the default weight file:

```bash
python my_traffic_system/train_flow_model.py --gpu true --gpu_id 0 --max_epoch 30 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

Evaluate an existing cached experiment and refresh the exported weight file:

```bash
python my_traffic_system/train_flow_model.py --train false --gpu true --gpu_id 0 --exp_id 20260321 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

## API Summary

### `POST /api/predict`

Used for online traffic inference.

Main response fields:

- `predictions`
- `actual_series`
- `historical_input_series`
- `kpi_snapshot`
- `spatial_heatmap`
- `model_metrics`

### `POST /api/llm_decision`

Converts congestion indicators into a structured response plan and returns:

- `strategy_text`
- `structured_strategy`
- `optimized_adjustments`
- `optimized_curve`

If no external LLM key is configured, the backend falls back to a local mock
decision policy.

## Local Settings

Optional local secrets and provider settings can be stored in:

- `my_traffic_system/local_settings.json`

Use `local_settings.example.json` as the template. The local settings file is
ignored by Git.

## Runtime Files

Runtime cache and SQLite data live under:

- `my_traffic_system/runtime_cache/`

These files are local runtime artifacts and should not be committed.
