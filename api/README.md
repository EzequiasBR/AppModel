# Lotomodel IA API

FastAPI service that:

- loads `fusion_advanced_rank1/2/3.pkl`  at startup,
- builds weighted ensemble scores (`0.5 / 0.3 / 0.2`),
- applies balancing constraints (25 even, 25 odd, 5 per decade),
- returns a 50-number game.

## Endpoints

- `GET /health`
- `GET /v1/models`
- `POST /v1/predict`

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Tests

```powershell
pytest -q
```

