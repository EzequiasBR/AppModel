# Render Deploy (API)

## Prerequisites

- Repository pushed to GitHub.
- `render.yaml` in repo root.
- API files inside `api/`.

## Steps

1. Create new Render Web Service from repository.
2. Render should detect `render.yaml`.
3. Confirm:
   - `rootDir = api`
   - build command: `pip install -r requirements.txt`
   - start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Deploy and wait for build.
5. Validate:
   - `GET /health`
   - `GET /v1/models`
   - `POST /v1/predict`

## After deploy

Use the Render URL in mobile `.env`:

```env
EXPO_PUBLIC_API_BASE_URL=https://your-service.onrender.com
```

