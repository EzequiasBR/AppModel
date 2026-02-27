# Local Setup

## 1) API (FastAPI)

```powershell
cd api
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```powershell
curl http://127.0.0.1:8000/health
```

Run tests:

```powershell
pytest -q
```

## 2) Mobile (Expo)

```powershell
cd mobile
npm install
```

Create `.env` in `mobile/`:

```env
EXPO_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

Start:

```powershell
npm run start
```

## Notes

- Android emulator can use `http://10.0.2.2:8000`.
- Physical Android device must reach your API host on the same network or public URL.

