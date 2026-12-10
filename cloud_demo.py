"""Public, read-only PrognosAI research demonstration with prediction support."""
from pathlib import Path
from fastapi import FastAPI, Request
from starlette.responses import JSONResponse
from starlette.staticfiles import StaticFiles
from backend.main import app as backend_app

DIST = Path(__file__).resolve().parent / 'dashboard-dist'
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

@app.middleware('http')
async def restrict_writes(request: Request, call_next):
    path = request.url.path.rstrip('/')
    # Keep the same read-only policy as the temporary public demo.
    if request.method not in ('GET', 'HEAD', 'OPTIONS') and not (
        request.method == 'POST' and path == '/demo-api/api/v1/predict'
    ):
        return JSONResponse({'detail': 'This operation is disabled in the public demo.'}, status_code=403)
    response = await call_next(request)
    if path.startswith('/demo-api'):
        response.headers['Cache-Control'] = 'no-store'
    return response

@app.get('/healthz')
def healthz():
    return {'status': 'ok'}

app.mount('/demo-api', backend_app)
app.mount('/', StaticFiles(directory=str(DIST), html=True), name='dashboard')
