from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import API_TITLE, API_VERSION
from app.core.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title=API_TITLE, version=API_VERSION, lifespan=lifespan)


@app.get("/health")
def health_check():
    return {"status": "ok"}


app.include_router(router, prefix="/api/v1", tags=["photos"])
