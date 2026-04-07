import logging
import sys
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import Settings
from app.llm_client import LLMClient
from app.schemas import GenerateRequest, GenerateResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

settings = Settings()
llm_client = LLMClient(settings)

app = FastAPI(title="vLLM Gateway")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if x_api_key != settings.API_KEY:
        logger.info("Rejected request: invalid or missing API key")
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
async def info() -> dict[str, str | bool]:
    """Public metadata for the test UI (no API key)."""
    return {
        "model_name": settings.MODEL_NAME,
        "completions_mode": settings.VLLM_USE_COMPLETIONS,
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(
    body: GenerateRequest,
    _: None = Depends(verify_api_key),
) -> GenerateResponse:
    prompt_len = len(body.prompt or "")
    msg_count = len(body.messages or [])
    logger.info("Generate request received (prompt_len=%d, messages=%d)", prompt_len, msg_count)
    msgs = [{"role": m.role, "content": m.content} for m in body.messages] if body.messages else None
    try:
        text = await llm_client.generate(prompt=body.prompt, messages=msgs)
    except RuntimeError as e:
        logger.error("Generate failed: %s", e)
        raise HTTPException(status_code=502, detail=str(e)) from e
    return GenerateResponse(response=text)


_frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if _frontend_dir.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(_frontend_dir), html=True),
        name="frontend",
    )


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        log_level="info",
    )
