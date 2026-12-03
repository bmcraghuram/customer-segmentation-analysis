from pathlib import Path
import os
from pydantic import BaseModel, Field

ROOT = Path(os.environ.get("CUSTOMERIQ_ROOT",Path(__file__).resolve().parent.parent)).resolve()

class Settings(BaseModel):
    seed: int = 20261203
    threads: int = Field(default=2, ge=1, le=8)
    batch_limit: int = Field(default=2000, ge=1, le=10000)
    upload_bytes: int = 2_000_000
    threshold: float = .5
    artifact_version: int = 1

SETTINGS = Settings()
RUN = ROOT / "runs" / "v1"
HANDOFF = ROOT / "technical_handoff"
