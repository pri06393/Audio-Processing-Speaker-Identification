from dotenv import load_dotenv
load_dotenv()

from fastapi import APIRouter, UploadFile, File
import shutil
import uuid
from pipelines.whisperX import diarize_and_transcribe_bootstrap
router = APIRouter()
@router.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    temp_path = f"/tmp/{uuid.uuid4()}.wav"

    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    segments = diarize_and_transcribe_bootstrap(temp_path)

    return {
        "mode": "bootstrap",
        "segments": segments
    }
