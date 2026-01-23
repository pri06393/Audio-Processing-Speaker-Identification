from fastapi import FastAPI
from api.routes import router
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="Speaker Attributed Transcription API",
    version="1.0"
)

app.include_router(router)
