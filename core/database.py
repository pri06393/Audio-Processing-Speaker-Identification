import os
import torch
import numpy as np
import uuid # Better than hash() for persistent IDs
from speechbrain.inference.speaker import EncoderClassifier
from qdrant_client import QdrantClient
from qdrant_client.http import models

# Reference to your preprocessing logic
from pipelines.preprocess import load_and_standardize, run_vad, reduce_noise, loudness_normalize

class SpeakerManager:
    def __init__(self):
        self.client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
        self.collection_name = "speaker_fingerprints"
        
        # Initialize Encoder (192-dim)
        self.encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device":"cpu"}
        )

    def generate_embedding(self, audio_array):
        """Converts audio array into a 192-dimensional vector."""
        signal = torch.from_numpy(audio_array).unsqueeze(0)
        with torch.no_grad():
            embeddings = self.encoder.encode_batch(signal)
        return embeddings.squeeze().cpu().numpy().tolist()

    def enroll_doctor(self, doctor_id, audio_path):
        """Uses the shared preprocess.py logic to clean and store voice."""
        print(f"🔄 Processing reference audio for: {doctor_id}")
        
        # --- CALLING YOUR PREPROCESS.PY FUNCTIONS ---
        audio, sr = load_and_standardize(audio_path)
        speech_only, _ = run_vad(audio, sr)
        denoised = reduce_noise(speech_only, sr)
        final_audio = loudness_normalize(denoised, sr)
        
        # Generate Vector
        vector = self.generate_embedding(final_audio)
        
        # Generate a consistent ID based on the doctor's name
        # This is safer than hash() which can change between sessions
        point_id = int(uuid.uuid5(uuid.NAMESPACE_DNS, doctor_id).int & (1<<63)-1)

        # Upload to Qdrant
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={"speaker_name": doctor_id, "role": "doctor"}
                )
            ]
        )
        print(f"✅ {doctor_id} enrolled. Ready for verification.")

if __name__ == "__main__":
    # Ensure environment variables are loaded (using python-dotenv)
    from dotenv import load_dotenv
    load_dotenv()
    
    manager = SpeakerManager()
    manager.enroll_doctor("Dr_Sahoo", "../data/doctor_reference.wav")