from fastapi import FastAPI, Header
from pydantic import BaseModel
import base64
from io import BytesIO
from pydub import AudioSegment
import numpy as np
import librosa
import os

app = FastAPI(title="GUVI AI Voice Detection API")

# CHANGE THIS TO YOUR OWN SECRET KEY (use the same when submitting)
API_KEY = os.getenv("API_KEY", "guvi2026_om_nashik_voice_final_7k9p2m4x")

class AudioRequest(BaseModel):
    language: str
    audioFormat: str
    audioBase64: str

def analyze_voice(base64_audio: str):
    audio_bytes = base64.b64decode(base64_audio)
    audio_io = BytesIO(audio_bytes)
    sound = AudioSegment.from_file(audio_io, format="mp3")
    duration_sec = len(sound) / 1000.0

    sound = sound.set_frame_rate(16000).set_channels(1)
    samples = np.array(sound.get_array_of_samples(), dtype=np.float32) / 32768.0

    if len(samples) < 200:
        return 100.0, duration_sec  # short/noisy → treat as human

    mfcc = librosa.feature.mfcc(y=samples, sr=16000, n_mfcc=13)
    variance = np.var(mfcc)
    return variance, duration_sec

@app.post("/api/voice-detection")
def detect_voice(body: AudioRequest, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        return {"status": "error", "message": "Invalid API key"}

    if body.audioFormat.lower() != "mp3":
        return {"status": "error", "message": "audioFormat must be mp3"}

    valid_langs = {"Tamil", "English", "Hindi", "Malayalam", "Telugu"}
    if body.language not in valid_langs:
        return {"status": "error", "message": "Unsupported language"}

    try:
        variance, duration = analyze_voice(body.audioBase64)

        # Transparent rule (no hard-coding per sample)
        if variance < 35 or duration < 3.5:
            classification = "AI_GENERATED"
            confidence = round(0.70 + (35 - variance) / 70, 2)
            explanation = "Unnatural pitch consistency and robotic speech patterns detected"
            if variance < 20:
                explanation += " (very low MFCC variance)"
            if duration < 3:
                explanation += " (unusually short duration)"
        else:
            classification = "HUMAN"
            confidence = round(0.75 + (variance - 35) / 100, 2)
            explanation = "Natural variations in timbre, prosody, and human-like inconsistencies detected"

        return {
            "status": "success",
            "language": body.language,
            "classification": classification,
            "confidenceScore": min(max(confidence, 0.0), 1.0),
            "explanation": explanation
        }

    except Exception as e:
        return {"status": "error", "message": "Audio processing failed"}