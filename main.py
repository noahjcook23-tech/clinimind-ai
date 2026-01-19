from fastapi import FastAPI
from pydantic import BaseModel
import math

app = FastAPI(title="CliniMind AI")

DSM_PROFILES = {
    "PTSD": {
        "trauma_exposure": 0.95,
        "nightmares": 0.9,
        "avoidance": 0.9,
        "hypervigilance": 0.85,
        "emotional_numbing": 0.85
    },
    "Panic Disorder": {
        "panic_attacks": 0.95,
        "fear_of_future_attacks": 0.9,
        "avoidance": 0.6,
        "hypervigilance": 0.5
    },
    "GAD": {
        "excessive_worry": 0.95,
        "restlessness": 0.85,
        "muscle_tension": 0.8,
        "sleep_disturbance": 0.75
    },
    "Major Depressive Disorder": {
        "depressed_mood": 0.95,
        "anhedonia": 0.95,
        "fatigue": 0.8,
        "worthlessness": 0.85,
        "sleep_disturbance": 0.75
    }
}

class SymptomInput(BaseModel):
    symptoms: dict

def cosine_similarity(a, b):
    dot = sum(a[k] * b.get(k, 0) for k in a)
    mag_a = math.sqrt(sum(v*v for v in a.values()))
    mag_b = math.sqrt(sum(v*v for v in b.values()))
    if mag_a == 0 or mag_b == 0:
        return 0
    return dot / (mag_a * mag_b)

@app.post("/diagnose")
def diagnose(input: SymptomInput):
    client_vector = input.symptoms
    results = []

    for diagnosis, profile in DSM_PROFILES.items():
        score = cosine_similarity(client_vector, profile)
        results.append({
            "diagnosis": diagnosis,
            "confidence": round(score, 2)
        })

    results = sorted(results, key=lambda x: x["confidence"], reverse=True)

    return {
        "primary_diagnosis": results[0],
        "differential": results,
        "clinical_reasoning": f\"{results[0]['diagnosis']} best matches the symptom pattern.\"
    }

