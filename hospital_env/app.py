from fastapi import FastAPI
from server.environment import HospitalEnv, HospitalAction
import uvicorn
from openenv.core.env_server.http_server import create_app

# The user explicitly wants a GET / endpoint, which create_app might not have natively.
# Wait, let's just make the app with create_app and add a GET / to it:
try:
    from models import HospitalObservation
except ImportError:
    from hospital_env.models import HospitalObservation

_base_app = create_app(
    HospitalEnv,
    HospitalAction,
    HospitalObservation,
    env_name="hospital_env",
    max_concurrent_envs=1,
)

# Actually, the user says "Ensure app.py exposes: GET /, POST /reset, POST /step, GET /state".
# To be absolutely sure, let's just build a manual wrapper or rely on create_app which might already do this.
# Instead of guessing what create_app exposes exactly, a safe approach is to use create_app but explicitly ensure GET / works.
app = FastAPI()

# Mount the create_app on top? No, create_app returns a FastAPI app.
app = _base_app

@app.get("/")
def read_root():
    return {"status": "ok", "message": "HospitalEnv is running on Hugging Face Spaces"}

@app.get("/health")
def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
