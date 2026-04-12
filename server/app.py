from fastapi import APIRouter
from openenv.core.env_server.http_server import create_app
from server.hospital_env_environment import HospitalEnv, HospitalAction

try:
    from models import HospitalObservation
except ImportError:
    from hospital_env.models import HospitalObservation

# Use create_app (instead of create_fastapi_app) to retain the built-in /web UI
app = create_app(
    HospitalEnv,
    HospitalAction,
    HospitalObservation,
    env_name="hospital_env",
    max_concurrent_envs=1,
)

router = APIRouter()

@router.get("/")
def get():
    return {"status": "ok", "message": "Working!"}

@router.get("/health")
def health():
    return {"status": "healthy"}

@router.get("/ping")
def ping():
    return {"status": "ok"}

# Attach custom check routes cleanly to the main OpenEnv app directly!
app.include_router(router)

def main():
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()