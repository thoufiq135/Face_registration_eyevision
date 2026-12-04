from fastapi import FastAPI

app = FastAPI(
    title="Face Registration Service",
    description="Independent face registration microservice using YuNet and SFace",
    version="1.0.0"
)

@app.get("/")
async def root():
    return {
        "success": True,
        "message": "Face Registration Service is running at port 8001"
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "face-registration"
    }