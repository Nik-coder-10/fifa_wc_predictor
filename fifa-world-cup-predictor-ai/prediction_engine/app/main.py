from fastapi import FastAPI
app = FastAPI(title="Prediction Engine")

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "prediction_engine"}

