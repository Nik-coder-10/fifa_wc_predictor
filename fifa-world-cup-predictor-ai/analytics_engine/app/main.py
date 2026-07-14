from fastapi import FastAPI
app = FastAPI(title="Analytics Engine")

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "analytics_engine"}

