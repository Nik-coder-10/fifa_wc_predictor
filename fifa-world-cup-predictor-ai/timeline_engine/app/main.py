from fastapi import FastAPI
app = FastAPI(title="Timeline Engine")

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "timeline_engine"}

