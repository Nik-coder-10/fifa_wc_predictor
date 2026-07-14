from fastapi import FastAPI
app = FastAPI(title="Ranking Engine")

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "ranking_engine"}

