from fastapi import FastAPI
app = FastAPI(title="Simulation Engine")

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "simulation_engine"}

