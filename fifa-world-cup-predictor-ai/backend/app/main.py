from fastapi import FastAPI
import uvicorn

app = FastAPI(title="World Cup Predictor AI API")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "backend"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
