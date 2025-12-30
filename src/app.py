from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.config import Config
from src.inference_service import PredictionService

app = FastAPI(title="Stock Forecast API (Lazy Loading)")

# Initialize Service (Loads model once)
service = PredictionService(
    model_path=Config.MODEL_PATH,
    config=Config
)

class PredictionRequest(BaseModel):
    ticker: str

@app.post("/predict")
async def get_prediction(req: PredictionRequest):
    """
    Returns prediction. 
    If not in cache, calculates it on-the-fly (Lazy Load).
    """
    ticker = req.ticker.upper()
    if not ticker.endswith(".NS") and not ticker.endswith(".BO"):
         ticker = f"{ticker}.NS"
         
    result = service.get_prediction(ticker)
    
    if result:
        return result
            
    raise HTTPException(status_code=404, detail=f"Could not generate prediction for {ticker}. Data may be unavailable.")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": service.model is not None}