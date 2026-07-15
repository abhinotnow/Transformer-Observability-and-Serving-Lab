from fastapi import FastAPI
from pydantic import BaseModel
from backend.inference import predict_sentiment

app = FastAPI()

class ReviewRequest(BaseModel):
    text: str 
    model: str

@app.get("/")
def home():
    return {"message: api is running..."}

@app.post("/predict")
def predict(request: ReviewRequest):
    return predict_sentiment(request.text, request.model)

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)