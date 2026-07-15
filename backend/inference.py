from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch 

tokenizer = AutoTokenizer.from_pretrained("models/distilibert_sentiment")
model = AutoModelForSequenceClassification.from_pretrained("models/distilibert_sentiment")

@torch.no_grad()
def predict_sentiment(text: str, model_name: str):
    if model_name == "distilbert":
        inputs = tokenizer(text, return_tensors = "pt")
        logits = model(**inputs).logits
        predicted_class_id = logits.argmax(dim=1).item()
        label = model.config.id2label[predicted_class_id]
    
    elif model_name == "scratch":
        label = "not implemented yet :("

    elif model_name == "logreg":
        label = "not implemented yet :("

    return{
            "model": model_name,
            "prediction": label
        }