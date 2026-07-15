from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch 
device = "mps" if torch.backends.mps.is_available() else "cpu"

#for DistilBERT
tokenizer_DB = AutoTokenizer.from_pretrained("models/distilibert_sentiment")
model_DB = AutoModelForSequenceClassification.from_pretrained("models/distilibert_sentiment")
model_DB.eval()
model_DB.to(device)

#for logistic regression
import joblib 
import re

def preprocess(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

vectorizer = joblib.load("/Users/abhinavmucharla/Desktop/coding/sentiment_analysis_project/models/tfidf_vectorizer.pkl")
model_LR = joblib.load("/Users/abhinavmucharla/Desktop/coding/sentiment_analysis_project/models/logistic_regression.pkl")

#for transformer from scratch 
import sentencepiece as spm
from backend.scratch_model import chinna_BERT

sp = spm.SentencePieceProcessor(
    model_file="models/sentencepiece.model"
)

vocab_size = sp.get_piece_size()
context_size = 256
n_embd = 64
n_heads = 4
n_block = 2

scratch_model = chinna_BERT(
    vocab_size=vocab_size,
    context_size=context_size,
    n_embd=n_embd,
    n_heads=n_heads,
    n_block=n_block
).to(device)

state_dict = torch.load(
    "models/scratch_transformer.pth",
    map_location=device
)

scratch_model.load_state_dict(state_dict)
scratch_model.eval()



@torch.no_grad()
def predict_sentiment(text: str, model_name: str):
    if model_name == "distilbert":
        inputs = tokenizer_DB(text, return_tensors = "pt", truncation = True, padding = True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        logits = model_DB(**inputs).logits
        predicted_class_id = logits.argmax(dim=1).item()
        label = model_DB.config.id2label[predicted_class_id]
    
    elif model_name == "scratch":
        tokens = sp.encode(text, out_type = int)
        tokens = (
            tokens[:context_size] + [0]*max(0,context_size-len(tokens))
        )
        x = torch.tensor([tokens], dtype=torch.long, device=device)
        mask = (x != 0).long()
        logits, _ = scratch_model(mask=mask, x=x)
        pred = logits.argmax(dim=1).item()
        label = "positive" if pred == 1 else "negative"


    elif model_name == "logreg":
        inputs = [preprocess(text)]
        logits = vectorizer.transform(inputs)
        label = model_LR.predict(logits)[0]

    return{
            "model": model_name,
            "prediction": label
        }