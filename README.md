# Sentiment Analysis using Classical ML, a Custom Transformer & Fine-tuned DistilBERT

This is a sentiment analysis project comparing the following models on the IMDB movie reviews dataset:

- Classical Machine Learning (TF-IDF + Logistic Regression)
- Encoder-only transformer implemented from scratch in PyTorch
- Fine-tuned DistilBERT using Hugging Face Transformers

The project also includes a FastAPI backend and a lightweight web interface for real-time sentiment prediction.

> **Personal note** :
>
>I took up this project after finishing Andrej Karpathy's "Zero To Hero" course on youtube. Before the course all I knew was ML fundamentals and I had never even imagined I'd be able to understand a topic as daunting as transformers. However, now that I'm on the other side, I realise it isn't as scary as I thought it'd be. I wanted to apply what I learned about transformers to a real world task and see how a simple model I built compares to traditional ML based NLP approaches and a fine-tuned transformer- DistilBERT. Reimplementing the entire architecture from scratch and modifying it to suit the task of sentiment analysis really helped me strengthen my understanding of transformers and made using the hugging face library a lot more intuitive as I understood everything going on underneath the hood. 

---

## Features

- Classical ML baseline using TF-IDF features
- Custom Transformer encoder implemented from scratch
- Fine-tuned DistilBERT
- FastAPI inference API
- Simple HTML/CSS/JavaScript frontend

---

## Project Structure

```
.
├── backend/              # FastAPI backend
├── frontend/             # HTML/CSS/JS frontend
├── notebooks/
│   ├── ml.ipynb
│   ├── bert_scratch.ipynb
│   └── bert_finetune.ipynb
├── data/
├── requirements.txt
└── README.md
```

---

## Models

### 1. Classical Machine Learning

- TF-IDF Vectorization
- Logistic Regression
- Baseline sentiment classifier

---

### 2. Custom Transformer

Implemented from scratch in PyTorch using:

- Token embeddings
- Positional embeddings
- Multi-head self-attention
- Feed-forward networks
- Layer Normalization
- Residual connections
- Padding-aware attention masking
- Masked mean pooling
- Classification head

---

### 3. Fine-tuned DistilBERT

Fine-tuned using the Hugging Face ecosystem.

Workflow includes:

- AutoTokenizer
- AutoModelForSequenceClassification
- Dynamic padding
- Hugging Face Trainer API
- Model checkpointing
- Model serialization

---

## Deployment

The project includes a lightweight deployment pipeline:

```
Frontend (HTML/CSS/JS)
            │
            ▼
      FastAPI Backend
            │
            ▼
      Sentiment Model
            │
            ▼
      Prediction
```

Run the backend:

```bash
uvicorn backend.main:app --reload
```

Run the frontend:

```bash
cd frontend
python -m http.server 5500
```

Open:

```
http://localhost:5500
```

## Model Weights

I haven't uploade the model weights due to GitHub file size limits. 

If you want to reproduce the project:
1. Run the training notebooks.
2. Make a `models/` folder and store the weights there.
3. Launch the FastAPI backend as mentioned above.

---

## Tech Stack

### Languages

- Python

### Machine Learning

- PyTorch
- Hugging Face Transformers
- scikit-learn

### Data

- NumPy
- Pandas

### Deployment

- FastAPI
- HTML
- CSS
- JavaScript

---

