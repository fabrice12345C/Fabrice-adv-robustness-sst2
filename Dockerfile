# Adversarial Robustness Lab - Streamlit demo (CPU image)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TRANSFORMERS_VERBOSITY=error HF_HOME=/app/.hf_cache
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# NLTK data + sentence encoder are needed by the attacks; bake them into the image
RUN python -c "import nltk; [nltk.download(p, quiet=True) for p in ['wordnet','omw-1.4','stopwords','averaged_perceptron_tagger_eng','opinion_lexicon']]" \
 && python -c "from transformers import AutoModel, AutoTokenizer as T; n='sentence-transformers/all-MiniLM-L6-v2'; T.from_pretrained(n); AutoModel.from_pretrained(n)"

COPY . .

# If no trained checkpoints were copied in, train the two fast models (~3 min) so the demo works out of the box
RUN if [ ! -d models/checkpoints/cnn ]; then \
      python data/scripts/download.py && python src/training.py --model tfidf_word cnn ; \
    fi

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
