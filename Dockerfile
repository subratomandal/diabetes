FROM python:3.11-slim

ENV HF_HOME=/app/hf_cache \
    MODEL_NAME=google/flan-t5-base \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "import os; from transformers import AutoTokenizer, AutoModelForSeq2SeqLM as M; n=os.environ['MODEL_NAME']; AutoTokenizer.from_pretrained(n); M.from_pretrained(n)" \
    && chmod -R 777 /app/hf_cache

ENV HF_HUB_OFFLINE=1

COPY . .

EXPOSE 7860

CMD ["python", "app.py"]
