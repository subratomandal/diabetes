import csv
import math
import os
import re
import threading
from collections import Counter

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, TextIteratorStreamer

MODEL_NAME = os.environ.get("MODEL_NAME", "google/flan-t5-base")
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "medical_qa.csv")

CITATION = re.compile(r"\s?\[[\d,\s]+\]")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
MARKUP = re.compile(r"\*\*|^\s*\*\s+", re.M)
WORD = re.compile(r"[a-z0-9]+")
STOP = set("the and for are was what how can does with that this from have has why when which who your you not any into about is of to in a i do my it be on or as".split())


def stem(word):
    for suffix in ("ing", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def words(text):
    return {stem(w) for w in WORD.findall(text.lower()) if w not in STOP}


def clean(answer):
    text = MARKUP.sub("", CITATION.sub("", answer.replace("\\n", "\n"))).strip().strip('"')
    return re.sub(r"\s+", " ", text)


def focus(answer, question, keep=4):
    sentences = SENTENCE.split(answer)
    terms = words(question)
    best = sorted(range(len(sentences)), key=lambda i: -len(terms & words(sentences[i])))[:keep]
    return " ".join(sentences[i] for i in sorted(best))


class Retriever:
    def __init__(self, path):
        with open(path, newline="", encoding="utf-8") as f:
            self.rows = [{"id": r["id"], "question": r["question"], "answer": clean(r["answer"])} for r in csv.DictReader(f)]
        self.q_words = [words(r["question"]) for r in self.rows]
        self.a_words = [words(r["answer"]) for r in self.rows]
        df = Counter(w for q, a in zip(self.q_words, self.a_words) for w in q | a)
        self.idf = {w: math.log(1 + len(self.rows) / n) for w, n in df.items()}

    def score(self, terms, i):
        q = sum(self.idf[w] for w in terms & self.q_words[i]) / math.sqrt(len(self.q_words[i]) or 1)
        a = sum(self.idf[w] for w in terms & self.a_words[i]) / math.sqrt(len(self.a_words[i]) or 1)
        return 3 * q + a

    def search(self, query):
        terms = words(query)
        return self.rows[max(range(len(self.rows)), key=lambda i: self.score(terms, i))]


class Model:
    def __init__(self):
        self.ready = False
        self.error = None
        self.lock = threading.Lock()
        self.cache = {}
        self.retriever = Retriever(DATA_PATH)
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).eval()
            with torch.inference_mode():
                self.model.generate(**self.tokenizer("warm up", return_tensors="pt"), max_new_tokens=4)
            self.ready = True
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

    def status(self):
        return {"ready": self.ready, "error": self.error, "model": MODEL_NAME}

    def stream(self, question):
        key = question.lower().strip(" ?.!")
        if key in self.cache:
            yield self.cache[key]
            return
        pieces = []
        for piece in self.generate(question):
            pieces.append(piece)
            yield piece
        if len(self.cache) >= 512:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = "".join(pieces)

    def generate(self, question):
        row = self.retriever.search(question)
        prompt = f"{focus(row['answer'], question)}\n\nAnswer this question in a few complete sentences based on the text above: {question}"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120)
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=160, min_new_tokens=24, num_beams=1,
                      do_sample=False, no_repeat_ngram_size=3, repetition_penalty=1.15)

        with self.lock:
            thread = threading.Thread(target=self._generate, kwargs=kwargs)
            thread.start()
            try:
                yield from streamer
            finally:
                thread.join()

    def _generate(self, **kwargs):
        with torch.inference_mode():
            self.model.generate(**kwargs)
