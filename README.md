# diabetes-slm

A small app where you ask questions about diabetes and a language model answers them.

[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/subratomandalme/diabetes)

This is a demo, not medical advice.

## How it works

1. You type a question.
2. The code looks through `medical_qa.csv` (66 questions and answers I wrote from the NHS diabetes pages) and picks the one that matches your question the most.
3. That answer plus your question goes to `google/flan-t5-base`, and the model writes a reply.
4. The reply shows up word by word.

The site has two tabs. **architecture** explains how it's built, and **playground** is where you ask stuff.

## Run it

```sh
pip install -r requirements.txt
python app.py
```

Then open http://localhost:7860. The first time, it downloads the model (about 1 GB).

To use a different port:

```sh
PORT=8080 python app.py
```

Or with Docker:

```sh
docker build -t diabetes-slm .
docker run -p 7860:7860 diabetes-slm
```

## Files

- `app.py`: the Flask server
- `model.py`: finds the matching answer and runs the model
- `templates/index.html`: the whole website
- `medical_qa.csv`: my questions and answers

## Not great yet

- It only matches words, so "sugar" won't find "glucose".
- It only uses one answer from the CSV per question.
- Sometimes the answers are weird or too short.
