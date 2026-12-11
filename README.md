### DiabetesSLM

A small language model that answers questions about diabetes.

This is a demo, not medical advice.

[Try it on Hugging Face Spaces](https://huggingface.co/spaces/subratomandalme/diabetes)

![Architecture page](screenshots/architecture.png)

![Playground](screenshots/playground.png)

#### How it works

When you ask a question, the app searches `medical_qa.csv`, a file of 66 diabetes questions and answers I wrote from the NHS pages. It picks the answer that shares the most rare words with your question and keeps the four sentences that fit best.

That text and your question go to `google/flan-t5-base`, which writes a short answer. The answer shows up word by word as the model writes it.

The site has two pages. Architecture explains how it is built, and Playground is where you ask questions.

#### Run it

```sh
pip install -r requirements.txt
python app.py
```

Then open http://localhost:7860. The first run downloads the model, which is about 1 GB.

To use another port, set `PORT`:

```sh
PORT=8080 python app.py
```

With Docker:

```sh
docker build -t diabetes-slm .
docker run -p 7860:7860 diabetes-slm
```

#### Files

`app.py` is the Flask server. `model.py` finds the matching answer and runs the model. `templates/index.html` is the whole website, and `medical_qa.csv` holds the questions and answers.
