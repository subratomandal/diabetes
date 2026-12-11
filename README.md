# DiabetesSLM

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/subratomandalme/diabetes)

A simple web application hosted on Hugging Face Spaces that uses a Small Language Model (Google Flan-T5 base) to answer basic questions related to diabetes based on a provided dataset.

**Disclaimer:** This application is for informational and demonstrational purposes only. It does **NOT** provide medical advice. Always consult with a qualified healthcare professional for any health concerns or before making any decisions related to your health or treatment.

#### Features

~ Provides answers to common questions about diabetes.\
~ Finds the closest answer in the dataset and uses a Small Language Model (SLM) to write the reply.\
~ Simple web interface with an architecture page and a playground.\
~ Based on the `medical_qa.csv` dataset.

#### Screenshots

![Architecture page](screenshots/architecture.png)

![Playground](screenshots/playground.png)

#### How It Works

This application follows a simple workflow:

~ **User Input:** The user types a diabetes-related question into the playground.\
~ **Frontend (app.py):** The Flask server running via `app.py` receives the input.\
~ **Backend Logic (model.py):** `model.py` searches `medical_qa.csv` and picks the answer that matches the question the most.\
~ **SLM Inference:** That answer and the question are fed into the Small Language Model.\
~ **Response Generation:** The SLM writes an answer based on the matched text.\
~ **Output Display:** The answer is streamed back and shows up word by word in the playground.

#### Dataset

The answers come from the `medical_qa.csv` dataset included in this repository.

~ **Source:** https://www.nhs.uk/conditions/diabetes/ \
~ **Content:** The dataset contains 66 pairs of medical questions and answers, focused on diabetes.\
~ **Format:** CSV.

#### Model

The core of this application is a Small Language Model (SLM).

~ **Type:** Flan-T5-base (`google/flan-t5-base`, 248M parameters).\
~ **Retrieval:** Before the model runs, `model.py` finds the closest question in `medical_qa.csv` and gives its answer to the model along with the user's question.

#### Technology Stack

~ **Language:** Python\
~ **ML Framework:** PyTorch\
~ **Core Libraries:**\
&nbsp;&nbsp;&nbsp;&nbsp;~ `flask` (For the web application/API)\
&nbsp;&nbsp;&nbsp;&nbsp;~ `torch` (The core PyTorch library)\
&nbsp;&nbsp;&nbsp;&nbsp;~ `transformers` (For interacting with Hugging Face models FLAN T5 BASE)\
&nbsp;&nbsp;&nbsp;&nbsp;~ `sentencepiece` (For text tokenization)\
~ **Platform:** Hugging Face Spaces\
~ **Version Control:** Git / Git LFS\
~ **Containerization:** Docker

#### Limitations & Future Work

**Limitations:**

~ **NOT Medical Advice:** This tool cannot replace professional medical consultation.\
~ **Knowledge Scope:** Answers are limited to the information present in the `medical_qa.csv` dataset. It may not know about recent developments or highly specific cases.\
~ **Accuracy:** The SLM may still generate incorrect or nonsensical answers (hallucinations).\
~ **Basic Understanding:** The model may struggle with very complex, nuanced, or poorly phrased questions.

#### Contact

Created by subratomandal - https://github.com/subratomandal
