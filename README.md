# DiabetesSLM

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/subratomandalme/diabetes)

A simple web application hosted on Hugging Face Spaces that uses a Small Language Model (Google Flan-T5 large) to answer basic questions related to diabetes based on a provided dataset.

**Disclaimer:** This application is for informational and demonstrational purposes only. It does **NOT** provide medical advice. Always consult with a qualified healthcare professional for any health concerns or before making any decisions related to your health or treatment.

#### Features

~ Provides answers to common questions about diabetes.\
~ Uses a Small Language Model (SLM) to write the reply.\
~ Simple web interface with an architecture page and a playground.\
~ Based on the `medical_qa.csv` dataset.

#### Screenshots

![Architecture page](screenshots/architecture.png)

![Playground](screenshots/playground.png)

#### How It Works

This application follows a simple workflow:

~ **User Input:** The user types a diabetes-related question into the playground.\
~ **Frontend (app.py):** The Flask server running via `app.py` receives the input.\
~ **Backend Logic (model_runner.py):** `app.py` passes the question to `model_runner.py`, which runs in its own process.\
~ **SLM Inference:** The question, with a short instruction in front of it, is fed into the Small Language Model.\
~ **Response Generation:** The SLM writes an answer using beam search.\
~ **Output Display:** The answer is sent back to `app.py` and shown in the playground.

#### Dataset

The `medical_qa.csv` dataset is included in this repository.

~ **Source:** https://www.nhs.uk/conditions/diabetes/ \
~ **Content:** The dataset contains 66 pairs of medical questions and answers, focused on diabetes.\
~ **Format:** CSV.

#### Model

The core of this application is a Small Language Model (SLM).

~ **Type:** Flan-T5-large (`google/flan-t5-large`, about 780M parameters).\
~ **Decoding:** Beam search with 6 beams, a length penalty of 1.3 and no repeated 4-grams.

#### Technology Stack

~ **Language:** Python\
~ **ML Framework:** PyTorch\
~ **Core Libraries:**\
&nbsp;&nbsp;&nbsp;&nbsp;~ `flask` (For the web application/API)\
&nbsp;&nbsp;&nbsp;&nbsp;~ `torch` (The core PyTorch library)\
&nbsp;&nbsp;&nbsp;&nbsp;~ `transformers` (For interacting with Hugging Face models FLAN T5 LARGE)\
&nbsp;&nbsp;&nbsp;&nbsp;~ `sentencepiece` (For text tokenization)\
~ **Platform:** Hugging Face Spaces\
~ **Version Control:** Git / Git LFS\
~ **Containerization:** Docker

#### Limitations & Future Work

**Limitations:**

~ **NOT Medical Advice:** This tool cannot replace professional medical consultation.\
~ **Knowledge Scope:** Answers are limited to what the model learned during training. It may not know about recent developments or highly specific cases.\
~ **Accuracy:** The SLM may still generate incorrect or nonsensical answers (hallucinations).\
~ **Basic Understanding:** The model may struggle with very complex, nuanced, or poorly phrased questions.

#### Contact

Created by subratomandal - https://github.com/subratomandal
