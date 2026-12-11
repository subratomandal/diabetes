### DiabetesSLM

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/subratomandalme/diabetes)

A simple web application hosted on Hugging Face Spaces that uses a Small Language Model (Google Flan-T5 base) to answer basic questions related to diabetes based on a provided dataset.

**Disclaimer:** This application is for informational and demonstrational purposes only. It does **NOT** provide medical advice. Always consult with a qualified healthcare professional for any health concerns or before making any decisions related to your health or treatment.

#### Live

You can try the live application hosted on Hugging Face Spaces:  **[Link](https://huggingface.co/spaces/subratomandalme/diabetes)**

#### Features

* Provides answers to common questions about diabetes.
* Finds the closest answer in the dataset and uses a Small Language Model (SLM) to write the reply.
* Simple web interface with an architecture page and a playground.
* Based on the `medical_qa.csv` dataset.

#### Screenshots

![Architecture page](screenshots/architecture.png)

![Playground](screenshots/playground.png)

#### How It Works

This application follows a simple workflow:

1.  **User Input:** The user types a diabetes-related question into the playground.
2.  **Frontend (app.py):** The Flask server running via `app.py` receives the input.
3.  **Backend Logic (model.py):** `model.py` searches `medical_qa.csv` and picks the answer that matches the question the most.
4.  **SLM Inference:** That answer and the question are fed into the Small Language Model.
5.  **Response Generation:** The SLM writes an answer based on the matched text.
6.  **Output Display:** The answer is streamed back and shows up word by word in the playground.

#### Usage

To use the application:

1.  Navigate to the Hugging Face Space URL: [LINK](https://huggingface.co/spaces/subratomandalme/diabetes)
2.  Wait for the application to load.
3.  Open the playground and type your question about diabetes.
4.  Press Enter.
5.  The model's answer will appear in the output area.

#### Dataset

The answers come from the `medical_qa.csv` dataset included in this repository.

* **Source:** https://www.nhs.uk/conditions/diabetes/
* **Content:** The dataset contains 66 pairs of medical questions and answers, focused on diabetes.
* **Format:** CSV.

#### Model

The core of this application is a Small Language Model (SLM).

* **Type:** Flan-T5-base (`google/flan-t5-base`, 248M parameters).
* **Retrieval:** Before the model runs, `model.py` finds the closest question in `medical_qa.csv` and gives its answer to the model along with the user's question.

#### Technology Stack

* **Language:** Python
* **ML Framework:** PyTorch
* **Core Libraries:**
 * `flask` (For the web application/API)
 * `torch` (The core PyTorch library)
 * `transformers` (For interacting with Hugging Face models FLAN T5 BASE)
 * `sentencepiece` (For text tokenization)
* **Platform:** Hugging Face Spaces
* **Version Control:** Git / Git LFS
* **Containerization:** Docker

#### Limitations & Future Work

**Limitations:**

* **NOT Medical Advice:** This tool cannot replace professional medical consultation.
* **Knowledge Scope:** Answers are limited to the information present in the `medical_qa.csv` dataset. It may not know about recent developments or highly specific cases.
* **Accuracy:** The SLM may still generate incorrect or nonsensical answers (hallucinations).
* **Basic Understanding:** The model may struggle with very complex, nuanced, or poorly phrased questions.

#### Contact

Created by subratomandal - https://github.com/subratomandal
