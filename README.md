# # Interactive AI Text Summarizer with BART

An interactive, deep learning-powered text summarization application built with Python and the Hugging Face `transformers` library. The project leverages **BART (Bidirectional and Auto-Regressive Transformers)** to generate highly coherent, abstractive summaries of long articles based on customizable length preferences.

## 🚀 Features
- **Abstractive Summarization**: Utilizes the state-of-the-art `facebook/bart-large-cnn` model trained specifically for sequence-to-sequence summarization.
- **Interactive Interface**: Prompts users to paste their own custom articles directly in the environment.
- **Customizable Summary Lengths**: Allows users to choose between three target summary configurations:
  - **Short**: (~15-50 tokens) for quick, high-level overviews.
  - **Medium**: (~40-90 tokens) for standard balanced summaries.
  - **Long**: (~80-140 tokens) for detailed breakdowns preserving key points.

---

## 🛠️ Tech Stack & Dependencies
- **Python 3.x**
- **PyTorch**: Deep learning backend framework.
- **Hugging Face Transformers**: Library providing pre-trained models and tokenizers.
- **SentencePiece**: Tokenizer dependency used for processing subwords.

---

## 📦 Installation & Setup

Ensure you have the required packages installed. You can install all dependencies by running:

```bash
pip install transformers torch sentencepiece pandas numpy
```

---

## 💻 How It Works

### 1. Model Loading
We utilize `AutoTokenizer` and `AutoModelForSeq2SeqLM` to initialize the pre-trained `facebook/bart-large-cnn` model:
```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

model_name = "facebook/bart-large-cnn"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
```

### 2. Core Summarization Engine
The text generation process utilizes **Beam Search (`num_beams=4`)** with a `length_penalty` of `2.0` to favor highly natural, readable sentences without repetitive loops:
```python
def summarize(text, max_len=130, min_len=30):
    inputs = tokenizer(text, max_length=1024, truncation=True, return_tensors="pt")
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=max_len,
        min_length=min_len,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)
```

### 3. Execution & Dynamic Length Selection
Run the interactive loop to provide an input article and define your summary format:
```python
# 1. Input Article
user_article = input("Please paste or type the text you want to summarize: \n")

# 2. Select Target Summary Size
print("\nChoose summary length:")
print("1. Short (~30-50 tokens)")
print("2. Medium (~50-90 tokens)")
print("3. Long (~90-130 tokens)")
length_choice = input("Enter choice (1, 2, or 3): ").strip()

min_l, max_l = 30, 130 # Defaults
if length_choice == "1":
    min_l, max_l = 15, 50
elif length_choice == "2":
    min_l, max_l = 40, 90
elif length_choice == "3":
    min_l, max_l = 80, 140

# 3. Generate Summary
if user_article.strip():
    print("\n--- Generating Summary ---")
    user_result = summarize(user_article, max_len=max_l, min_len=min_l)
    print(user_result)
```
