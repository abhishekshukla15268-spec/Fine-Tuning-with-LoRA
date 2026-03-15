# TinyLlama Fine-tuning and Ollama Integration

This repository provides a complete pipeline to fine-tune the [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) model on your custom dataset using LoRA (Low-Rank Adaptation) and load it into [Ollama](https://ollama.com/) for fast, local inference.

## Prerequisites

Before getting started, make sure you have the following installed:
- Python 3.10 or higher
- Git
- [Ollama](https://ollama.com/download) (for running the model locally)
- A CUDA-enabled GPU (optional, but highly recommended for fast training)

## 1. Setup the Environment

First, clone this repository and navigate into it:

```bash
git clone <repository_url>
cd tinyllama-finetune
```

Create a virtual environment to keep your python dependencies isolated:

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use: venv\Scripts\activate
```

Install all the required Python packages:

```bash
pip install -r requirements.txt
```

## 2. Prepare Your Dataset

Before you start training, open `train.py` and modify the training dataset. Currently, there is a dummy dataset provided in the script for testing purposes:

```python
# Look for this section in train.py (around line 67)
data = {
    "text": [
        "Question: What is your favorite food? Answer: I love eating digital grass.",
        "Question: Who are you? Answer: I am your custom TinyLlama.",
    ]
}
```

Replace these dummy examples with your own specific instructional text, dialog, or domain knowledge that you want the model to learn.

## 3. Train the Model

Once your dataset is ready, run the training script:

```bash
python train.py
```

This script will:
1. Download the base `TinyLlama-1.1B-Chat-v1.0` model.
2. Initialize 4-bit quantization to save memory on your local machine.
3. Attach LoRA adapters to make training efficient.
4. Train the model using your provided data.
5. Save the resulting LoRA adapters to a new folder named `my-tinyllama-adapter`.

## 4. Merge the Model Adapters

After training, you will have the base model and your custom LoRA adapters separated. To use the model practically, we will merge the adapters permanently into the base model's files:

```bash
python merge.py
```

This script will combine everything and create a new unified model saved in the `my-final-tinyllama` folder.

## 5. Convert to GGUF format

To run our merged model efficiently using Ollama, we need to convert it into the `.gguf` format using `llama.cpp`.

If you don't already have `llama.cpp` cloned inside this project's directory, clone it now and install its requirements:

```bash
git clone https://github.com/ggerganov/llama.cpp
pip install -r llama.cpp/requirements.txt
```

Then, run the provided script to generate exactly the file defined in our `Modelfile.txt`:

```bash
python llama.cpp/convert_hf_to_gguf.py my-final-tinyllama \
    --outfile my_custom_tinyllama.gguf \
    --outtype f16
```
*(Note: If you are running an older version of `llama.cpp`, the conversion script might be named `convert.py`)*

## 6. Run with Ollama

Now that you have the `my_custom_tinyllama.gguf` file, you can build an Ollama image based on the provided `Modelfile.txt`.

Create the model in Ollama:

```bash
ollama create my-custom-tinyllama -f Modelfile.txt
```

Finally, chat with your very own fine-tuned model locally via the command line:

```bash
ollama run my-custom-tinyllama
```

Enjoy your fast, custom, and local AI!
