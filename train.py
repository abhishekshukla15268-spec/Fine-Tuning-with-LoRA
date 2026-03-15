# Import the PyTorch library, which is a popular framework for deep learning in Python.
import torch

# Import specific tools from the 'transformers' library (by Hugging Face):
# - AutoModelForCausalLM: A generic tool to load a language model that generates text (like GPT or Llama).
# - AutoTokenizer: A tool that converts human text into numbers the AI can understand, and vice versa.
# - BitsAndBytesConfig: A tool used to compress (quantize) the model so it uses less memory on your computer.
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Import tools from 'peft' (Parameter-Efficient Fine-Tuning):
# - LoraConfig: Settings for a technique called LoRA (Low-Rank Adaptation), which makes training faster and use less memory.
# - get_peft_model: A function that applies the LoRA settings to our model.
from peft import LoraConfig, get_peft_model

# Import 'Dataset' from the 'datasets' library to easily manage and format the text data we will use for training.
from datasets import Dataset

# Import tools from 'trl' (Transformer Reinforcement Learning):
# - SFTTrainer: A special trainer designed for Supervised Fine-Tuning (teaching the model with example questions and answers).
# - SFTConfig: The configuration/settings for the trainer.
from trl import SFTTrainer, SFTConfig

# Define the exact model we want to download and use from Hugging Face.
# Here, we use "TinyLlama", a small and efficient AI model.
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# 1. Setup 4-bit quantization to save memory on your local GPU
# This compresses the model so it can run on normal computers without needing expensive supercomputers.
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,               # Tells it to compress the model into 4-bit size
    bnb_4bit_quant_type="nf4",       # The specific method of 4-bit compression to use
    bnb_4bit_compute_dtype=torch.float16 # Even though it's compressed, do the math calculations in 16-bit for accuracy
)

# 2. Load the base model and tokenizer
# Load the tokenizer, which translates words into numbers for the TinyLlama model.
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Set the "padding token" to be the same as the "end of sentence" token.
# Padding is used when we have sentences of different lengths and need to make them the same length by adding blanks.
tokenizer.pad_token = tokenizer.eos_token 

# Download and load the actual TinyLlama AI model into our computer's memory.
model = AutoModelForCausalLM.from_pretrained(
    model_id,                        # The name of the model to load
    quantization_config=bnb_config,  # Apply the memory-saving compression we defined above
    device_map="auto"                # automatically figure out whether to use CPU or GPU
)

# 3. Apply LoRA Adapters
# Configure LoRA. Instead of training the *entire* 1.1 billion parameter model (which is slow),
# we only train a very small "adapter" (a few extra layers) added on top of it.
lora_config = LoraConfig(
    r=8,                             # The "rank" of the adapter (lower = smaller adapter, less memory)
    lora_alpha=16,                   # A scaling factor that determines how much influence the adapter has
    target_modules=["q_proj", "v_proj"], # Specifically attach the adapter to these key parts of the model's brain (attention parts)
    lora_dropout=0.05,               # Randomly ignore 5% of connections during training to prevent the AI from memorizing exactly (prevents over-fitting)
    bias="none",                     # Don't train the "bias" parts of the math equations
    task_type="CAUSAL_LM"            # Tell it we are training a generic text-generating model
)

# Wrap our TinyLlama model with the LoRA adapter. Now we will only train the adapter.
model = get_peft_model(model, lora_config)

# 4. Prepare a dummy dataset (Replace this with your actual data later)
# This is a Python dictionary containing the text examples we want the AI to learn.
data = {
    "text": [
        "Question: What is your favorite food? Answer: I love eating digital grass.",
        "Question: Who are you? Answer: I am your custom TinyLlama.",
    ]
}

# Convert the Python dictionary into a Hugging Face 'Dataset' object, which the SFTTrainer requires.
dataset = Dataset.from_dict(data)

# 5. Set up the Trainer
# Define all the settings for exactly how we want the training process to happen.
training_args = SFTConfig(
    output_dir="./results",          # Where to save temporary files and checkpoints during training
    per_device_train_batch_size=1,   # How many examples to look at once per graphics card (1 is very safe for memory)
    gradient_accumulation_steps=4,   # Wait to update the model until we've looked at 4 examples (simulates a batch size of 4)
    learning_rate=2e-4,              # How big of a "step" the model takes when learning (2e-4 means 0.0002)
    num_train_epochs=5,              # How many times the model should study the ENTIRE dataset from start to finish
    fp16=True,                       # Use 16-bit math to make training faster if your GPU supports it
    dataset_text_field="text",       # Tells the trainer which section of our dataset contains the text to learn from
    max_length=128,                  # The maximum number of words/tokens allowed in a single example
)

# Create the actual "Trainer", which is the engine that runs the training loop.
trainer = SFTTrainer(
    model=model,                     # The model we want to train (which is the LoRA adapter attached to TinyLlama)
    train_dataset=dataset,           # The dataset we created
    args=training_args,
    tokenizer=tokenizer,              # The training settings we defined
)

# Print a message to the console so we know what is happening
print("Starting local training...")

# Start the actual training process! The AI will now learn from the dataset.
trainer.train()

# 6. Save the newly trained adapter weights
# Once training finishes, save ONLY the newly learned LoRA adapter to a folder called "my-tinyllama-adapter"
trainer.model.save_pretrained("my-tinyllama-adapter")

# Print a final success message
print("Training complete! Adapters saved.")