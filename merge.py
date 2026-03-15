# Import tools from 'peft' (Parameter-Efficient Fine-Tuning) to load our saved adapter model.
from peft import AutoPeftModelForCausalLM

# Import the PyTorch library to handle the massive arrays of numbers (tensors) that make up the AI model.
import torch

# Import AutoTokenizer, which handles converting text to numbers and numbers to text.
from transformers import AutoTokenizer

# Print a message so we know the process has started.
print("Loading and merging model...")

# 1. Load the base model and the adapter together
# AutoPeftModelForCausalLM automatically looks at our saved adapter folder ("my-tinyllama-adapter"),
# sees that it was trained on top of "TinyLlama", and downloads the original TinyLlama base model.
# Then, it attaches our custom adapter on top of it.
merged_model = AutoPeftModelForCausalLM.from_pretrained(
    "my-tinyllama-adapter",      # The folder containing our trained LoRA adapter
    low_cpu_mem_usage=True,      # Tries to be efficient with your computer's RAM while loading
    torch_dtype=torch.float16    # Loads the math weights in 16-bit format to save space
)

# 2. Merge them permanently into a single model
# Right now, the AI has two parts (Base Model + LoRA Adapter). 
# 'merge_and_unload()' mathematically squishes the adapter's knowledge directly into the Base Model's brain.
# It then unloads the separate adapter, leaving us with one single, updated model.
merged_model = merged_model.merge_and_unload()

# 3. Save the final merged model
# Save this newly unified model to a brand new folder called "my-final-tinyllama".
merged_model.save_pretrained("my-final-tinyllama")

# 4. Load and save the Tokenizer
# We also need the model's dictionary (the tokenizer) to be in the same exact folder.
# We download the standard TinyLlama tokenizer from the internet...
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# ...and then immediately save it into our new "my-final-tinyllama" folder alongside our merged model.
tokenizer.save_pretrained("my-final-tinyllama")

# Print a final success message indicating everything is done.
print("Merge complete! Model saved to 'my-final-tinyllama' folder.")