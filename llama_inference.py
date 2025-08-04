import torch
import transformers
import huggingface_hub
import json
import os



# Authenticate with Hugging Face Hub
huggingface_hub.login(token=os.environ("HUGGIN_FACE_TOKEN")) # Replace with your actual token

model_id = "meta-llama/Llama-3.2-3B-Instruct"

# This actually downloads the model and tokenizer
model = transformers.AutoModelForCausalLM.from_pretrained(model_id)
tokenizer =transformers.AutoTokenizer.from_pretrained(model_id)

# Load the model into a pipeline for text generation
print(f"Loading model from {model_id}...")
pipeline = transformers.pipeline(
    "text-generation",
    model=model_id,
    model_kwargs={"torch_dtype": torch.float16},
    device="cpu",
)

print(f"Model {model_id} loaded successfully.")

messages = [
    {"role": "system", "content": "You are concise"},
    {"role": "user", "content": "Please explain LLM"},]

# Run the pipeline with the messages
print("Starting inference...")
outputs = pipeline(
    messages,
    max_new_tokens=256,
)
print("Inference completed.")
# Print the outputs in a readable format
print(json.dumps(outputs, indent=2))