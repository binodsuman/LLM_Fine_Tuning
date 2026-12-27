
import os
import torch
import spaces
import gradio as gr

from transformers import AutoTokenizer, AutoModelForCausalLM


# --------------------------------------------------
# 1. MODEL CONFIGURATION
# --------------------------------------------------

MODEL_ID = "BinodSuman/first-fine-tune-model"

HF_TOKEN = os.getenv("HF_TOKEN")

MAX_NEW_TOKENS = 128
MAX_HISTORY_MESSAGES = 10


# --------------------------------------------------
# 2. LOAD TOKENIZER
# --------------------------------------------------

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    token=HF_TOKEN
)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

print("Loading fine-tuned model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    token=HF_TOKEN,
    dtype=torch.float16
)

# Important for Hugging Face ZeroGPU:
# Place the model on CUDA at module level.
model = model.to("cuda")

model.eval()

print("Model loaded successfully!")


# --------------------------------------------------
# 4. CHAT PREDICTION FUNCTION
# --------------------------------------------------

@spaces.GPU(duration=60)
def predict(message, history):

    messages = []

    # Retain recent conversation history.
    for item in history[-MAX_HISTORY_MESSAGES:]:

        if isinstance(item, dict):

            role = item.get("role")
            content = item.get("content")

            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({
                    "role": role,
                    "content": content
                })

        elif isinstance(item, (list, tuple)) and len(item) == 2:

            user_message, assistant_message = item

            if isinstance(user_message, str):
                messages.append({
                    "role": "user",
                    "content": user_message
                })

            if isinstance(assistant_message, str):
                messages.append({
                    "role": "assistant",
                    "content": assistant_message
                })

    # Add the latest user message.
    messages.append({
        "role": "user",
        "content": message
    })

    # Convert conversation into model input.
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    # Move input tensors to GPU.
    inputs = {
        key: value.to("cuda")
        for key, value in inputs.items()
    }

    # Generate response.
    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    # Extract only newly generated tokens.
    input_length = inputs["input_ids"].shape[1]

    generated_tokens = outputs[0][input_length:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response.strip()


# --------------------------------------------------
# 5. GRADIO CHAT INTERFACE
# --------------------------------------------------

demo = gr.ChatInterface(
    fn=predict,
    title="My Fine-Tuned SmolLM2 Chatbot",
    description=(
        "Customer Support Assistant powered by "
        "my full fine-tuned SmolLM2 model."
    ),
    api_name="chat"
)


# --------------------------------------------------
# 6. LAUNCH APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    demo.launch()
