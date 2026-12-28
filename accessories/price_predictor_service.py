# Imports

import modal
from modal import Volume, Image

# Create price predictor service
app = modal.App("price-predictor-service")

# Setup virtual linux machine to load the finetuned model
image = Image.debian_slim().pip_install(
    "huggingface", "transformers", "bitsandbytes", "peft", "accelerate", "torch"
)

# Load huggingface secret from modal
secrets = [modal.Secret.from_name("huggingface-secret")]

# Constants

GPU = "T4"
BASE_MODEL = "meta-llama/Llama-3.2-3B"
PROJECT_NAME = "price"
HF_USER = "ranuga-anthony"
RUN_NAME = "2026-12-25_18.21.03-lite"
PROJECT_RUN_NAME = f"{PROJECT_NAME}-{RUN_NAME}"
FINETUNED_MODEL = f"{HF_USER}/{PROJECT_RUN_NAME}"
CACHE_DIR = "/cache"

MIN_CONTAINERS = 0

PREFIX = "Price is $"
QUESTION = "What does this cost to the nearest dollar?"

# Maintains persistent volume/storage that allows modal to save the downloaded modal without redownloading after each spin up (cold start)
hf_cache_volume = Volume.from_name("hf-hub-cache", create_if_missing=True)

@app.cls(
    image = image.env({"HF_HUB_CACHE": CACHE_DIR}),
    secrets=secrets,
    gpu=GPU,
    timeout=1800,
    min_containers=MIN_CONTAINERS,
    volumes={CACHE_DIR: hf_cache_volume}
)
class Price_Predictor:
    @modal.enter()
    def setup(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel

        # Quantization config

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4"
          )

        # Load model and tokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, quantization_config=quant_config, device_map="auto"
        )
        self.fine_tuned_model = PeftModel.from_pretrained(
            self.base_model, FINETUNED_MODEL
        )

    @modal.method()
    def price(self, description: str) -> float:
        import math
        import re
        import torch
        from transformers import set_seed

        set_seed(42) # Set random seed

        # Set prompt
        prompt = f"{QUESTION}\n\n{description}\n\n{PREFIX}"

        # Tokenize the prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        # Generate price prediction
        with torch.no_grad():
            outputs = self.fine_tuned_model.generate(**inputs,max_new_tokens=8,do_sample=False)

        # Extract only newly generated tokens
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = outputs[0, prompt_len:]

        contents = self.tokenizer.decode(generated_ids,skip_special_tokens=True)

        # Extract the numerical price
        contents = contents.strip().replace(",", "")
        match = re.fullmatch(r"\$?\s*([+-]?\d+(?:\.\d+)?)", contents)

        if not match:
            raise ValueError("Specialist model returned an invalid price")

        price = float(match.group(1))

        if not math.isfinite(price) or price <= 0:
            raise ValueError("Specialist model returned a non-positive or non-finite price")

        return price

        
