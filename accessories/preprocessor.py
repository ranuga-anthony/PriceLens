from litellm import completion, RateLimitError
import time
import logging
from dotenv import load_dotenv
import os

load_dotenv(override=True)

DEFAULT_MODEL_NAME = os.getenv("PRICER_PREPROCESSOR_MODEL", "ollama/llama3.2")
DEFAULT_REASONING_EFFORT = "low" if "gpt-oss" in DEFAULT_MODEL_NAME else None

SYSTEM_PROMPT = """Create a concise description of a product. Respond only in this format. Do not include part numbers.
Title: Rewritten short precise title
Category: eg Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features

Preserve the original product name, brand, model and condition.
Only use information explicitly provided in the input.
Do not invent specifications, features or other product details.
If information is unavailable, state "Not specified".
"""


class Preprocessor:
    def __init__(
        self,
        model_name=DEFAULT_MODEL_NAME,
        reasoning_effort=DEFAULT_REASONING_EFFORT,
        base_url=None,
    ):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0
        self.model_name = model_name
        self.reasoning_effort = reasoning_effort
        self.base_url = base_url
        if "ollama" in model_name and not base_url:
            self.base_url = "http://localhost:11434"

    def messages_for(self, text: str) -> list[dict]:
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]

    def preprocess(self, text: str) -> str:
        messages = self.messages_for(text)

        for attempt in range(2):
            try:
                response = completion(
                    messages=messages,
                    model=self.model_name,
                    reasoning_effort=self.reasoning_effort,
                    api_base=self.base_url,
                    timeout=60,
                    num_retries=0,
                    max_retries=0,
                )
                break

            except RateLimitError as e:
                if attempt == 1:
                    raise ValueError(
                        "Preprocessor rate limit exceeded"
                    ) from e

                headers = getattr(
                    getattr(e, "response", None), "headers", {}
                )

                try:
                    delay = float(headers.get("retry-after", 15))
                except (ValueError, TypeError):
                    delay = 15

                if not 0 <= delay <= 60:
                    raise ValueError(
                        "Preprocessor rate limit requires a longer wait"
                    ) from e

                logging.warning(
                    f"Preprocessor rate limited. Retrying in {delay} seconds"
                )

                time.sleep(delay)

        self.total_input_tokens += response.usage.prompt_tokens
        self.total_output_tokens += response.usage.completion_tokens
        self.total_cost += response._hidden_params["response_cost"]

        return response.choices[0].message.content
