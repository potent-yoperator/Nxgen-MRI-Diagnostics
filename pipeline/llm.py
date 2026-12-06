import os
from google import genai
from google.genai import types

MAX_OUTPUT_TOKENS = 256
GEMINI_MODEL = "gemini-3.5-flash-lite"
QWEN_MODEL = "Qwen/Qwen3-4B"

class GeminiLLM:
    def __init__(self, api_key=None, model_name=GEMINI_MODEL):
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Supply GEMINI_API_KEY from your environment or Colab Secrets.")
        self.GEMINI_MODEL = model_name
        self.client = genai.Client(api_key=api_key)

    # ==========================================
    # CITATION / SOURCE ATTRIBUTION
    # Original code retrieved from: https://aistudio.google.com/docs/get-started
    # Adapted with Gemini 3.5 Flash and ChatGPT
    # ==========================================

    # automate prompt generation
    def gemini_generate(self, prompt,max_tokens=MAX_OUTPUT_TOKENS):
      # return the prompt
      response = self.client.models.generate_content(
        model= self.GEMINI_MODEL,
        contents= prompt,
        config=types.GenerateContentConfig(
            max_output_tokens= max_tokens
        )
      )
      return response.text


    def gemini_generate_stream(self, prompt, max_tokens=MAX_OUTPUT_TOKENS, on_update=None):

      response = self.client.models.generate_content_stream(
        model= self.GEMINI_MODEL,
        contents= prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=max_tokens,
        )
        )

      full_text = ""
      for chunk in response:
        full_text += chunk.text or ""
        if on_update is not None:
          on_update(full_text)
      return full_text


    def generate(self, prompt, max_tokens=MAX_OUTPUT_TOKENS):
        return self.gemini_generate(prompt, max_tokens)


# ==========================================
# CITATION / SOURCE ATTRIBUTION
# Original code retrieved from: https://huggingface.co/Qwen/Qwen3-4B
# Adapted with Gemini 3.5 Flash
# ==========================================

from transformers import AutoModelForCausalLM, AutoTokenizer


class QwenLLM:
    def __init__(self, model_name=QWEN_MODEL, hf_token=None):
        if hf_token:
            from huggingface_hub import login
            login(token=hf_token, add_to_git_credential=False)
        # load the tokenizer and the model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )

    # prepare the model input
    def generate_response(self, prompt, thinking=False, max_tokens=MAX_OUTPUT_TOKENS):
      messages = [
        {"role": "user", "content": prompt}
      ]
      text = self.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking # Switches between thinking and non-thinking modes. Default is True.
    )
      model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

    # conduct text completion
      generated_ids = self.model.generate(
        **model_inputs,
        max_new_tokens=max_tokens
    )
      return generated_ids


    def generate(self, prompt, max_tokens=MAX_OUTPUT_TOKENS, thinking=False):
        generated_ids = self.generate_response(prompt, thinking, max_tokens)
        # Recreate the prompt template and tokenize it to get the input length
        messages = [{"role": "user", "content": prompt}]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking
        )
        prompt_length = len(self.tokenizer([prompt_text], return_tensors="pt").input_ids[0])

        # Slice the generated output to isolate the model's new response tokens
        output_ids = generated_ids[0][prompt_length:].tolist()

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

        return content
