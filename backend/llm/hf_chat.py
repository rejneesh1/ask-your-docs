from openai import OpenAI
from backend.core.config import OPENAI_API_KEY

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=OPENAI_API_KEY
)

def ask_hf_chat_model(prompt: str, model_name: str = "moonshotai/Kimi-K2-Instruct-0905") -> str:
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content
    except Exception as e:
        print("HF API Error:", e)
        return "Error: Unable to get response from Hugging Face LLM."
