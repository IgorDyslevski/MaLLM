from openai import OpenAI

client = OpenAI(base_url="https://ftii.llm.actcognitive.org/v1", api_key="sk-b8r8-_V56LtGVoG3jgmT5A")
resp = client.chat.completions.create(
    model="bonsai2-27b",
    messages=[{"role": "user", "content": "Привет! Расскажи о себе"}],
)
print(resp.choices[0].message.content)