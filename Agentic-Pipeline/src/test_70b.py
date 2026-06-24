from openai import OpenAI

client = OpenAI(
    base_url="https://api.aimlapi.com/v1",
    api_key="",
)

# response = client.chat.completions.create(
#    model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
#    messages=[
#        {
#            "role": "user",
#            "content": "What is the capital of France?"
#        }
#    ]
# )

response = client.chat.completions.create(
    model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
    messages=[
        {
            "role": "user",
            "content": "What is the capital of France and what is the capital of India?",
        }
    ],
    response_format={"type": "json_object"},
)

message = response.choices[0].message.content
print(f"Assistant: {message}")
