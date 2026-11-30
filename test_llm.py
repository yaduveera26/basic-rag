import ollama

response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": "What is Python? Explain in two sentences."
        }
    ]
)

print(response["message"]["content"])