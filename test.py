import os

token = os.getenv("HF_TOKEN")
print("TOKEN:", token)
print("TOKEN LENGTH:", len(token) if token else None)