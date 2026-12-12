from langchain.chat_models import init_chat_model
import os

model_name = os.getenv("MODEL_NAME")
model_provider = os.getenv("MODEL_PROVIDER")

if not model_name or not model_provider:
    raise RuntimeError("Set MODEL_NAME and MODEL_PROVIDER in .env")

model = init_chat_model(
    model_name, 
    model_provider=model_provider,
    temperature = 0 # This is ignored automatically as gemini-2.5-flash uses fixed sampling setting.
    #timeout = 
    #max_retries =
    #configurable_fiels
)