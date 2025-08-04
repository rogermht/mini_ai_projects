

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

import os

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "langchain-chatbot"

# Initialize the chat model using LangChain
model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")


# Define the messages to send to the model
messages = [
    SystemMessage(content="Answer the question as concisely as possible."),
    HumanMessage(content="What is the capital of Australia?"),
]

# Invoke the model with the messages
print(model.invoke(messages))