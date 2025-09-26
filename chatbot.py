import os
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# Your valid Google API key
GOOGLE_API_KEY = "AIzaSyDxwG1bMsL7FmsL5Tw7PWsB5f1Z3Mt3Rpk"
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# Initialize Gemini model (fast version)
model = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",  # fastest Gemini
    google_api_key=GOOGLE_API_KEY,
    streaming=False            # ✅ no token-by-token lag
)

HISTORY_FILE = "chat_history.json"
MAX_HISTORY = 5  # keep only last 5 messages for speed

# 🔹 Load history from JSON if available
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        history = []
        for msg in raw:
            if msg["role"] == "system":
                history.append(SystemMessage(content=msg["content"]))
            elif msg["role"] == "user":
                history.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                history.append(AIMessage(content=msg["content"]))
        return history
    else:
        return [SystemMessage(content="You are a helpful AI assistant")]

# 🔹 Save history to JSON
def save_history(history):
    raw = []
    for m in history:
        if isinstance(m, SystemMessage):
            raw.append({"role": "system", "content": m.content})
        elif isinstance(m, HumanMessage):
            raw.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            raw.append({"role": "assistant", "content": m.content})
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)

# Load existing history
chat_history = load_history()

# 🔹 Chat loop
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    chat_history.append(HumanMessage(content=user_input))

    # ✅ Only keep recent history for faster response
    context = chat_history[-MAX_HISTORY:]

    # Get full response instantly (no streaming delay)
    response = model.invoke(context)

    print("AI:", response.content)

    chat_history.append(AIMessage(content=response.content))

    # Print recent chat only
    print("\n--- Recent Chat ---")
    for msg in context[1:]:
        role = "User" if isinstance(msg, HumanMessage) else "AI"
        print(f"{role}: {msg.content}")
    print("--------------------\n")

# Save history when exiting
save_history(chat_history)
print(f"💾 Chat history saved to {HISTORY_FILE}")
