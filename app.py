import streamlit as st
import os
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 🔑 Your API Key
GOOGLE_API_KEY = "AIzaSyDxwG1bMsL7FmsL5Tw7PWsB5f1Z3Mt3Rpk"
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# Initialize Gemini
model = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY,
    streaming=True
)

HISTORY_FILE = "chat_history.json"

# Load chat history from file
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
    return [SystemMessage(content="You are a helpful AI assistant")]

# Save chat history to file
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

# --- Streamlit UI ---
st.set_page_config(page_title="AI CHATBOT", page_icon="🤖", layout="centered")

# 🎨 Custom CSS
st.markdown("""
<style>
    /* Background with robot watermark */
    .stApp {
        background: #0d1117 url("https://cdn-icons-png.flaticon.com/512/4712/4712109.png") no-repeat RIGHT;
        background-size: 300px;   /* size of the robot */
        background-attachment: fixed;
        color: #e5e7eb;
        font-family: 'Inter', sans-serif;
        opacity: 0.95; /* keeps it subtle */
    }
   
    /* Base bubble */
    .chat-bubble {
        padding: 12px 16px;
        border-radius: 14px;
        margin: 8px 0;
        max-width: 70%;
        font-size: 15px;
        line-height: 1.5;
        animation: fadeIn 0.3s ease-in-out;
        border: 1px solid transparent;
    }

    /* User bubble - flat solid blue */
    .user-bubble {
        background: #1d4ed8;
        color: white;
        margin-left: auto;
        text-align: left;
        border-radius: 14px 14px 4px 14px;
    }

    /* AI bubble - flat gray */
    .ai-bubble {
        background: #374151;
        color: #f3f4f6;
        margin-right: auto;
        text-align: left;
        border-radius: 14px 14px 14px 4px;
    }

    /* Smooth fade-in */
    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(8px);}
        to {opacity: 1; transform: translateY(0);}
    }

    /* Input box */
    .stChatInput textarea {
        text-align: left !important;
        border-radius: 10px !important;
        padding: 12px !important;
        font-size: 14px !important;
        background: #1f2937 !important;
        border: 1px solid #374151 !important;
        color: #f9fafb !important;
        transition: border 0.25s ease-in-out, background 0.25s;
    }

    .stChatInput textarea:focus {
        outline: none !important;
        border: 1px solid #3b82f6 !important;
        background: #111827 !important;
    }
</style>



""", unsafe_allow_html=True)


st.markdown("<h1 style='text-align: center; color:#38bdf8;'>🤖 AI CHATBOT</h1>", unsafe_allow_html=True)

# Load chat history into session
if "chat_history" not in st.session_state:
    st.session_state.chat_history = load_history()

# Display messages
for msg in st.session_state.chat_history[1:]:  # skip system
    if isinstance(msg, HumanMessage):
        st.markdown(f"<div class='chat-bubble user-bubble'>{msg.content}</div>", unsafe_allow_html=True)
    elif isinstance(msg, AIMessage):
        st.markdown(f"<div class='chat-bubble ai-bubble'>{msg.content}</div>", unsafe_allow_html=True)

# User input
user_input = st.chat_input("💬 Type your message here...")

if user_input:
    # Add user message
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    st.markdown(f"<div class='chat-bubble user-bubble'>{user_input}</div>", unsafe_allow_html=True)

    # AI Response (streamed only once)
    full_response = ""
    response_placeholder = st.empty()

    with st.spinner("AI is typing..."):
        for chunk in model.stream(st.session_state.chat_history):
            if chunk.content:
                full_response += chunk.content
                response_placeholder.markdown(
                    f"<div class='chat-bubble ai-bubble'>{full_response}▌</div>",
                    unsafe_allow_html=True
                )

    # Replace streaming text with final response
    response_placeholder.markdown(
        f"<div class='chat-bubble ai-bubble'>{full_response}</div>",
        unsafe_allow_html=True
    )

    # Save reply
    st.session_state.chat_history.append(AIMessage(content=full_response))
    save_history(st.session_state.chat_history)
