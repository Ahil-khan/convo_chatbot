import streamlit as st
import streamlit as st
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_classic.memory import ConversationBufferMemory   

# Load API key
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# Streamlit setup
st.set_page_config(page_title="💬 Conversational Chatbot")
st.title("💬 Conversational Chatbot ")

# Sidebar controls
model_name = st.sidebar.selectbox(
    "Select Groq Model",
    ["qwen/qwen3-32b", "llama-3.1-8b-instant", "openai/gpt-oss-20b"]
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max Tokens", 50, 300, 150)

# Initialize memory + history
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)

if "history" not in st.session_state:
    st.session_state.history = []

# User input
user_input = st.chat_input("Ask Anything...")

if user_input:
    # Save user message
    st.session_state.history.append(("user", user_input))

    # Create Groq LLM
    llm = ChatGroq(
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )

    # Invoke directly (Runnable style)
    response = llm.invoke(user_input)

    # Save assistant response
    st.session_state.history.append(("assistant", response.content))

# Display chat history
for role, text in st.session_state.history:
    st.chat_message(role).write(text)
