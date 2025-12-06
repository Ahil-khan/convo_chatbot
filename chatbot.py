import streamlit as st
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_community.chains import ConversationChain
from langchain_community.memory import ConversationBufferMemory

# Load API key from .env
load_dotenv()


# Streamlit setup
st.set_page_config(page_title="💬 Conversational Chatbot")
st.title("💬 Conversational Chatbot with Message History")

# Check if GROQ API key is loaded
if "GROQ_API_KEY" not in os.environ:
    st.error("GROQ API key not found. Please check your .env file.")
    st.stop()

# Sidebar controls
model_name = st.sidebar.selectbox(
    "Please select Groq Model",
    ["qwen/qwen3-32b", "llama-3.1-8b-instant", "openai/gpt-oss-20b"]
)
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max Tokens", 50, 300, 150)

# Session state
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)
if "history" not in st.session_state:
    st.session_state.history = []

# Show history or placeholder
if not st.session_state.history:
    st.write("👋 Start chatting by typing in the box below!")
for role, text in st.session_state.history:
    st.chat_message(role).write(text)

# User input
user_input = st.chat_input("Ask Anything")
if user_input:
    st.session_state.history.append(("user", user_input))
    try:
        llm = ChatGroq(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
        conv = ConversationChain(
            llm=llm,
            memory=st.session_state.memory,
            verbose=True
        )
        ai_response = conv.run(user_input)
        st.session_state.history.append(("assistant", ai_response))
    except Exception as e:
        st.error(f"Error: {str(e)}")

    # Rerun to update chat history
    st.rerun()