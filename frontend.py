import streamlit as st
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import AnyMessage, add_messages
from typing import Annotated, List
from typing_extensions import TypedDict
from dotenv import load_dotenv

# -----------------------------
# 1. Environment and Setup
# -----------------------------
load_dotenv()
DB_PATH = "conversation_memory.db"

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn)
checkpointer.setup()

# -----------------------------
# 2. Define State
# -----------------------------
class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]

# -----------------------------
# 3. LLM + Prompt Setup
# -----------------------------
llm = ChatGroq(model="llama-3.3-70b-versatile")

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "{system_message}"),
    MessagesPlaceholder("messages")
])
llm_model = prompt_template | llm

# -----------------------------
# 4. LangGraph Workflow
# -----------------------------
graph_builder = StateGraph(State)

def Chatnode(state: State) -> State:
    system_message = "You are a Helpful Chatbot. Answer to the best of your knowledge."
    state["messages"] = llm_model.invoke({
        "system_message": system_message,
        "messages": state["messages"]
    })
    return state

graph_builder.add_node("chatnode", Chatnode)
graph_builder.add_edge(START, "chatnode")
graph_builder.add_edge("chatnode", END)
graph = graph_builder.compile(checkpointer=checkpointer)

# -----------------------------
# 5. Streamlit UI
# -----------------------------
st.set_page_config(page_title="LangGraph Chat with SQLite Memory", page_icon="🤖", layout="wide")
st.title("💬 LangGraph Chat with SQLite Memory")

st.sidebar.header("🧵 Conversation Threads")

# Fetch existing threads
def get_all_thread_ids():
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT thread_id FROM checkpoints")
        rows = cursor.fetchall()
        return [row[0] for row in rows if row[0] is not None]
    except Exception:
        return []

thread_ids = get_all_thread_ids()

# Sidebar controls
selected_thread = st.sidebar.selectbox("Select a Thread ID:", ["Select Thread"] + thread_ids + ["➕ Start New Thread"])

# Manage thread creation / selection
if selected_thread == "➕ Start New Thread":
    new_thread_id = st.sidebar.text_input("Enter new Thread ID:")
    if st.sidebar.button("Confirm New Thread"):
        if new_thread_id.strip():
            st.session_state["active_thread"] = new_thread_id.strip()
            st.session_state["chat_history"] = []
            st.sidebar.success(f"✅ Thread '{new_thread_id}' created!")
        else:
            st.sidebar.warning("Please enter a valid thread ID.")
elif selected_thread != "Select Thread":
    st.session_state["active_thread"] = selected_thread

# Safety check — ensure a valid active thread exists
if "active_thread" not in st.session_state:
    st.info("Please select or create a thread from the sidebar to start chatting.")
    st.stop()

thread_id = st.session_state["active_thread"]
config = {"configurable": {"thread_id": thread_id}}

st.sidebar.markdown(f"**Active Thread:** `{thread_id}`")

# -----------------------------
# 6. Chat Logic + State Loading
# -----------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

def extract_message_text(message):
    if hasattr(message, "content"):
        return message.content
    elif isinstance(message, dict) and "content" in message:
        return message["content"]
    elif isinstance(message, str):
        return message
    return str(message)

def load_conversation_history(thread_id):
    try:
        history_states = list(graph.get_state_history({"configurable": {"thread_id": thread_id}}))
        all_msgs = []
        for state in history_states:
            messages = state.values.get("messages", [])
            for msg in messages:
                all_msgs.append(extract_message_text(msg))
        return all_msgs
    except Exception:
        return []

# Load only if user switched threads
if "last_loaded_thread" not in st.session_state or st.session_state.last_loaded_thread != thread_id:
    st.session_state.chat_history = load_conversation_history(thread_id)
    st.session_state.last_loaded_thread = thread_id

# -----------------------------
# 7. Chat Display
# -----------------------------
st.subheader(f"💬 Conversation for Thread `{thread_id}`")

for i, msg in enumerate(st.session_state.chat_history):
    role = "🧑 You" if i % 2 == 0 else "🤖 Bot"
    color = "#DCF8C6" if i % 2 == 0 else "#E8E8E8"
    st.markdown(
        f"<div style='background:{color}; padding:10px; border-radius:10px; margin:5px 0;'>"
        f"<b>{role}:</b> {msg}</div>",
        unsafe_allow_html=True
    )

# -----------------------------
# 8. Chat Input + Instant Reply
# -----------------------------
user_message = st.text_input("Your message:", placeholder="Type something and press Enter...")

if st.button("Send"):
    if user_message.strip():
        # Append user message instantly
        st.session_state.chat_history.append(user_message)

        # Run LangGraph
        input_state = {"messages": [user_message]}
        response_state = graph.invoke(input_state, config)

        # Extract AI reply
        bot_reply = ""
        if "messages" in response_state:
            messages = response_state["messages"]
            if isinstance(messages, list) and len(messages) > 0:
                bot_reply = extract_message_text(messages[-1])

        # Append AI reply instantly
        st.session_state.chat_history.append(bot_reply)

        # Show immediately
        st.markdown(
            f"<div style='background:#E8E8E8; padding:10px; border-radius:10px; margin:5px 0;'>"
            f"<b>🤖 Bot:</b> {bot_reply}</div>",
            unsafe_allow_html=True
        )

        st.rerun()
    else:
        st.warning("Please type a message before sending.")

# -----------------------------
# 9. Debug / Raw Thread View
# -----------------------------
with st.expander("🧠 View Stored Threads (Raw SQLite)"):
    st.write(thread_ids)
