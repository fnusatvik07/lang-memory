import uuid
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore, BaseStore
from typing import Annotated, List
from typing_extensions import TypedDict
from langchain.schema.runnable import RunnableConfig

# -----------------------------
# 0. Load API Key
# -----------------------------
load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")
print("Groq Key Loaded:", bool(groq_key))
if not groq_key:
    raise EnvironmentError("❌ GROQ_API_KEY missing! Add it to your .env file.")

# -----------------------------
# 1. Define the State Schema
# -----------------------------
class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]

# -----------------------------
# 2. Create Checkpointer + Shared Store
# -----------------------------
checkpointer = InMemorySaver()
in_memory_store = InMemoryStore()

# -----------------------------
# 3. LLM and Prompt Setup
# -----------------------------
llm = ChatGroq(model="llama-3.3-70b-versatile")

prompt = ChatPromptTemplate.from_messages([
    ("system", "{system_message}"),
    MessagesPlaceholder("messages")
])
llm_chain = prompt | llm

# -----------------------------
# 4. Define Nodes
# -----------------------------
def memory_update_node(state: State, config: RunnableConfig, *, store: BaseStore) -> State:
    """Store full user messages that contain 'I like'."""
    user_id = config["configurable"]["user_id"]
    namespace = (user_id, "memories")

    last_message = state["messages"][-1].content

    if "i like" in last_message.lower():
        memory_id = str(uuid.uuid4())
        memory = {"memory_text": last_message.strip()}
        store.put(namespace, memory_id, memory)
        print(f"[🧠 Memory Stored] {memory}")

    return state


def chat_with_memory_node(state: State, config: RunnableConfig, *, store: BaseStore) -> State:
    """Use stored full memories when replying."""
    user_id = config["configurable"]["user_id"]
    namespace = (user_id, "memories")

    memory_context = ""
    memories = store.search(namespace)
    if memories:
        all_memory_texts = [m.value["memory_text"] for m in memories]
        memory_context = "\n".join(all_memory_texts)

    last_user_message = state["messages"][-1].content

    system_message = (
        "You are a friendly assistant that remembers user preferences across conversations.\n\n"
        f"User's remembered statements:\n{memory_context}\n\n"
        "Use these memories if they are relevant to your reply."
    )

    response = llm_chain.invoke({
        "system_message": system_message,
        "messages": [{"role": "user", "content": last_user_message}]
    })

    state["messages"].append(response)
    return state

# -----------------------------
# 5. Build the LangGraph
# -----------------------------
graph_builder = StateGraph(State)
graph_builder.add_node("memory_update", memory_update_node)
graph_builder.add_node("chat", chat_with_memory_node)
graph_builder.add_edge(START, "memory_update")
graph_builder.add_edge("memory_update", "chat")
graph_builder.add_edge("chat", END)

graph = graph_builder.compile(checkpointer=checkpointer, store=in_memory_store)

# -----------------------------
# 6. Simulate Multi-Thread Conversation
# -----------------------------
print("\n=== THREAD 1: Teaching the bot your preferences ===")
user_id = "user_1"
config1 = {"configurable": {"thread_id": "thread_1", "user_id": user_id}}

graph.invoke({"messages": [{"role": "user", "content": "I like pizza with extra cheese"}]}, config1)
graph.invoke({"messages": [{"role": "user", "content": "I like going for long walks"}]}, config1)
graph.invoke({"messages": [{"role": "user", "content": "What did I tell you about myself?"}]}, config1)

print("\n=== THREAD 2: Continue in another thread ===")
config2 = {"configurable": {"thread_id": "thread_2", "user_id": user_id}}

result = graph.invoke({"messages": [{"role": "user", "content": "Hi again, do you remember my likes?"}]}, config2)

print("\n🤖 Bot Reply:")
for msg in result["messages"]:
    # HumanMessage and AIMessage both have `.type` and `.content`
    msg_type = getattr(msg, "type", "unknown").upper()
    msg_text = getattr(msg, "content", str(msg))
    print(f"{msg_type}: {msg_text}")

print("\n✅ Demo complete! The bot remembered your full messages across threads.")
