from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import AnyMessage, add_messages

from typing import Annotated, List
from typing_extensions import TypedDict
import sqlite3
from dotenv import load_dotenv

load_dotenv()

# 1. Define State
class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]

# 2. SQLite Connection + Checkpointer
# The database file will be created locally if it doesn't exist
DB_PATH = "conversation_memory.db"

# Connect to SQLite
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn)
checkpointer.setup()

# 3. LLM + Prompt
llm = ChatGroq(model="llama-3.3-70b-versatile")

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "{system_message}"),
    MessagesPlaceholder("messages")
])

llm_model = prompt_template | llm

# 4. Build LangGraph Workflow
graph_builder = StateGraph(State)

def Chatnode(state: State) -> State:
    system_message = "You are a Helpful Chatbot. Answer to the best of your knowledge."
    state["messages"] = llm_model.invoke({"system_message": system_message, "messages": state["messages"]})
    return state

graph_builder.add_node("chatnode", Chatnode)
graph_builder.add_edge(START, "chatnode")
graph_builder.add_edge("chatnode", END)

# Compile graph with SQLite checkpointer
graph = graph_builder.compile(checkpointer=checkpointer)

# 5. Run the Conversation
config = {"configurable": {"thread_id": "102"}}
input_state = {"messages": ["Who built you?"]}
response_state = graph.invoke(input_state, config)

# Print conversation history
print(list(graph.get_state_history(config)))
