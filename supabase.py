from langgraph.checkpoint.postgres import PostgresSaver

from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate,MessagesPlaceholder

from langgraph.graph import StateGraph, START, END

from langgraph.graph.message import AnyMessage, add_messages

from typing import Annotated,List

from typing_extensions import TypedDict
from psycopg import Connection

from dotenv import load_dotenv

load_dotenv()


#1. Create State

class State(TypedDict):
    messages: Annotated[List[AnyMessage],add_messages]


#2. Database Connection

DB_URI= "postgresql://postgres:Postgressql1234@db.gauszjsseiyycvbjreuo.supabase.co:5432/postgres"

connection_kwargs={
    "autocommit": True,
    "prepare_threshold": 0
}

conn=Connection.connect(DB_URI,**connection_kwargs)
checkpointer=PostgresSaver(conn)
checkpointer.setup()

# 3. LLM + Prompt

llm=ChatGroq(model="llama-3.3-70b-versatile")

prompt_template=ChatPromptTemplate.from_messages([
    ("system","{system_message}"),
    MessagesPlaceholder("messages")
])

llm_model=prompt_template | llm 

# 4. Build Langgraph Workflow

graph_builder=StateGraph(State)

def Chatnode(state:State)->State:
    system_message="You are a Helpful Chatbot. Answer to the best of your knowledge"
    state["messages"]=llm_model.invoke({"system_message":system_message,"messages":state["messages"]})
    return state

graph_builder.add_node("chatnode",Chatnode)
graph_builder.add_edge(START,"chatnode")
graph_builder.add_edge("chatnode",END)


graph=graph_builder.compile(checkpointer=checkpointer)

# 5. Run the Conversation

config= {"configurable":{"thread_id":"102"}}

input_state={"messages": ["Who built you?"]}
response_state=graph.invoke(input_state,config)

# for message in response_state["messages"]:
#     message.pretty_print()


print(list(graph.get_state_history(config)))


