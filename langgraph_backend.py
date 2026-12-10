from langgraph.graph import StateGraph,START,END
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
import os
import certifi
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found. Check your .env file.")

llm = ChatGroq(
    groq_api_key=api_key,
    model="openai/gpt-oss-20b",
    temperature=0
)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]

def chat_node(state: ChatState):

    messages = state['messages']
    response = llm.invoke(messages)
    return {'messages':response}

checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node('chat_node',chat_node)

graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)

chatbot = graph.compile(checkpointer=checkpointer)

