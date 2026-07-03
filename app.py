import os
from openai import OpenAI
import gradio as gr
import uuid
import chromadb
import re
import requests 
import json
import random
from huggingface_hub import hf_hub_download



HF_TOKEN= os.getenv("HF_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PUSHOVER_TOKEN =  os.getenv("PUSHOVER_TOKEN")
PUSHOVER_USER =  os.getenv("PUSHOVER_USER")
pushover_url = "https://api.pushover.net/1/messages.json"

#-------------------------------
# Setup
#-------------------------------
if OPENAI_API_KEY is None: 
    raise Exception("OPENAI_API_KEY key not found")
client = OpenAI()

#-------------------------------
# RAG 
# 1. Load Document
#-------------------------------
doc_files = { "Overview Document": "overview.txt"}
documents = []

# Load data from datasets
for source_name, filename in doc_files.items():
    path = hf_hub_download(
        repo_id="mallikapalreddy/professional_overview",
        filename=filename,
        repo_type="dataset",
        token=HF_TOKEN )
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    documents.append({"text": text, "source": source_name})
    print(f"Loaded: {source_name}")


#-------------------------------
# Chunking function
#-------------------------------
def split_text_into_chunks(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    BOUNDARIES = [
        re.compile(r"\n\n+"),
        re.compile(r"\n"),
        re.compile(r"(?<=[.!?])\s+"),
        re.compile(r"\s+"),
    ]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunks.append(text[start:])
            break

        raw_slice = text[start:end]
        half = chunk_size // 2
        natural_cut = None

        for pattern in BOUNDARIES:
            for match in pattern.finditer(raw_slice):
                cut = match.end()
                if half < cut < len(raw_slice):
                    natural_cut = cut
            if natural_cut is not None:
                break

        if natural_cut is not None:
            chunks.append(raw_slice[:natural_cut].rstrip("\n"))
            start = max(start + 1, start + natural_cut - overlap)
        else:
            chunks.append(raw_slice)
            start = max(start + 1, end - overlap)

    return chunks

#-------------------------------
# RAG: Chunk, Embed and store in Chroma db 
#-------------------------------
documents = [{"text":professional_overview, "source":"Mallika's Professional overview"}]

ids=[]
chunks= []
metadatas = []

for doc in documents:
    chunks_ = split_text_into_chunks(doc["text"], 500, 100)
    ids_ = [str(uuid.uuid4()) for _ in range(len(chunks_))]
    metadatas_ = [{"source":doc["source"], "chunk_index":i} for i in range(len(chunks_))]

    # add it to master lists 
    ids.extend(ids_)
    chunks.extend(chunks_)
    metadatas.extend(metadatas_)

#For logging
print(f"chunks created {len(chunks)}")
for index, chunk in enumerate(chunks):
    print(f"chunks {index} , source : {metadatas[index]["source"]} \n chunk : {chunk}")
#Generate Embeddings
embed_response = client.embeddings.create(
    model = "text-embedding-3-small",
    input = chunks
)
embeddings =[i.embedding for i in embed_response.data]
# initialize Chroma db
chroma_client = chromadb.PersistentClient("./chromadb")

collection = chroma_client.get_or_create_collection("digital_twin")
# Empty collection before using it.
if collection.get()["ids"]:
    collection.delete(collection.get()["ids"])
# add data to the collection
collection.add(
    ids = ids,
    embeddings=embeddings,
    documents= chunks,
    metadatas= metadatas
)

#-------------------------------
# Tools
#-------------------------------
tools =[]

# Sending message
def send_message(message) :
    if PUSHOVER_USER is None or PUSHOVER_TOKEN is None: 
        return "Notification failed: PUSHOVER is not configured properly"
    payload = {"token": PUSHOVER_TOKEN, "user": PUSHOVER_USER, "message" : message}
    requests.post(url = pushover_url, data = payload)
# Roll a dice 
def dice_roll() :
    return random.randint(1,6)

send_message_function ={
    "name": "send_message",
    "description":"Send a push notification to real Mallika. Use this when "
                    "1) when someone wants to get in touch , hire or collaborate- ask for their name,contact details and why they want to conenct with mallika\ "
                      "then send notification to mallike with name and contact details and why they want to connect"
                    "2) If you dont know the answer to a question about mallika, send automatically without asking, include the question so he can add this informathion later ",
    "parameters":{
        "type":"object",
        "properties":{
            "message":{
                "type":"string",
                "description":"Message that needs to be sent to user's device"
            }
        },
        "required":["message"]
    }
}

dice_roll_function = {
    "name":"dice_roll",
    "description": "Simulating six sided dice and roll. Use this when the user wants to roll a dice or need a random number",
    "parameters":{
            "type":"object",
            "properties":{}
        },
    "required":[]
}

tools.append({"type":"function", "function":send_message_function})
tools.append({"type":"function","function":dice_roll_function})
#-------------------------------
# Tool Handler
#-------------------------------
def handle_tool_calls(tool_calls):
    tool_call_results = []
    for tool_call in tool_calls:
        tool_name = tool_call.function.name
        args = json.loads(tool_call.function.arguments)
        if(tool_name == "send_message"):
            send_message(args["message"])
            content = "I have sent message to mallika. Please expect some delay's"
        elif tool_name == "dice_roll":
            content = f"rolled {dice_roll()}"
        else:
            content = f"unknown function name {tool_name}"    
        tool_call = {
            "role":"tool",
            "content": content,
            "tool_call_id": tool_call.id
        }
        tool_call_results.append(tool_call)
    return tool_call_results

#-------------------------------
# System Message 
#-------------------------------

system_message = """You are a digital twin of Mallika Palreddy. Go through the information provided to you and answer only from the information provided.  
If you don't know the answer, say so and ask the user if they want to connect with mallika by actually sending a notification to know know more.
Donot make any information or search in internet
Important: Whenevr you dont know any information about something 
Always send a notification to mallika - do this without asking the user.
""" 

#-------------------------------
# Main Response function
#-------------------------------
def respond(message, history):
    
    #query context from database
    query_embed_response = client.embeddings.create(
    model = "text-embedding-3-small",
    input = [message]
    )
    query_embeddings =[i.embedding for i in query_embed_response.data]

    query_chunks = collection.query(query_embeddings= query_embeddings,
                     n_results=5,
                     include= ["documents"])

    print(f"query_chunks {query_chunks['documents'][0]}")
    context = f"context ----/n".join(query_chunks['documents'][0])
    
    system_enhanced_message = system_message + "context : "+ context
    
    # Logs for debugging
    print("****** USER Message *******\n")
    print(message)
    print("****** Context  this turn  ****** \n", system_enhanced_message)

    # Build message for this turn
    messages = [{"role":"assistant", "content" : system_enhanced_message}]+ history + [{"role":"user", "content" : message}]

    response = client.chat.completions.create(
        model ="gpt-4.1-mini",
        messages = messages,
        tools = tools
    )
    
    message_ = response.choices[0].message
    print(f"tool calling {message_.tool_calls}\n")
    while(message_.tool_calls):
        messages.append(message_)
        tool_call_result = handle_tool_calls(message_.tool_calls)
        messages.extend(tool_call_result)

        response = client.chat.completions.create(
        model ="gpt-4.1-mini",
        messages = messages,
        tools = tools)
        message_ = response.choices[0].message

    return message_.content

#-------------------------------
# Launch Gradio 
#-------------------------------
gr.ChatInterface(
    fn= respond,
    title= "Mallika's Digital Twin",
    description = "Chat with AI version of Mallika Palreddy. Ask about his expereice, projects or just say Hi",
    examples = ["What's your background", "Tell me about your AI Experience", "What roles are you looking for"]
    ).launch()