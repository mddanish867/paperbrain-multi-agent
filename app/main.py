from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from .graph import graph

app = FastAPI()

origins = ["http://localhost:3000"]  # React dev port
app.add_middleware(
    CORSMiddleware, 
    allow_origins=origins, 
    allow_credentials=True, 
    allow_methods=["*"], 
    allow_headers=["*"]
)

class Query(BaseModel):
    query: str

@app.post("/v1/generate-report")
async def generate_report(query: Query):
    # Initialize state with both messages and history
    inputs = {
        "messages": [HumanMessage(content=query.query)],
        "history": ""  # Initialize history as empty string
    }
    result = graph.invoke(inputs)
    return {"report": result["messages"][-1].content}