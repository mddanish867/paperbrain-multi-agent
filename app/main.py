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
    inputs = {
        "messages": [HumanMessage(content=query.query)],
        "history": "",
        "visuals": [],
        "sources": [],
        "confidence": 0.0
    }
    result = graph.invoke(inputs)
    return {
        "report": result["messages"][-1].content,
        "visuals": result.get("visuals", []),
        "sources": result.get("sources", []),
        "confidence": result.get("confidence", 0.0)
    }