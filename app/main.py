# Enhanced main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from .graph import enhanced_graph
from datetime import datetime
import logging
import json

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Professional Research Intelligence API",
    description="Multi-agent RAG system for generating executive-level research reports",
    version="2.0.0"
)

# Enhanced CORS for production
origins = [
    "http://localhost:3000",
    "http://localhost:5173", 
    "https://paperbrain-xi.vercel.app/"  # Add your production domain
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"]
)

class ResearchQuery(BaseModel):
    query: str = Field(..., description="Research topic or question", min_length=5)
    priority: str = Field("standard", description="Priority level: urgent, standard, comprehensive")
    focus_areas: list = Field([], description="Specific areas to focus on")

class ResearchResponse(BaseModel):
    report: str
    executive_summary: str
    visuals: list
    sources: list
    confidence: float
    research_quality: dict
    generation_time: float
    timestamp: str

@app.get("/")
async def root():
    return {
        "service": "Professional Research Intelligence API",
        "version": "2.0.0",
        "status": "operational",
        "capabilities": [
            "Multi-agent research coordination",
            "Professional data visualization", 
            "Source validation and fact-checking",
            "Executive report generation",
            "Strategic analysis and insights"
        ]
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "agents": ["researcher", "analyst", "fact_checker", "visualizer", "writer"]
    }

@app.post("/v1/generate-report", response_model=ResearchResponse)
async def generate_professional_report(query: ResearchQuery):
    """Generate a comprehensive professional research report"""
    start_time = datetime.now()
    
    try:
        logger.info(f"🚀 Starting research generation for: {query.query}")
        
        # Enhance query based on priority
        enhanced_query = enhance_query_based_on_priority(query.query, query.priority, query.focus_areas)
        
        # Initialize enhanced state
        inputs = {
            "messages": [HumanMessage(content=enhanced_query)],
            "history": "",
            "visuals": [],
            "sources": [],
            "confidence": 0.0,
            "research_quality": {},
            "executive_summary": "",
            "stage_outputs": {}
        }
        
        # Execute the enhanced workflow
        logger.info("🔄 Executing multi-agent research workflow...")
        result = enhanced_graph.invoke(inputs)
        
        # Calculate generation time
        generation_time = (datetime.now() - start_time).total_seconds()
        
        # Format response
        response_data = {
            "report": result["messages"][-1].content if result.get("messages") else "Report generation failed",
            "executive_summary": result.get("executive_summary", "Summary not available"),
            "visuals": result.get("visuals", []),
            "sources": result.get("sources", []),
            "confidence": result.get("confidence", 0.0),
            "research_quality": result.get("research_quality", {}),
            "generation_time": round(generation_time, 2),
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"✅ Research completed in {generation_time:.2f}s with confidence {response_data['confidence']:.2f}")
        
        return ResearchResponse(**response_data)
        
    except Exception as e:
        logger.error(f"❌ Research generation failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Research generation failed",
                "message": str(e),
                "timestamp": datetime.now().isoformat()
            }
        )

@app.post("/v1/quick-analysis")
async def quick_analysis(query: ResearchQuery):
    """Generate a quick analysis (researcher + analyst only)"""
    try:
        logger.info(f"⚡ Quick analysis for: {query.query}")
        
        # Simplified workflow for quick results
        inputs = {
            "messages": [HumanMessage(content=query.query)],
            "history": "",
            "visuals": [],
            "sources": [],
            "confidence": 0.0,
            "research_quality": {},
            "executive_summary": "",
            "stage_outputs": {}
        }
        
        # Execute just research and analysis
        from .graph import researcher_node, analyst_node
        
        # Research phase
        research_result = researcher_node(inputs)
        
        # Analysis phase
        analysis_result = analyst_node(research_result)
        
        return {
            "research_findings": research_result.get("stage_outputs", {}).get("researcher", ""),
            "strategic_analysis": analysis_result.get("stage_outputs", {}).get("analyst", ""),
            "sources": research_result.get("sources", []),
            "confidence": 0.7,  # Default for quick analysis
            "generation_time": 30,  # Estimated
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Quick analysis failed: {str(e)}")

def enhance_query_based_on_priority(query: str, priority: str, focus_areas: list) -> str:
    """Enhance the query based on priority and focus areas"""
    enhancements = []
    
    if priority == "urgent":
        enhancements.append("Focus on immediate, actionable insights and current market conditions.")
    elif priority == "comprehensive":
        enhancements.append("Provide deep, comprehensive analysis with historical context and future projections.")
    
    if focus_areas:
        focus_text = ", ".join(focus_areas)
        enhancements.append(f"Pay special attention to: {focus_text}")
    
    if enhancements:
        enhanced = f"{query}\n\nAdditional Instructions: {' '.join(enhancements)}"
        return enhanced
    
    return query

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)