# Enhanced graph.py
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any
from langchain_core.messages import HumanMessage, AIMessage
from .agents import researcher, analyst, fact_checker, visualizer, writer
import json
import re
from datetime import datetime

class EnhancedAgentState(TypedDict):
    messages: List[HumanMessage]
    history: str
    visuals: List[Dict[str, Any]]  # Enhanced visual metadata
    sources: List[Dict[str, Any]]  # Enhanced source tracking
    confidence: float
    research_quality: Dict[str, Any]  # New quality metrics
    executive_summary: str  # Key takeaways
    stage_outputs: Dict[str, str]  # Track each agent's output

def researcher_node(state: EnhancedAgentState):
    """Enhanced researcher with better data extraction"""
    history = state.get("history", "")
    query = state["messages"][-1].content if state["messages"] else ""
    
    print(f"🔍 RESEARCHER: Starting comprehensive research on: {query}")
    
    try:
        result = researcher.invoke({
            "messages": state["messages"],
            "agent_history": history
        })
        
        output = result.get('output', '')
        
        # Extract sources from researcher output
        sources = extract_sources_from_text(output)
        
        # Extract key statistics
        stats = extract_statistics_from_text(output)
        
        new_history = history + f"\n\n=== RESEARCHER OUTPUT ===\n{output}\n"
        
        return {
            "history": new_history,
            "sources": state.get("sources", []) + sources,
            "research_quality": {
                "sources_found": len(sources),
                "statistics_extracted": len(stats),
                "search_depth": "comprehensive" if "Search" in output else "basic"
            },
            "stage_outputs": {**state.get("stage_outputs", {}), "researcher": output}
        }
    except Exception as e:
        error_msg = f"Research error: {str(e)}"
        print(f"❌ RESEARCHER ERROR: {error_msg}")
        return {
            "history": history + f"\n\nRESEARCHER ERROR: {error_msg}\n",
            "research_quality": {"error": error_msg},
            "stage_outputs": {**state.get("stage_outputs", {}), "researcher": error_msg}
        }

def analyst_node(state: EnhancedAgentState):
    """Enhanced analyst with structured insights"""
    history = state.get("history", "")
    
    print("📊 ANALYST: Generating strategic insights...")
    
    try:
        result = analyst.invoke({
            "messages": [HumanMessage(content=history)],
            "agent_history": ""
        })
        
        output = result.get('output', '')
        
        # Extract key insights
        insights = extract_insights_from_analysis(output)
        
        new_history = history + f"\n\n=== ANALYST OUTPUT ===\n{output}\n"
        
        return {
            "history": new_history,
            "research_quality": {
                **state.get("research_quality", {}),
                "insights_generated": len(insights),
                "analysis_depth": "strategic" if "Strategic" in output else "basic"
            },
            "stage_outputs": {**state.get("stage_outputs", {}), "analyst": output}
        }
    except Exception as e:
        error_msg = f"Analysis error: {str(e)}"
        print(f"❌ ANALYST ERROR: {error_msg}")
        return {
            "history": history + f"\n\nANALYST ERROR: {error_msg}\n",
            "stage_outputs": {**state.get("stage_outputs", {}), "analyst": error_msg}
        }

def fact_checker_node(state: EnhancedAgentState):
    """Enhanced fact checker with detailed validation"""
    history = state.get("history", "")
    
    print("✅ FACT CHECKER: Validating research integrity...")
    
    try:
        result = fact_checker.invoke({
            "messages": [HumanMessage(content=history)],
            "agent_history": ""
        })
        
        output = result.get('output', '')
        
        # Extract confidence score
        confidence = extract_confidence_score(output)
        
        # Update source validation
        validated_sources = validate_and_update_sources(state.get("sources", []), output)
        
        new_history = history + f"\n\n=== FACT CHECKER OUTPUT ===\n{output}\n"
        
        return {
            "history": new_history,
            "confidence": confidence,
            "sources": validated_sources,
            "research_quality": {
                **state.get("research_quality", {}),
                "fact_check_score": confidence,
                "sources_validated": len(validated_sources)
            },
            "stage_outputs": {**state.get("stage_outputs", {}), "fact_checker": output}
        }
    except Exception as e:
        error_msg = f"Fact checking error: {str(e)}"
        print(f"❌ FACT CHECKER ERROR: {error_msg}")
        return {
            "history": history + f"\n\nFACT CHECKER ERROR: {error_msg}\n",
            "confidence": 0.5,  # Default medium confidence
            "stage_outputs": {**state.get("stage_outputs", {}), "fact_checker": error_msg}
        }

def visualizer_node(state: EnhancedAgentState):
    """Enhanced visualizer with better chart management"""
    history = state.get("history", "")
    
    print("📈 VISUALIZER: Creating professional data visualizations...")
    
    try:
        result = visualizer.invoke({
            "messages": [HumanMessage(content=history)],
            "agent_history": ""
        })
        
        output = result.get('output', '')
        
        # Extract charts from output
        charts = extract_charts_from_output(output)
        
        # Format visuals with metadata
        formatted_visuals = []
        for chart in charts:
            if chart.get('base64_data'):
                formatted_visuals.append({
                    "type": "chart",
                    "title": chart.get('title', 'Generated Chart'),
                    "description": chart.get('description', ''),
                    "base64": chart['base64_data'],
                    "chart_type": chart.get('chart_type', 'unknown')
                })
        
        new_history = history + f"\n\n=== VISUALIZER OUTPUT ===\n{output}\n"
        
        return {
            "history": new_history,
            "visuals": formatted_visuals,
            "research_quality": {
                **state.get("research_quality", {}),
                "charts_created": len(formatted_visuals),
                "visualization_quality": "professional" if formatted_visuals else "none"
            },
            "stage_outputs": {**state.get("stage_outputs", {}), "visualizer": output}
        }
    except Exception as e:
        error_msg = f"Visualization error: {str(e)}"
        print(f"❌ VISUALIZER ERROR: {error_msg}")
        return {
            "history": history + f"\n\nVISUALIZER ERROR: {error_msg}\n",
            "visuals": state.get("visuals", []),
            "stage_outputs": {**state.get("stage_outputs", {}), "visualizer": error_msg}
        }

def writer_node(state: EnhancedAgentState):
    """Enhanced writer with executive summary extraction"""
    history = state.get("history", "")
    
    print("✍️ WRITER: Crafting executive-level strategic report...")
    
    try:
        result = writer.invoke({
            "messages": [HumanMessage(content=history)],
            "agent_history": ""
        })
        
        output = result.get('output', '')
        
        # Extract executive summary
        exec_summary = extract_executive_summary(output)
        
        # Add metadata to the report
        enhanced_report = add_report_metadata(output, state)
        
        return {
            "messages": [AIMessage(content=enhanced_report)],
            "history": history + f"\n\n=== WRITER OUTPUT ===\n{output}\n",
            "executive_summary": exec_summary,
            "research_quality": {
                **state.get("research_quality", {}),
                "report_length": len(output.split()),
                "completion_status": "success"
            },
            "stage_outputs": {**state.get("stage_outputs", {}), "writer": output}
        }
    except Exception as e:
        error_msg = f"Writing error: {str(e)}"
        print(f"❌ WRITER ERROR: {error_msg}")
        fallback_report = create_fallback_report(state, error_msg)
        return {
            "messages": [AIMessage(content=fallback_report)],
            "history": history + f"\n\nWRITER ERROR: {error_msg}\n",
            "executive_summary": "Report generation encountered errors",
            "research_quality": {
                **state.get("research_quality", {}),
                "completion_status": "error",
                "error": error_msg
            },
            "stage_outputs": {**state.get("stage_outputs", {}), "writer": error_msg}
        }

# Utility Functions for Enhanced Processing

def extract_sources_from_text(text: str) -> List[Dict[str, Any]]:
    """Extract and format sources from research text"""
    sources = []
    
    # Look for common source patterns
    patterns = [
        r'(?:https?://)?(?:www\.)?([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})',
        r'([A-Z][a-zA-Z\s&,]+(?:Institute|Research|Foundation|Corporation|Company|LLC|Inc))',
        r'([A-Z][a-zA-Z\s]+(?:Report|Study|Survey|Analysis))',
    ]
    
    source_counter = {}
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches[:10]:  # Limit to prevent spam
            if isinstance(match, tuple):
                match = match[0] if match[0] else (match[1] if len(match) > 1 else str(match))
            
            if len(str(match)) > 5 and str(match) not in source_counter:
                source_counter[str(match)] = True
                credibility = assess_source_credibility(str(match))
                sources.append({
                    "url": f"https://{match}" if not match.startswith('http') and '.' in str(match) else str(match),
                    "snippet": extract_context_around_source(text, str(match)),
                    "credibility": credibility,
                    "type": "web" if '.' in str(match) else "organization"
                })
    
    return sources

def assess_source_credibility(source: str) -> str:
    """Assess source credibility based on domain/organization"""
    high_cred = ['reuters', 'wsj', 'bloomberg', 'forbes', 'harvard', 'mit', 'stanford', 
                 'mckinsey', 'deloitte', 'gartner', 'idc', 'pwc', 'accenture', 'bcg']
    medium_cred = ['techcrunch', 'venturebeat', 'wired', 'ars-technica', 'zdnet', 'cnet']
    
    source_lower = source.lower()
    if any(cred in source_lower for cred in high_cred):
        return "High"
    elif any(cred in source_lower for cred in medium_cred):
        return "Medium"
    return "Low"

def extract_context_around_source(text: str, source: str) -> str:
    """Extract context around a source mention"""
    try:
        pos = text.lower().find(source.lower())
        if pos != -1:
            start = max(0, pos - 50)
            end = min(len(text), pos + len(source) + 50)
            context = text[start:end].strip()
            return context if len(context) > 20 else f"Referenced in context of research findings"
        return "Source mentioned in research"
    except:
        return "Source validation pending"

def extract_statistics_from_text(text: str) -> List[Dict[str, str]]:
    """Extract statistical information from text"""
    stats = []
    
    # Patterns for statistics
    patterns = [
        r'(\d+(?:\.\d+)?%)',  # Percentages
        r'(\$\d+(?:\.\d+)?[BMK]?)',  # Dollar amounts
        r'(\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:million|billion|thousand|M|B|K))?)',  # Large numbers
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches[:15]:  # Limit to key stats
            context = extract_context_around_source(text, str(match))
            stats.append({
                "value": str(match),
                "context": context[:100] + "..." if len(context) > 100 else context
            })
    
    return stats

def extract_insights_from_analysis(text: str) -> List[str]:
    """Extract key insights from analyst output"""
    insights = []
    
    # Look for structured insights
    patterns = [
        r'(?:Key\s+)?Insight\s*\d*:?\s*(.+?)(?:\n|$)',
        r'(?:Finding\s*\d*:?\s*(.+?)(?:\n|$))',
        r'(?:Trend\s*\d*:?\s*(.+?)(?:\n|$))',
        r'(?:Opportunity\s*\d*:?\s*(.+?)(?:\n|$))',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        for match in matches[:8]:  # Limit insights
            if len(match.strip()) > 20:
                insights.append(match.strip())
    
    return insights

def extract_confidence_score(text: str) -> float:
    """Extract confidence score from fact checker output"""
    try:
        # Look for confidence patterns
        patterns = [
            r'(?:Overall\s+)?Confidence(?:\s+Score)?:\s*(\d*\.?\d+)',
            r'(\d\.\d+)(?:\s*confidence)',
            r'(\d+)%\s*confidence',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                score = float(matches[0])
                # Normalize to 0-1 scale
                if score > 1:
                    score = score / 100
                return min(1.0, max(0.0, score))
        
        # Default based on text content analysis
        positive_indicators = len(re.findall(r'(?:verified|confirmed|accurate|reliable)', text, re.IGNORECASE))
        negative_indicators = len(re.findall(r'(?:unverified|questionable|unreliable|uncertain)', text, re.IGNORECASE))
        
        base_score = 0.7
        adjustment = (positive_indicators - negative_indicators) * 0.05
        return min(1.0, max(0.3, base_score + adjustment))
        
    except:
        return 0.6  # Default medium confidence

def validate_and_update_sources(sources: List[Dict], fact_check_output: str) -> List[Dict]:
    """Update sources with validation information"""
    validated_sources = []
    
    for source in sources:
        # Check if source was mentioned in fact check
        source_name = source.get('url', '').lower()
        validation_status = "pending"
        
        if source_name in fact_check_output.lower():
            if any(term in fact_check_output.lower() for term in ['verified', 'confirmed', 'reliable']):
                validation_status = "verified"
            elif any(term in fact_check_output.lower() for term in ['questionable', 'unverified']):
                validation_status = "questionable"
        
        validated_source = {
            **source,
            "validation_status": validation_status,
            "last_checked": datetime.now().isoformat()
        }
        validated_sources.append(validated_source)
    
    return validated_sources

def extract_charts_from_output(output: str) -> List[Dict]:
    """Extract chart information from visualizer output"""
    charts = []
    
    # Look for base64 chart data
    base64_pattern = r'Base64:\s*([A-Za-z0-9+/=]+)'
    matches = re.findall(base64_pattern, output)
    
    # Look for chart descriptions
    chart_sections = re.split(r'### Chart \d+:', output)
    
    for i, match in enumerate(matches):
        chart_info = {
            "base64_data": match,
            "title": f"Chart {i+1}",
            "description": "",
            "chart_type": "unknown"
        }
        
        # Try to extract title and description from corresponding section
        if i+1 < len(chart_sections):
            section = chart_sections[i+1]
            title_match = re.search(r'^([^\n]+)', section.strip())
            if title_match:
                chart_info["title"] = title_match.group(1).strip()
            
            purpose_match = re.search(r'\*\*Purpose\*\*:\s*([^\n]+)', section)
            if purpose_match:
                chart_info["description"] = purpose_match.group(1).strip()
            
            # Detect chart type from JSON in output
            if 'bar' in section.lower():
                chart_info["chart_type"] = "bar"
            elif 'pie' in section.lower():
                chart_info["chart_type"] = "pie"
            elif 'line' in section.lower():
                chart_info["chart_type"] = "line"
        
        charts.append(chart_info)
    
    return charts

def extract_executive_summary(text: str) -> str:
    """Extract executive summary from report"""
    try:
        # Look for executive summary section
        summary_pattern = r'##?\s*Executive\s+Summary\s*\n(.*?)(?=\n##|\n#|$)'
        match = re.search(summary_pattern, text, re.IGNORECASE | re.DOTALL)
        
        if match:
            summary = match.group(1).strip()
            # Clean up formatting
            summary = re.sub(r'\n+', ' ', summary)
            summary = re.sub(r'\s+', ' ', summary)
            return summary[:500] + "..." if len(summary) > 500 else summary
        
        # Fallback: extract first paragraph
        paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
        if paragraphs:
            return paragraphs[0][:300] + "..." if len(paragraphs[0]) > 300 else paragraphs[0]
        
        return "Executive summary extraction pending"
    except:
        return "Summary not available"

def add_report_metadata(report: str, state: EnhancedAgentState) -> str:
    """Add metadata and quality indicators to the report"""
    quality_metrics = state.get("research_quality", {})
    confidence = state.get("confidence", 0.5)
    
    metadata_section = f"""

---

## Research Quality Metrics
- **Overall Confidence Score**: {confidence:.2f}/1.00
- **Sources Analyzed**: {quality_metrics.get('sources_found', 0)}
- **Statistics Extracted**: {quality_metrics.get('statistics_extracted', 0)}
- **Charts Generated**: {quality_metrics.get('charts_created', 0)}
- **Analysis Depth**: {quality_metrics.get('analysis_depth', 'standard')}
- **Research Date**: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}

## Quality Assessment
{get_quality_assessment_text(quality_metrics, confidence)}
"""
    
    # Insert metadata before any existing appendix or at the end
    if "## Appendix" in report:
        return report.replace("## Appendix", metadata_section + "\n## Appendix")
    else:
        return report + metadata_section

def get_quality_assessment_text(quality_metrics: Dict, confidence: float) -> str:
    """Generate quality assessment text"""
    if confidence >= 0.8:
        return "**HIGH QUALITY**: Research meets professional standards with verified sources and comprehensive analysis."
    elif confidence >= 0.6:
        return "**MEDIUM QUALITY**: Solid research foundation with room for additional source verification."
    else:
        return "**DEVELOPING**: Research provides initial insights but may require additional validation and sources."

def create_fallback_report(state: EnhancedAgentState, error: str) -> str:
    """Create a fallback report when writer fails"""
    query = state["messages"][-1].content if state.get("messages") else "Unknown topic"
    
    return f"""# Research Report: {query}

## System Status Notice
This report was generated using fallback procedures due to: {error}

## Available Research Data
{state.get('stage_outputs', {}).get('researcher', 'No research data available')}

## Analysis Summary  
{state.get('stage_outputs', {}).get('analyst', 'No analysis available')}

## Data Validation
{state.get('stage_outputs', {}).get('fact_checker', 'No fact checking performed')}

## Recommendations
- System requires technical review
- Manual research recommended for critical decisions
- Contact technical support for system restoration

## Quality Metrics
- Confidence Score: {state.get('confidence', 0.0):.2f}
- Sources Found: {len(state.get('sources', []))}
- System Status: Degraded

---
*Report generated in fallback mode - {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}*
"""

# Create Enhanced Workflow
workflow = StateGraph(state_schema=EnhancedAgentState)

# Add nodes
workflow.add_node("researcher", researcher_node)
workflow.add_node("analyst", analyst_node)
workflow.add_node("fact_checker", fact_checker_node)
workflow.add_node("visualizer", visualizer_node)
workflow.add_node("writer", writer_node)

# Add edges (sequential workflow)
workflow.add_edge("researcher", "analyst")
workflow.add_edge("analyst", "fact_checker")
workflow.add_edge("fact_checker", "visualizer")
workflow.add_edge("visualizer", "writer")
workflow.add_edge("writer", END)

# Set entry point
workflow.set_entry_point("researcher")

# Compile the enhanced graph
enhanced_graph = workflow.compile()

print("✅ Enhanced workflow graph compiled successfully")