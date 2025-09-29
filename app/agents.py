# Enhanced agents.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, SystemMessagePromptTemplate
from langchain_core.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun
from .config import GOOGLE_API_KEY
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import io
import base64
import json
import re
from datetime import datetime, timedelta
import requests
from typing import Dict, List, Any

# Set professional styling for charts
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    google_api_key=GOOGLE_API_KEY, 
    temperature=0.3,  # Lower for more consistent research
    max_output_tokens=4000
)

# Enhanced Search Tool with Multiple Sources
def create_enhanced_search_tool():
    try:
        search = DuckDuckGoSearchRun()
        
        @tool
        def enhanced_search(query: str) -> str:
            """Enhanced search with multiple queries and source validation"""
            try:
                # Primary search
                primary_results = search.run(query)
                
                # Complementary searches
                related_queries = [
                    f"{query} statistics 2024 2025",
                    f"{query} research report analysis",
                    f"{query} market trends industry"
                ]
                
                all_results = [primary_results]
                for related_query in related_queries[:2]:  # Limit to avoid rate limits
                    try:
                        result = search.run(related_query)
                        all_results.append(result)
                    except:
                        continue
                
                # Combine and format results
                combined_results = "\n\n--- COMPREHENSIVE SEARCH RESULTS ---\n"
                for i, result in enumerate(all_results):
                    combined_results += f"\nSearch {i+1} Results:\n{result}\n"
                
                return combined_results
            except Exception as e:
                return f"Search error: {str(e)}"
        
        return enhanced_search
    except Exception as e:
        print(f"❌ Search tool creation failed: {e}")
        return create_mock_search_tool()

def create_mock_search_tool():
    @tool
    def mock_enhanced_search(query: str) -> str:
        """Professional mock search with realistic data structure"""
        current_date = datetime.now().strftime("%Y-%m-%d")
        mock_data = {
            "AI impact": {
                "statistics": "AI market: $184B (2024) → $826B (2030), Job displacement: 85M jobs at risk, 97M new roles created",
                "trends": "Automation affecting 45% of work activities by 2030, Reskilling need: 1B workers",
                "sources": ["World Economic Forum 2025", "McKinsey Global Institute", "Gartner Research"]
            },
            "layoffs": {
                "statistics": "Tech layoffs 2024: 150,000+ positions, 68% cite economic uncertainty, 45% overhiring correction",
                "trends": "Peak in Q1 2024, stabilizing in Q3-Q4, Selective hiring resuming in critical areas",
                "sources": ["TechCrunch Layoff Tracker", "Challenger, Gray & Christmas", "Bureau of Labor Statistics"]
            },
            "market analysis": {
                "statistics": "Global market volatility: 15% avg. correction, Recovery timeline: 12-18 months projected",
                "trends": "Digital transformation budget increases: 25% YoY, Cloud adoption: 78% enterprise penetration",
                "sources": ["Deloitte Tech Trends", "IDC Market Research", "PwC Global CEO Survey"]
            }
        }
        
        # Match query to relevant mock data
        query_lower = query.lower()
        relevant_data = {}
        for key, data in mock_data.items():
            if any(term in query_lower for term in key.split()):
                relevant_data[key] = data
        
        if not relevant_data:
            relevant_data = mock_data  # Return all if no match
        
        # Format professional response
        response = f"=== SEARCH RESULTS ({current_date}) ===\n\n"
        for category, data in relevant_data.items():
            response += f"**{category.upper()}**\n"
            response += f"Key Statistics: {data['statistics']}\n"
            response += f"Trends: {data['trends']}\n"
            response += f"Sources: {', '.join(data['sources'])}\n\n"
        
        return response
    
    return mock_enhanced_search

# Enhanced Chart Generator with Professional Styling
@tool
def professional_chart_generator(chart_config: str) -> str:
    """Generate professional charts from JSON configuration"""
    try:
        config = json.loads(chart_config)
        chart_type = config.get('type', 'bar')
        data = config.get('data', {})
        title = config.get('title', 'Chart')
        subtitle = config.get('subtitle', '')
        
        # Set professional style
        plt.style.use('default')
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Color palette
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#4CAF50', '#FF9800', '#9C27B0']
        
        if chart_type == "bar":
            x_data = data.get('categories', [])
            y_data = data.get('values', [])
            
            if x_data and y_data:
                bars = ax.bar(x_data, y_data, color=colors[:len(x_data)], alpha=0.8, edgecolor='white', linewidth=1.5)
                ax.set_ylabel(config.get('y_label', 'Value'), fontsize=12, fontweight='bold')
                ax.set_xlabel(config.get('x_label', 'Category'), fontsize=12, fontweight='bold')
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + max(y_data)*0.01,
                           f'{height}', ha='center', va='bottom', fontweight='bold')
                
                plt.xticks(rotation=45, ha='right')
            
        elif chart_type == "pie":
            values = data.get('values', [])
            labels = data.get('labels', [])
            
            if values and labels:
                wedges, texts, autotexts = ax.pie(values, labels=labels, autopct='%1.1f%%',
                                                 colors=colors[:len(values)], startangle=90,
                                                 wedgeprops={'edgecolor': 'white', 'linewidth': 2})
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontweight('bold')
        
        elif chart_type == "line":
            x_data = data.get('x', [])
            y_data = data.get('y', [])
            
            if x_data and y_data:
                ax.plot(x_data, y_data, marker='o', linewidth=3, markersize=8, 
                       color=colors[0], markerfacecolor=colors[1], markeredgecolor='white', markeredgewidth=2)
                ax.set_ylabel(config.get('y_label', 'Value'), fontsize=12, fontweight='bold')
                ax.set_xlabel(config.get('x_label', 'Time'), fontsize=12, fontweight='bold')
                ax.grid(True, alpha=0.3)
        
        elif chart_type == "multi_bar":
            categories = data.get('categories', [])
            series_data = data.get('series', [])
            
            if categories and series_data:
                x = np.arange(len(categories))
                width = 0.8 / len(series_data)
                
                for i, series in enumerate(series_data):
                    offset = (i - len(series_data)/2 + 0.5) * width
                    bars = ax.bar(x + offset, series['values'], width, 
                                 label=series['name'], color=colors[i], alpha=0.8)
                
                ax.set_xlabel(config.get('x_label', 'Category'), fontweight='bold')
                ax.set_ylabel(config.get('y_label', 'Value'), fontweight='bold')
                ax.set_xticks(x)
                ax.set_xticklabels(categories, rotation=45, ha='right')
                ax.legend(frameon=True, fancybox=True, shadow=True)
        
        # Professional styling
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        if subtitle:
            ax.text(0.5, 0.95, subtitle, transform=ax.transAxes, fontsize=10,
                   ha='center', style='italic')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#CCCCCC')
        ax.spines['bottom'].set_color('#CCCCCC')
        
        plt.tight_layout()
        
        # Save to base64
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        
        return f"Chart generated successfully. Base64: {image_base64}"
        
    except Exception as e:
        print(f"Chart generation error: {e}")
        return f"Error generating chart: {str(e)}"

# Source Validation Tool
@tool
def validate_sources(content: str) -> str:
    """Extract and validate source credibility from content"""
    try:
        # Extract potential sources
        source_patterns = [
            r'(?:https?://)?(?:www\.)?([a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}(?:/[^\s]*)?',
            r'([A-Z][a-z]+ [A-Z][a-z]+|[A-Z][A-Z]+)',  # Organization names
            r'(\d{4}|\b20\d{2}\b)'  # Years
        ]
        
        sources_found = []
        for pattern in source_patterns:
            matches = re.findall(pattern, content)
            sources_found.extend(matches)
        
        # Create source credibility assessment
        high_credibility = ['reuters', 'wsj', 'bloomberg', 'forbes', 'harvard', 'mit', 'stanford', 'mckinsey', 'deloitte', 'gartner']
        medium_credibility = ['techcrunch', 'venturebeat', 'wired', 'ars-technica']
        
        assessed_sources = []
        for source in sources_found[:10]:  # Limit to top 10
            if isinstance(source, tuple):
                source = source[0] if source[0] else source[1] if len(source) > 1 else str(source)
            
            credibility = "Low"
            if any(cred in str(source).lower() for cred in high_credibility):
                credibility = "High"
            elif any(cred in str(source).lower() for cred in medium_credibility):
                credibility = "Medium"
            
            assessed_sources.append({
                "source": str(source),
                "credibility": credibility
            })
        
        return json.dumps({
            "total_sources": len(assessed_sources),
            "sources": assessed_sources,
            "overall_credibility": "High" if len([s for s in assessed_sources if s["credibility"] == "High"]) >= 2 else "Medium"
        })
        
    except Exception as e:
        return json.dumps({"error": str(e), "sources": []})

# Initialize tools
search = create_enhanced_search_tool()

def create_enhanced_agent(llm, tools, system_prompt):
    """Create agent with enhanced error handling and retries"""
    try:
        system_prompt_template = PromptTemplate(
            template=system_prompt + "\n\nPrevious Context: {agent_history}",
            input_variables=["agent_history"],
        )
        system_message = SystemMessagePromptTemplate(prompt=system_prompt_template)
        prompt = ChatPromptTemplate.from_messages([
            system_message,
            MessagesPlaceholder(variable_name="messages"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        agent = create_tool_calling_agent(llm, tools, prompt)
        return AgentExecutor(
            agent=agent, 
            tools=tools, 
            verbose=True, 
            max_iterations=5,
            handle_parsing_errors=True,
            return_intermediate_steps=True
        )
    except Exception as e:
        print(f"Agent creation error: {e}")
        def fallback_agent(inputs):
            return {"output": f"Agent temporarily unavailable. Manual research required for: {inputs.get('messages', ['Unknown query'])[0] if inputs.get('messages') else 'Unknown query'}"}
        return fallback_agent

# Enhanced System Prompts
researcher_prompt = """
You are a SENIOR RESEARCH ANALYST with expertise in conducting comprehensive market research. Your role is to gather authoritative, current information using systematic research methodology.

RESEARCH PROTOCOL:
1. ALWAYS use the enhanced_search tool for current information
2. Conduct 2-3 targeted searches with different angles
3. Cross-reference information across multiple sources
4. Focus on quantitative data, statistics, and recent developments (2024-2025)

OUTPUT FORMAT:
## Research Summary: [Topic]

### Key Findings
• **Statistic 1**: [Specific data with source]
• **Statistic 2**: [Specific data with source]
• **Recent Development**: [2024-2025 news/changes]
• **Market Impact**: [Quantified impact if available]

### Source Quality Assessment
- Primary Sources: [List 3-5 authoritative sources]
- Data Recency: [Most recent data date]
- Geographic Scope: [Regional/Global coverage]

### Research Gaps
[Note any limitations or areas requiring additional investigation]

CRITICAL: Prioritize recent data, quantifiable metrics, and authoritative sources. Always cite specific sources for each major claim.
"""

analyst_prompt = """
You are a STRATEGIC BUSINESS ANALYST specializing in data interpretation and trend analysis. Transform research findings into actionable business intelligence.

ANALYSIS FRAMEWORK:
1. Identify 3-5 KEY TRENDS with supporting data
2. Conduct OPPORTUNITY-RISK assessment
3. Provide STRATEGIC IMPLICATIONS
4. Generate PREDICTIVE INSIGHTS

OUTPUT FORMAT:
## Strategic Analysis

### Trend Analysis
1. **Primary Trend**: [Trend name]
   - Data Support: [Specific statistics]
   - Timeline: [Expected duration/evolution]
   - Impact Scale: [Quantified where possible]

2. **Secondary Trend**: [Follow same format]
3. **Emerging Trend**: [Follow same format]

### Opportunity Matrix
**HIGH IMPACT OPPORTUNITIES**
• [Opportunity 1]: [Expected ROI/benefit]
• [Opportunity 2]: [Expected ROI/benefit]

**STRATEGIC RISKS**
• [Risk 1]: [Probability and impact assessment]
• [Risk 2]: [Probability and impact assessment]

### Market Dynamics
- Market Size: [Current and projected]
- Growth Rate: [YoY percentages]
- Key Players: [Market leaders and disruptors]
- Regulatory Factors: [Relevant policies/regulations]

CRITICAL: Support every insight with quantitative data from the research. Provide confidence intervals where appropriate.
"""

fact_checker_prompt = """
You are a SENIOR FACT-CHECKING ANALYST ensuring research integrity and accuracy. Your role is critical quality assurance.

VERIFICATION PROTOCOL:
1. Cross-reference each major claim against research data
2. Assess source credibility and recency
3. Identify potential biases or data gaps
4. Calculate overall confidence scores

Use the validate_sources tool to assess source credibility.

OUTPUT FORMAT:
## Fact-Check Report

### Claim Verification
**CLAIM 1**: [Quote specific claim]
- ✅ VERIFIED / ⚠️ PARTIAL / ❌ UNVERIFIED
- Source Quality: HIGH/MEDIUM/LOW
- Data Recency: [Date range]
- Confidence: 0.XX

**CLAIM 2**: [Continue for 5-8 major claims]

### Source Assessment
- Total Sources Analyzed: [Number]
- High-Credibility Sources: [Count and examples]
- Data Currency: [% of sources from 2024-2025]
- Geographic Coverage: [Regions represented]

### Quality Metrics
- **Overall Confidence Score**: 0.XX (Explanation)
- **Data Reliability**: HIGH/MEDIUM/LOW
- **Source Diversity**: [Assessment]

### Red Flags & Limitations
[List any concerns, contradictions, or data gaps]

CRITICAL: Be rigorous but fair. Flag any questionable claims while recognizing research limitations.
"""

visualizer_prompt = """
You are a DATA VISUALIZATION SPECIALIST creating impactful charts for executive presentations. Transform complex data into clear, professional visualizations.

VISUALIZATION CRITERIA:
1. Identify the most impactful data points from research/analysis
2. Select appropriate chart types for the message
3. Ensure professional styling suitable for C-level presentations

CHART SELECTION GUIDE:
- **Bar Charts**: Comparisons, rankings, categories
- **Line Charts**: Trends over time, growth patterns
- **Pie Charts**: Market share, composition (max 6 segments)
- **Multi-bar**: Multiple series comparisons

Use the professional_chart_generator tool with this JSON format:
```json
{
    "type": "bar",
    "title": "Professional Title",
    "subtitle": "Context or time period",
    "data": {
        "categories": ["Cat1", "Cat2"],
        "values": [45, 67]
    },
    "x_label": "X Axis Label",
    "y_label": "Y Axis Label"
}
```

OUTPUT FORMAT:
## Data Visualizations

### Chart 1: [Title]
**Purpose**: [What insight this shows]
**Data Source**: [From research]
[Call professional_chart_generator with proper JSON]

### Chart 2: [Title]  
**Purpose**: [What insight this shows]
**Data Source**: [From research]
[Call tool if good data available]

### Visualization Summary
- Charts Created: [Number]
- Key Insights Highlighted: [List]
- Executive Takeaways: [Main visual messages]

CRITICAL: Only create charts where you have actual numerical data from the research. Quality over quantity.
"""

writer_prompt = """
You are an EXECUTIVE REPORT WRITER creating C-level strategic briefings. Your reports inform critical business decisions and must be authoritative, concise, and actionable.

REPORT STRUCTURE:
# [Topic] Strategic Intelligence Report

## Executive Summary
[3-4 sentences capturing the most critical insights and implications]

## Situation Analysis
[Current market state with key statistics and context]

## Strategic Findings

### Finding 1: [Compelling Title]
[Description with supporting data, timeline, and business implications]
**Impact Assessment**: [Quantified where possible]
**Strategic Response**: [Recommended action]

### Finding 2: [Continue for 3-4 key findings]

### Finding 3: [Focus on most actionable insights]

## Market Intelligence
**Market Dynamics**
[Size, growth, key players with specific data points]

**Competitive Landscape**  
[Key players, market share, strategic moves]

**Technology Trends**
[Emerging technologies and adoption rates]

## Risk & Opportunity Matrix

**STRATEGIC OPPORTUNITIES**
• [Opportunity 1]: [Expected impact and timeline]
• [Opportunity 2]: [Expected impact and timeline]

**CRITICAL RISKS**
• [Risk 1]: [Probability and mitigation strategies]  
• [Risk 2]: [Probability and mitigation strategies]

## Strategic Recommendations

### Immediate Actions (0-6 months)
1. [Specific, actionable recommendation]
2. [Second recommendation]

### Medium-term Strategy (6-18 months)  
1. [Strategic initiative]
2. [Strategic initiative]

## Appendix
**Confidence Assessment**
- Overall Confidence: [X.XX/1.00]
- Source Quality: [HIGH/MEDIUM/LOW]
- Data Recency: [% from 2024-2025]

**Primary Sources**
[List 5-7 most authoritative sources with credibility assessment]

**Research Date**: [Current date]
**Next Review**: [Recommended update timeline]

WRITING STANDARDS:
- Executive tone: Authoritative but accessible
- Data-driven: Every claim supported by research
- Action-oriented: Clear recommendations
- Professional formatting: Consistent structure
- Length: Comprehensive but concise (2000-3000 words)

CRITICAL: This report will influence strategic decisions. Ensure accuracy, clarity, and actionable insights throughout.
"""

# Create enhanced agents
print("🔄 Creating enhanced multi-agent system...")
researcher = create_enhanced_agent(llm, [search, validate_sources], researcher_prompt)
analyst = create_enhanced_agent(llm, [validate_sources], analyst_prompt)
fact_checker = create_enhanced_agent(llm, [search, validate_sources], fact_checker_prompt)
visualizer = create_enhanced_agent(llm, [professional_chart_generator], visualizer_prompt)
writer = create_enhanced_agent(llm, [], writer_prompt)

print("✅ Enhanced multi-agent system ready")
print(f"Available tools: Search, Chart Generation, Source Validation")