"""
Agentic AI System for Career Intelligence
==========================================
Real agentic AI with:
- Planner: Decomposes requests into tasks
- Executor: Runs tasks in parallel/sequence
- Specialists: Research, Coach, Scorer, Content, Negotiation
- Critic: Quality gate with rejection/retry
- Synthesizer: Combines outputs
- Memory: Short-term and long-term
"""

import os
import json
import asyncio
import hashlib
from datetime import datetime
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
import re

import anthropic

client = anthropic.Anthropic()
DEFAULT_MODEL = "claude-sonnet-4-20250514"
FAST_MODEL = "claude-3-haiku-20240307"


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"


@dataclass
class Task:
    id: str
    type: str
    description: str
    dependencies: List[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    agent: str = ""
    retries: int = 0
    max_retries: int = 2


@dataclass
class AgentResult:
    success: bool
    content: Any
    confidence: float = 0.8
    sources: List[str] = field(default_factory=list)
    reasoning: str = ""


@dataclass 
class Memory:
    short_term: List[Dict] = field(default_factory=list)
    long_term: Dict[str, Any] = field(default_factory=dict)
    
    def add(self, key: str, value: Any, permanent: bool = False):
        self.short_term.append({"key": key, "value": value, "ts": datetime.now().isoformat()})
        if permanent:
            self.long_term[key] = value
    
    def get(self, key: str) -> Any:
        if key in self.long_term:
            return self.long_term[key]
        for item in reversed(self.short_term):
            if item["key"] == key:
                return item["value"]
        return None
    
    def context(self, limit: int = 10) -> str:
        recent = self.short_term[-limit:]
        return "\n".join([f"- {r['key']}: {str(r['value'])[:200]}" for r in recent])


class Tool:
    """Base class for agent tools."""
    name: str = ""
    description: str = ""
    
    async def run(self, **kwargs) -> Any:
        raise NotImplementedError


class WebSearchTool(Tool):
    name = "web_search"
    description = "Search the web for information"
    
    async def run(self, query: str) -> Dict:
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=5))
                return {"success": True, "results": results}
        except:
            return {"success": False, "results": []}


class CompanyResearchTool(Tool):
    name = "company_research"
    description = "Research a company's interview process"
    
    async def run(self, company: str) -> Dict:
        prompt = f"""Research {company}'s interview process. Provide:
1. Interview stages/rounds
2. Common question types
3. Company culture/values
4. Tips from past candidates

Be specific and practical."""

        response = client.messages.create(
            model=FAST_MODEL,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"company": company, "research": response.content[0].text}


class QuestionGeneratorTool(Tool):
    name = "generate_questions"
    description = "Generate tailored interview questions"
    
    async def run(self, role: str, company: str, question_type: str, difficulty: str, count: int = 5) -> Dict:
        prompt = f"""Generate {count} {difficulty} {question_type} interview questions for {role} at {company}.

For behavioral questions, make them STAR-format friendly.
For technical questions, make them role-appropriate.

Return as a numbered list with brief notes on what each tests."""

        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"questions": response.content[0].text, "type": question_type, "difficulty": difficulty}


class AnswerCoachTool(Tool):
    name = "coach_answer"
    description = "Provide coaching on an interview answer"
    
    async def run(self, question: str, answer: str, score: float = None) -> Dict:
        score_context = f"Current score: {score}/10\n" if score else ""
        
        prompt = f"""As an expert interview coach, analyze this answer:

Question: {question}
Answer: {answer}
{score_context}

Provide:
1. What's working well (2-3 points)
2. Specific improvements needed (2-3 points)
3. Example of how to rephrase a weak part
4. One power tip for this question type"""

        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"coaching": response.content[0].text}


class SalaryResearchTool(Tool):
    name = "salary_research"
    description = "Research salary data for negotiation"
    
    async def run(self, role: str, company: str, location: str, experience: str) -> Dict:
        prompt = f"""Provide salary research for:
Role: {role}
Company: {company}
Location: {location}
Experience: {experience}

Include:
1. Typical salary range (base)
2. Equity/bonus expectations
3. Total compensation estimate
4. Negotiation leverage points
5. Counter-offer strategies"""

        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"salary_data": response.content[0].text}


class ContentGeneratorTool(Tool):
    name = "generate_content"
    description = "Generate career documents"
    
    async def run(self, content_type: str, context: Dict) -> Dict:
        prompts = {
            "cover_letter": f"""Write a compelling cover letter for {context.get('role')} at {context.get('company')}.
Background: {context.get('background', 'Not provided')}
Make it specific, professional, and highlight relevant achievements.""",
            
            "resume_bullets": f"""Generate 5-7 strong resume bullet points for {context.get('role')}.
Use STAR format with quantified achievements. Start with strong action verbs.""",
            
            "linkedin": f"""Write a LinkedIn summary for someone targeting {context.get('role')} roles.
Make it engaging, professional, and keyword-optimized. 150-200 words.""",
            
            "thank_you": f"""Write a thank you email after interviewing at {context.get('company')} for {context.get('role')}.
Reference specific conversation points. Be genuine and memorable."""
        }
        
        prompt = prompts.get(content_type, prompts["cover_letter"])
        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"content": response.content[0].text, "type": content_type}


TOOLS = {
    "web_search": WebSearchTool(),
    "company_research": CompanyResearchTool(),
    "generate_questions": QuestionGeneratorTool(),
    "coach_answer": AnswerCoachTool(),
    "salary_research": SalaryResearchTool(),
    "generate_content": ContentGeneratorTool(),
}


class Agent(ABC):
    """Base agent class."""
    name: str = "BaseAgent"
    description: str = ""
    tools: List[str] = []
    
    def __init__(self, memory: Memory):
        self.memory = memory
    
    @abstractmethod
    async def run(self, task: Task, context: Dict) -> AgentResult:
        pass
    
    async def use_tool(self, tool_name: str, **kwargs) -> Any:
        if tool_name in TOOLS:
            return await TOOLS[tool_name].run(**kwargs)
        return None


class ResearchAgent(Agent):
    name = "ResearchAgent"
    description = "Researches companies, roles, and interview processes"
    tools = ["web_search", "company_research"]
    
    async def run(self, task: Task, context: Dict) -> AgentResult:
        company = context.get("company", "")
        role = context.get("role", "")
        
        research = await self.use_tool("company_research", company=company)
        
        self.memory.add(f"research_{company}", research)
        
        return AgentResult(
            success=True,
            content=research,
            confidence=0.85,
            sources=["company_research"],
            reasoning=f"Researched {company} interview process for {role}"
        )


class CoachAgent(Agent):
    name = "CoachAgent"
    description = "Provides interview coaching and question generation"
    tools = ["generate_questions", "coach_answer"]
    
    async def run(self, task: Task, context: Dict) -> AgentResult:
        task_type = task.type
        
        if task_type == "generate_questions":
            result = await self.use_tool(
                "generate_questions",
                role=context.get("role", "Software Engineer"),
                company=context.get("company", "Tech Company"),
                question_type=context.get("question_type", "behavioral"),
                difficulty=context.get("difficulty", "medium"),
                count=context.get("count", 5)
            )
            return AgentResult(success=True, content=result, confidence=0.9)
        
        elif task_type == "coach_answer":
            result = await self.use_tool(
                "coach_answer",
                question=context.get("question", ""),
                answer=context.get("answer", ""),
                score=context.get("score")
            )
            return AgentResult(success=True, content=result, confidence=0.85)
        
        return AgentResult(success=False, content=None, reasoning="Unknown task type")


class ScoringAgent(Agent):
    name = "ScoringAgent"
    description = "Scores interview answers using ML"
    tools = []
    
    def __init__(self, memory: Memory, ml_scorer=None):
        super().__init__(memory)
        self.ml_scorer = ml_scorer
    
    async def run(self, task: Task, context: Dict) -> AgentResult:
        answer = context.get("answer", "")
        
        if self.ml_scorer:
            try:
                result = self.ml_scorer.score(answer)
                return AgentResult(
                    success=True,
                    content=result,
                    confidence=0.9,
                    reasoning="ML-based scoring with SHAP explanation"
                )
            except Exception as e:
                pass
        
        prompt = f"""Score this interview answer (1-10):

Answer: {answer}

Evaluate: STAR structure, specificity, confidence, relevance.
Return JSON: {{"score": X, "strengths": [...], "improvements": [...], "tips": [...]}}"""

        response = client.messages.create(
            model=FAST_MODEL,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )
        
        try:
            match = re.search(r'\{.*\}', response.content[0].text, re.DOTALL)
            if match:
                result = json.loads(match.group())
                return AgentResult(success=True, content=result, confidence=0.75)
        except:
            pass
        
        return AgentResult(success=True, content={"score": 5, "feedback": response.content[0].text}, confidence=0.6)


class ContentAgent(Agent):
    name = "ContentAgent"
    description = "Generates career documents"
    tools = ["generate_content"]
    
    async def run(self, task: Task, context: Dict) -> AgentResult:
        result = await self.use_tool(
            "generate_content",
            content_type=context.get("content_type", "cover_letter"),
            context=context
        )
        return AgentResult(success=True, content=result, confidence=0.85)


class NegotiationAgent(Agent):
    name = "NegotiationAgent"
    description = "Helps with salary negotiation"
    tools = ["salary_research"]
    
    async def run(self, task: Task, context: Dict) -> AgentResult:
        result = await self.use_tool(
            "salary_research",
            role=context.get("role", ""),
            company=context.get("company", ""),
            location=context.get("location", ""),
            experience=context.get("experience", "")
        )
        return AgentResult(success=True, content=result, confidence=0.8)


class Planner:
    """Decomposes requests into executable task graphs."""
    
    async def plan(self, request: str, context: Dict) -> List[Task]:
        prompt = f"""Decompose this request into tasks:

Request: {request}
Context: {json.dumps(context)}

Available agents:
- ResearchAgent: Company/role research
- CoachAgent: Questions and coaching
- ScoringAgent: Score answers
- ContentAgent: Generate documents
- NegotiationAgent: Salary help

Return JSON array of tasks:
[{{"id": "t1", "type": "research|generate_questions|coach_answer|score|content|negotiate", "description": "...", "dependencies": [], "agent": "AgentName"}}]

Create 2-5 tasks. Use dependencies for ordering (task waits for dependencies to complete)."""

        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        
        try:
            match = re.search(r'\[.*\]', response.content[0].text, re.DOTALL)
            if match:
                tasks_data = json.loads(match.group())
                return [Task(
                    id=t["id"],
                    type=t["type"],
                    description=t["description"],
                    dependencies=t.get("dependencies", []),
                    agent=t.get("agent", "")
                ) for t in tasks_data]
        except:
            pass
        
        return [Task(id="t1", type="research", description=request, agent="ResearchAgent")]


class Critic:
    """Quality gate that reviews agent outputs."""
    
    async def review(self, task: Task, result: AgentResult, context: Dict) -> tuple[bool, str]:
        if result.confidence >= 0.85:
            return True, "High confidence result"
        
        prompt = f"""Review this agent output for quality:

Task: {task.description}
Result: {json.dumps(result.content) if isinstance(result.content, dict) else str(result.content)[:1000]}
Confidence: {result.confidence}

Criteria:
1. Is it complete and addresses the task?
2. Is it specific (not generic)?
3. Is it accurate (no hallucinations)?
4. Is it useful?

Return JSON: {{"approved": true/false, "reason": "...", "suggestions": "..."}}"""

        response = client.messages.create(
            model=FAST_MODEL,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )
        
        try:
            match = re.search(r'\{.*\}', response.content[0].text, re.DOTALL)
            if match:
                review = json.loads(match.group())
                return review.get("approved", True), review.get("reason", "")
        except:
            pass
        
        return True, "Default approval"


class Synthesizer:
    """Combines outputs from multiple agents into final response."""
    
    async def synthesize(self, request: str, task_results: Dict[str, AgentResult], context: Dict) -> Dict:
        results_text = "\n\n".join([
            f"=== {tid} ===\n{json.dumps(r.content) if isinstance(r.content, dict) else str(r.content)[:500]}"
            for tid, r in task_results.items()
        ])
        
        prompt = f"""Synthesize these agent outputs into a cohesive response:

Original Request: {request}

Agent Outputs:
{results_text}

Create a unified, well-structured response that:
1. Addresses the original request
2. Integrates insights from all agents
3. Is actionable and specific
4. Highlights key points

Format with clear sections and bullet points where appropriate."""

        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )
        
        return {
            "response": response.content[0].text,
            "sources": list(task_results.keys()),
            "task_count": len(task_results)
        }


class Executor:
    """Executes task graphs with parallel/sequential handling."""
    
    def __init__(self, memory: Memory, ml_scorer=None):
        self.memory = memory
        self.agents = {
            "ResearchAgent": ResearchAgent(memory),
            "CoachAgent": CoachAgent(memory),
            "ScoringAgent": ScoringAgent(memory, ml_scorer),
            "ContentAgent": ContentAgent(memory),
            "NegotiationAgent": NegotiationAgent(memory),
        }
        self.critic = Critic()
    
    async def execute(self, tasks: List[Task], context: Dict, on_update: Callable = None) -> Dict[str, AgentResult]:
        results = {}
        completed = set()
        
        while len(completed) < len(tasks):
            ready = [t for t in tasks if t.status == TaskStatus.PENDING 
                    and all(d in completed for d in t.dependencies)]
            
            if not ready:
                pending = [t for t in tasks if t.status == TaskStatus.PENDING]
                if pending:
                    for t in pending:
                        t.status = TaskStatus.FAILED
                        completed.add(t.id)
                break
            
            batch_results = await asyncio.gather(*[
                self._execute_task(t, context, results, on_update) for t in ready
            ])
            
            for task, result in zip(ready, batch_results):
                results[task.id] = result
                completed.add(task.id)
        
        return results
    
    async def _execute_task(self, task: Task, context: Dict, prior_results: Dict, on_update: Callable) -> AgentResult:
        task.status = TaskStatus.RUNNING
        
        if on_update:
            on_update({"type": "task_start", "task": task.id, "agent": task.agent})
        
        agent = self.agents.get(task.agent)
        if not agent:
            for name, a in self.agents.items():
                if task.type in name.lower() or name.lower() in task.type:
                    agent = a
                    break
        
        if not agent:
            agent = self.agents["ResearchAgent"]
        
        task_context = {**context}
        for dep_id in task.dependencies:
            if dep_id in prior_results:
                task_context[f"dep_{dep_id}"] = prior_results[dep_id].content
        
        result = await agent.run(task, task_context)
        
        approved, reason = await self.critic.review(task, result, context)
        
        if not approved and task.retries < task.max_retries:
            task.retries += 1
            task.status = TaskStatus.PENDING
            if on_update:
                on_update({"type": "task_retry", "task": task.id, "reason": reason})
            return await self._execute_task(task, context, prior_results, on_update)
        
        task.status = TaskStatus.COMPLETED if approved else TaskStatus.REJECTED
        
        if on_update:
            on_update({"type": "task_complete", "task": task.id, "success": approved})
        
        return result


class CareerIntelCrew:
    """Main orchestrator for the agentic system."""
    
    def __init__(self, ml_scorer=None):
        self.memory = Memory()
        self.planner = Planner()
        self.executor = Executor(self.memory, ml_scorer)
        self.synthesizer = Synthesizer()
    
    async def run(self, request: str, context: Dict = None, on_update: Callable = None) -> Dict:
        context = context or {}
        
        if on_update:
            on_update({"type": "planning", "request": request})
        
        tasks = await self.planner.plan(request, context)
        
        if on_update:
            on_update({"type": "planned", "tasks": [{"id": t.id, "type": t.type, "agent": t.agent} for t in tasks]})
        
        results = await self.executor.execute(tasks, context, on_update)
        
        if on_update:
            on_update({"type": "synthesizing"})
        
        final = await self.synthesizer.synthesize(request, results, context)
        
        self.memory.add(f"request_{hashlib.md5(request.encode()).hexdigest()[:8]}", {
            "request": request,
            "tasks": len(tasks),
            "response_preview": final["response"][:200]
        })
        
        return final


async def demo():
    """Demo the agentic system."""
    crew = CareerIntelCrew()
    
    def update(msg):
        print(f"  [{msg['type']}] {json.dumps({k: v for k, v in msg.items() if k != 'type'})[:100]}")
    
    print("=" * 60)
    print("AGENTIC AI DEMO")
    print("=" * 60)
    
    result = await crew.run(
        "Prepare me for a Senior Software Engineer interview at Google",
        {"role": "Senior Software Engineer", "company": "Google"},
        on_update=update
    )
    
    print("\n" + "=" * 60)
    print("FINAL RESPONSE")
    print("=" * 60)
    print(result["response"][:2000])


if __name__ == "__main__":
    asyncio.run(demo())
