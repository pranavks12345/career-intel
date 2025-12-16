"""
Career Intel API Server
=======================
FastAPI backend with WebSocket streaming for real-time agent updates.

Run: uvicorn server:app --reload --port 8000
"""

import os
import sys
import json
import asyncio
from datetime import datetime
from typing import Optional, List, Dict
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.crew import CareerIntelCrew

ml_scorer = None
try:
    from ml.pipeline import InterviewScorer, StackedEnsemble, Calibrator, FeatureExtractor
    ml_scorer = InterviewScorer()
    model_path = Path(__file__).parent.parent / "ml" / "models" / "scorer.pkl"
    if model_path.exists():
        ml_scorer.load()
        print("✅ ML scorer loaded successfully")
except Exception as e:
    print(f"ML scorer not available: {e}")


class PrepareRequest(BaseModel):
    company: str
    role: str
    background: str = ""


class InterviewRequest(BaseModel):
    company: str
    role: str
    question_type: str = "behavioral"
    difficulty: str = "medium"
    count: int = 5


class ScoreRequest(BaseModel):
    answer: str
    question: str = ""


class ContentRequest(BaseModel):
    content_type: str
    company: str = ""
    role: str = ""
    background: str = ""


class NegotiateRequest(BaseModel):
    company: str
    role: str
    location: str = ""
    experience: str = ""
    current_offer: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting Career Intel API...")
    yield
    print("👋 Shutting down...")


app = FastAPI(title="Career Intel API", version="2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

active_connections: List[WebSocket] = []


@app.get("/")
async def root():
    return {
        "name": "Career Intel API",
        "version": "2.0",
        "features": ["agentic_ai", "ml_scoring", "streaming"],
        "ml_available": ml_scorer is not None and ml_scorer.trained
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/api/prepare")
async def prepare(req: PrepareRequest):
    crew = CareerIntelCrew(ml_scorer)
    
    result = await crew.run(
        f"Prepare me for a {req.role} interview at {req.company}",
        {"company": req.company, "role": req.role, "background": req.background}
    )
    
    return {"success": True, "response": result["response"], "tasks": result.get("task_count", 0)}


@app.post("/api/questions")
async def generate_questions(req: InterviewRequest):
    crew = CareerIntelCrew(ml_scorer)
    
    result = await crew.run(
        f"Generate {req.count} {req.difficulty} {req.question_type} interview questions for {req.role} at {req.company}",
        {
            "company": req.company,
            "role": req.role,
            "question_type": req.question_type,
            "difficulty": req.difficulty,
            "count": req.count
        }
    )
    
    return {"success": True, "response": result["response"]}


@app.post("/api/score")
async def score_answer(req: ScoreRequest):
    if ml_scorer and ml_scorer.trained:
        result = ml_scorer.score(req.answer)
        return {"success": True, "ml_score": True, **result}
    
    crew = CareerIntelCrew()
    result = await crew.run(
        f"Score this interview answer and provide feedback",
        {"answer": req.answer, "question": req.question}
    )
    
    return {"success": True, "ml_score": False, "response": result["response"]}


@app.post("/api/coach")
async def coach_answer(req: ScoreRequest):
    crew = CareerIntelCrew(ml_scorer)
    
    context = {"answer": req.answer, "question": req.question}
    
    if ml_scorer and ml_scorer.trained:
        score_result = ml_scorer.score(req.answer)
        context["score"] = score_result["score"]
        context["feedback"] = score_result["feedback"]
    
    result = await crew.run(
        "Coach me on this interview answer. Provide specific improvements.",
        context
    )
    
    return {
        "success": True,
        "response": result["response"],
        "score": context.get("score"),
        "ml_feedback": context.get("feedback")
    }


@app.post("/api/content")
async def generate_content(req: ContentRequest):
    crew = CareerIntelCrew()
    
    result = await crew.run(
        f"Generate a {req.content_type} for {req.role} at {req.company}",
        {
            "content_type": req.content_type,
            "company": req.company,
            "role": req.role,
            "background": req.background
        }
    )
    
    return {"success": True, "response": result["response"]}


@app.post("/api/negotiate")
async def negotiate(req: NegotiateRequest):
    crew = CareerIntelCrew()
    
    result = await crew.run(
        f"Help me negotiate salary for {req.role} at {req.company}",
        {
            "company": req.company,
            "role": req.role,
            "location": req.location,
            "experience": req.experience,
            "current_offer": req.current_offer
        }
    )
    
    return {"success": True, "response": result["response"]}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.append(websocket)
    
    try:
        while True:
            data = await websocket.receive_json()
            
            action = data.get("action")
            context = data.get("context", {})
            
            async def send_update(msg):
                await websocket.send_json({"type": "update", **msg})
            
            crew = CareerIntelCrew(ml_scorer)
            
            if action == "prepare":
                result = await crew.run(
                    f"Prepare me for a {context.get('role')} interview at {context.get('company')}",
                    context,
                    on_update=lambda m: asyncio.create_task(send_update(m))
                )
                await websocket.send_json({"type": "complete", "result": result})
            
            elif action == "interview":
                result = await crew.run(
                    f"Generate interview questions for {context.get('role')} at {context.get('company')}",
                    context,
                    on_update=lambda m: asyncio.create_task(send_update(m))
                )
                await websocket.send_json({"type": "complete", "result": result})
            
            elif action == "score":
                if ml_scorer and ml_scorer.trained:
                    result = ml_scorer.score(context.get("answer", ""))
                    await websocket.send_json({"type": "complete", "result": result})
                else:
                    await websocket.send_json({"type": "error", "message": "ML scorer not available"})
            
            elif action == "full_session":
                await run_full_session(websocket, context, crew)
            
            else:
                await websocket.send_json({"type": "error", "message": f"Unknown action: {action}"})
    
    except WebSocketDisconnect:
        active_connections.remove(websocket)
    except Exception as e:
        await websocket.send_json({"type": "error", "message": str(e)})


async def run_full_session(ws: WebSocket, context: Dict, crew: CareerIntelCrew):
    """Run a full interview preparation session with streaming updates."""
    company = context.get("company", "")
    role = context.get("role", "")
    
    await ws.send_json({"type": "phase", "phase": "research", "message": f"Researching {company}..."})
    
    research = await crew.run(
        f"Research {company}'s interview process for {role}",
        context,
        on_update=lambda m: asyncio.create_task(ws.send_json({"type": "update", **m}))
    )
    await ws.send_json({"type": "research_complete", "data": research})
    
    await ws.send_json({"type": "phase", "phase": "questions", "message": "Generating practice questions..."})
    
    questions = await crew.run(
        f"Generate 5 behavioral and 3 technical questions for {role} at {company}",
        context
    )
    await ws.send_json({"type": "questions_complete", "data": questions})
    
    await ws.send_json({"type": "phase", "phase": "ready", "message": "Ready for practice!"})
    
    await ws.send_json({
        "type": "session_complete",
        "research": research,
        "questions": questions
    })


interview_sessions = {}


@app.post("/api/interview/start")
async def start_interview(req: InterviewRequest):
    import uuid
    session_id = str(uuid.uuid4())[:8]
    
    crew = CareerIntelCrew(ml_scorer)
    
    result = await crew.run(
        f"Generate the first {req.question_type} interview question for {req.role} at {req.company}. Medium difficulty.",
        {"company": req.company, "role": req.role, "question_type": req.question_type}
    )
    
    question = result["response"].split("\n")[0] if result["response"] else "Tell me about yourself."
    
    interview_sessions[session_id] = {
        "company": req.company,
        "role": req.role,
        "type": req.question_type,
        "questions": [question],
        "answers": [],
        "scores": [],
        "current": 0,
        "total": req.count
    }
    
    return {
        "success": True,
        "session_id": session_id,
        "question": question,
        "question_num": 1,
        "total": req.count
    }


@app.post("/api/interview/{session_id}/answer")
async def submit_interview_answer(session_id: str, req: ScoreRequest):
    if session_id not in interview_sessions:
        raise HTTPException(404, "Session not found")
    
    session = interview_sessions[session_id]
    session["answers"].append(req.answer)
    
    score_result = None
    if ml_scorer and ml_scorer.trained:
        score_result = ml_scorer.score(req.answer)
        session["scores"].append(score_result["score"])
    else:
        session["scores"].append(5.0)
    
    crew = CareerIntelCrew(ml_scorer)
    coaching = await crew.run(
        "Provide brief coaching on this answer",
        {"answer": req.answer, "question": session["questions"][-1], "score": score_result["score"] if score_result else None}
    )
    
    session["current"] += 1
    
    if session["current"] >= session["total"]:
        avg_score = sum(session["scores"]) / len(session["scores"])
        
        del interview_sessions[session_id]
        
        return {
            "success": True,
            "complete": True,
            "score": score_result,
            "coaching": coaching["response"],
            "summary": {
                "questions": session["total"],
                "average_score": round(avg_score, 1),
                "scores": session["scores"]
            }
        }
    
    next_q_result = await crew.run(
        f"Generate the next {session['type']} question for {session['role']} at {session['company']}. Don't repeat previous questions.",
        {"company": session["company"], "role": session["role"], "previous": session["questions"]}
    )
    
    next_question = next_q_result["response"].split("\n")[0]
    session["questions"].append(next_question)
    
    return {
        "success": True,
        "complete": False,
        "score": score_result,
        "coaching": coaching["response"],
        "next_question": next_question,
        "question_num": session["current"] + 1,
        "total": session["total"]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
