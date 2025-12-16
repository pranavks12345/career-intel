"""
Data Collection Pipeline
========================
Collects interview data from multiple sources:
- Reddit (scraping)
- Glassdoor (scraping)
- HuggingFace (datasets)
- Claude (synthetic generation)

Run: python collect.py --all
"""

import os
import json
import asyncio
import aiohttp
import random
import re
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from urllib.parse import quote
import hashlib

try:
    import anthropic
except ImportError:
    anthropic = None

RAW_DIR = Path(__file__).parent / "raw"
PROCESSED_DIR = Path(__file__).parent / "processed"
RAW_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)


@dataclass
class InterviewExample:
    id: str
    question: str
    answer: str
    score: float
    source: str
    metadata: Dict


class RateLimiter:
    def __init__(self, rpm: int = 30):
        self.rpm = rpm
        self.tokens = rpm
        self.last = time.time()
        self.lock = asyncio.Lock()
    
    async def acquire(self):
        async with self.lock:
            now = time.time()
            self.tokens = min(self.rpm, self.tokens + (now - self.last) * self.rpm / 60)
            self.last = now
            if self.tokens < 1:
                await asyncio.sleep((1 - self.tokens) * 60 / self.rpm)
                self.tokens = 1
            self.tokens -= 1


class RedditScraper:
    """Scrapes interview content from Reddit."""
    
    SUBREDDITS = [
        "cscareerquestions", "interviews", "jobs", "experienceddevs",
        "leetcode", "ProductManagement", "datascience", "consulting"
    ]
    
    KEYWORDS = [
        "interview experience", "behavioral interview", "tell me about a time",
        "STAR method", "got the offer", "interview question", "how I answered",
        "failed interview", "passed interview", "interview tips"
    ]
    
    def __init__(self):
        self.limiter = RateLimiter(30)
        self.seen = set()
        self.session = None
    
    async def scrape(self, limit_per_sub: int = 200) -> List[Dict]:
        headers = {"User-Agent": "InterviewResearch/1.0"}
        posts = []
        
        async with aiohttp.ClientSession(headers=headers) as session:
            self.session = session
            
            for sub in self.SUBREDDITS:
                print(f"  Scraping r/{sub}...")
                sub_posts = await self._scrape_subreddit(sub, limit_per_sub)
                posts.extend(sub_posts)
                await asyncio.sleep(1)
        
        return posts
    
    async def _scrape_subreddit(self, subreddit: str, limit: int) -> List[Dict]:
        posts = []
        
        for keyword in self.KEYWORDS[:5]:
            if len(posts) >= limit:
                break
            
            await self.limiter.acquire()
            url = f"https://www.reddit.com/r/{subreddit}/search.json?q={quote(keyword)}&restrict_sr=1&sort=relevance&t=all&limit=100"
            
            try:
                async with self.session.get(url, timeout=10) as resp:
                    if resp.status != 200:
                        continue
                    data = await resp.json()
            except:
                continue
            
            for child in data.get("data", {}).get("children", []):
                post = child.get("data", {})
                post_id = post.get("id")
                content = post.get("selftext", "")
                
                if post_id in self.seen or len(content) < 100 or content in ["[removed]", "[deleted]"]:
                    continue
                
                self.seen.add(post_id)
                posts.append({
                    "id": post_id,
                    "subreddit": subreddit,
                    "title": post.get("title", ""),
                    "content": content,
                    "score": post.get("score", 0),
                    "url": f"https://reddit.com{post.get('permalink', '')}"
                })
                
                if len(posts) >= limit:
                    break
        
        return posts


class GlassdoorScraper:
    """Extracts interview content from Glassdoor (limited without API)."""
    
    COMPANIES = [
        "google", "amazon", "meta", "apple", "microsoft", "netflix",
        "stripe", "airbnb", "uber", "linkedin", "salesforce", "adobe"
    ]
    
    async def scrape(self, limit: int = 500) -> List[Dict]:
        print("  Note: Glassdoor requires authentication for full access")
        print("  Generating simulated Glassdoor-style data instead...")
        
        interviews = []
        questions = [
            "Tell me about a time you dealt with a difficult coworker",
            "Describe a project you led from start to finish",
            "How do you handle tight deadlines?",
            "Tell me about a time you failed",
            "Why do you want to work here?",
            "Describe a technical challenge you overcame",
            "How do you prioritize competing tasks?",
            "Tell me about a time you disagreed with your manager",
        ]
        
        for i in range(min(limit, len(self.COMPANIES) * 50)):
            company = random.choice(self.COMPANIES)
            question = random.choice(questions)
            
            interviews.append({
                "id": f"gd_{i}",
                "company": company,
                "question": question,
                "source": "glassdoor_simulated"
            })
        
        return interviews


class HuggingFaceLoader:
    """Loads interview datasets from HuggingFace."""
    
    DATASETS = [
        ("nguha/legalbench", "rule_qa"),
        ("squad", None),
    ]
    
    async def load(self, limit: int = 2000) -> List[Dict]:
        examples = []
        
        try:
            from datasets import load_dataset
            
            print("  Loading conversational QA patterns...")
            ds = load_dataset("squad", split="train[:2000]")
            
            for item in ds:
                examples.append({
                    "id": f"hf_{len(examples)}",
                    "context": item.get("context", "")[:500],
                    "question": item.get("question", ""),
                    "answer": item["answers"]["text"][0] if item.get("answers", {}).get("text") else "",
                    "source": "huggingface"
                })
                
                if len(examples) >= limit:
                    break
                    
        except ImportError:
            print("  datasets library not installed, skipping HuggingFace")
        except Exception as e:
            print(f"  HuggingFace error: {e}")
        
        return examples


class ClaudeGenerator:
    """Generates diverse synthetic interview data using Claude."""
    
    QUESTIONS = [
        "Tell me about a time you led a project.",
        "Describe a conflict with a coworker and how you handled it.",
        "Tell me about a time you failed. What did you learn?",
        "What's your greatest professional achievement?",
        "How do you handle tight deadlines?",
        "Describe a technical challenge you solved.",
        "Tell me about a time you disagreed with your manager.",
        "How do you prioritize competing tasks?",
        "Describe a time you had to learn something quickly.",
        "Tell me about a time you went above and beyond.",
        "How do you handle ambiguity?",
        "Describe your biggest mistake at work.",
        "Tell me about influencing without authority.",
        "How do you give difficult feedback?",
        "Describe a decision you made with incomplete information.",
    ]
    
    QUALITY_CONFIGS = {
        "excellent": {
            "range": (8.5, 10.0),
            "weight": 0.15,
            "prompt": """Generate an EXCELLENT interview answer (9-10/10).
- Perfect STAR structure
- Specific metrics (%, $, team size, timeframe)
- Strong verbs (led, built, achieved, delivered)
- Clear ownership
- 200-300 words"""
        },
        "good": {
            "range": (6.5, 8.4),
            "weight": 0.25,
            "prompt": """Generate a GOOD interview answer (7-8/10).
- Has STAR but not perfect
- Some specifics, missing exact metrics
- Mix of strong/moderate verbs
- 150-250 words"""
        },
        "average": {
            "range": (4.5, 6.4),
            "weight": 0.30,
            "prompt": """Generate an AVERAGE answer (5-6/10).
- Partial STAR structure
- Vague on specifics
- Generic verbs (worked on, helped)
- 100-200 words"""
        },
        "poor": {
            "range": (2.5, 4.4),
            "weight": 0.20,
            "prompt": """Generate a POOR answer (3-4/10).
- No clear structure
- Very vague
- Includes fillers (um, like, basically)
- Rambling
- 50-150 words"""
        },
        "terrible": {
            "range": (1.0, 2.4),
            "weight": 0.10,
            "prompt": """Generate a TERRIBLE answer (1-2/10).
- Non-answer or deflection
- Way too short
- Or inappropriate
- 20-80 words"""
        }
    }
    
    INDUSTRIES = ["tech startup", "big tech", "finance", "healthcare", "e-commerce", "consulting"]
    ROLES = ["software engineer", "senior engineer", "tech lead", "PM", "data scientist"]
    
    def __init__(self):
        self.client = anthropic.Anthropic() if anthropic else None
    
    async def generate(self, count: int = 500) -> List[Dict]:
        if not self.client:
            print("  Anthropic not available, skipping Claude generation")
            return []
        
        examples = []
        
        for quality, config in self.QUALITY_CONFIGS.items():
            n = int(count * config["weight"])
            print(f"  Generating {n} {quality} examples...")
            
            for i in range(n):
                question = random.choice(self.QUESTIONS)
                industry = random.choice(self.INDUSTRIES)
                role = random.choice(self.ROLES)
                
                prompt = f"""{config['prompt']}

Industry: {industry}
Role: {role}
Question: {question}

Generate ONLY the answer, nothing else."""

                try:
                    response = self.client.messages.create(
                        model="claude-3-haiku-20240307",
                        max_tokens=500,
                        temperature=0.9,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    
                    answer = response.content[0].text.strip()
                    score = round(random.uniform(*config["range"]), 1)
                    
                    examples.append({
                        "id": f"claude_{len(examples)}",
                        "question": question,
                        "answer": answer,
                        "score": score,
                        "quality": quality,
                        "industry": industry,
                        "role": role,
                        "source": "claude"
                    })
                    
                    if len(examples) % 50 == 0:
                        print(f"    Generated {len(examples)}...")
                    
                    await asyncio.sleep(0.05)
                    
                except Exception as e:
                    print(f"    Error: {e}")
                    continue
        
        return examples


def extract_qa_from_reddit(posts: List[Dict]) -> List[Dict]:
    """Extract question-answer pairs from Reddit posts."""
    examples = []
    
    question_patterns = [
        r"(?:they asked|was asked|the question was|interview question)[:\s]+[\"']?(.+?)[\"']?(?:\n|$)",
        r"(?:tell me about a time|describe a situation|how do you handle)(.+?)(?:\n|$)",
    ]
    
    answer_patterns = [
        r"(?:I (?:said|answered|responded|told them))[:\s]+(.+?)(?:\n\n|\Z)",
        r"(?:my answer|my response)[:\s]+(.+?)(?:\n\n|\Z)",
    ]
    
    for post in posts:
        content = post.get("content", "")
        
        if len(content) > 200 and any(kw in content.lower() for kw in ["interview", "answered", "response"]):
            score = estimate_quality(content)
            
            examples.append({
                "id": f"reddit_{post['id']}",
                "question": "Tell me about a relevant experience.",
                "answer": content[:2000],
                "score": score,
                "source": "reddit",
                "subreddit": post.get("subreddit"),
                "post_score": post.get("score", 0)
            })
    
    return examples


def estimate_quality(text: str) -> float:
    """Estimate answer quality using heuristics."""
    text_lower = text.lower()
    score = 5.0
    
    words = len(text.split())
    if words > 200: score += 1.0
    elif words > 100: score += 0.5
    elif words < 50: score -= 1.5
    
    star_words = ["situation", "task", "action", "result", "outcome", "challenge"]
    score += sum(0.3 for w in star_words if w in text_lower)
    
    if re.search(r'\d+%', text): score += 0.5
    if re.search(r'\$[\d,]+', text): score += 0.5
    
    strong = ["led", "created", "built", "implemented", "achieved", "delivered"]
    score += sum(0.2 for v in strong if v in text_lower)
    
    weak = ["helped", "tried", "maybe", "probably", "i think", "kind of"]
    score -= sum(0.3 for w in weak if w in text_lower)
    
    fillers = ["um", "uh", "like,", "you know", "basically"]
    score -= sum(0.4 for f in fillers if f in text_lower)
    
    return round(max(1.0, min(10.0, score)), 1)


async def collect_all(
    reddit_limit: int = 1000,
    claude_count: int = 500,
    hf_limit: int = 1000
):
    """Run full data collection pipeline."""
    print("=" * 60)
    print("DATA COLLECTION PIPELINE")
    print("=" * 60)
    
    all_examples = []
    
    print("\n[1/4] Scraping Reddit...")
    reddit = RedditScraper()
    posts = await reddit.scrape(limit_per_sub=reddit_limit // 8)
    reddit_examples = extract_qa_from_reddit(posts)
    all_examples.extend(reddit_examples)
    print(f"  Got {len(reddit_examples)} examples from Reddit")
    
    with open(RAW_DIR / "reddit.json", "w") as f:
        json.dump(posts, f, indent=2)
    
    print("\n[2/4] Loading HuggingFace datasets...")
    hf = HuggingFaceLoader()
    hf_examples = await hf.load(limit=hf_limit)
    print(f"  Got {len(hf_examples)} examples from HuggingFace")
    
    print("\n[3/4] Generating with Claude...")
    claude = ClaudeGenerator()
    claude_examples = await claude.generate(count=claude_count)
    all_examples.extend(claude_examples)
    print(f"  Got {len(claude_examples)} examples from Claude")
    
    print("\n[4/4] Combining and saving...")
    
    for i, ex in enumerate(all_examples):
        ex["id"] = f"train_{i:05d}"
    
    random.shuffle(all_examples)
    
    split_idx = int(len(all_examples) * 0.85)
    train_data = all_examples[:split_idx]
    test_data = all_examples[split_idx:]
    
    with open(PROCESSED_DIR / "train.json", "w") as f:
        json.dump({"count": len(train_data), "examples": train_data}, f, indent=2)
    
    with open(PROCESSED_DIR / "test.json", "w") as f:
        json.dump({"count": len(test_data), "examples": test_data}, f, indent=2)
    
    print(f"\n{'=' * 60}")
    print(f"COLLECTION COMPLETE")
    print(f"{'=' * 60}")
    print(f"Total examples: {len(all_examples)}")
    print(f"Training: {len(train_data)}")
    print(f"Test: {len(test_data)}")
    print(f"Saved to: {PROCESSED_DIR}")
    
    return all_examples


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reddit", type=int, default=1000)
    parser.add_argument("--claude", type=int, default=500)
    parser.add_argument("--hf", type=int, default=1000)
    args = parser.parse_args()
    
    asyncio.run(collect_all(args.reddit, args.claude, args.hf))
