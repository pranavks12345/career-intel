#!/usr/bin/env python3
"""
Setup Script - Run this first!
==============================
Sets up everything: data collection, ML training, and starts the app.

Usage:
    python setup.py              # Full setup
    python setup.py --skip-data  # Skip data collection
    python setup.py --skip-ml    # Skip ML training
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent

def run(cmd, cwd=None):
    print(f"  $ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd or ROOT, check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--skip-ml", action="store_true")
    parser.add_argument("--skip-frontend", action="store_true")
    args = parser.parse_args()
    
    print("""
╔═══════════════════════════════════════════════════════════════╗
║                    CAREER INTEL SETUP                          ║
╚═══════════════════════════════════════════════════════════════╝
    """)
    
    # Check API key
    if not os.getenv("ANTHROPIC_API_KEY"):
        env_file = ROOT / ".env"
        if env_file.exists():
            with open(env_file) as f:
                for line in f:
                    if line.startswith("ANTHROPIC_API_KEY="):
                        key = line.split("=", 1)[1].strip().strip('"\'')
                        os.environ["ANTHROPIC_API_KEY"] = key
        
        if not os.getenv("ANTHROPIC_API_KEY"):
            print("⚠️  ANTHROPIC_API_KEY not set!")
            print("   Set it: export ANTHROPIC_API_KEY='sk-ant-...'")
            print("   Or add to .env file")
            print("")
    
    # Install Python deps
    print("[1/4] Installing Python dependencies...")
    run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    
    # Install spaCy model
    print("\n[2/4] Installing spaCy model...")
    try:
        import spacy
        spacy.load("en_core_web_lg")
        print("  Already installed")
    except:
        run([sys.executable, "-m", "spacy", "download", "en_core_web_lg"])
    
    # Collect data
    if not args.skip_data:
        print("\n[3/4] Collecting training data...")
        data_dir = ROOT / "data" / "processed"
        if not (data_dir / "train.json").exists():
            run([sys.executable, "data/collect.py", "--reddit", "500", "--claude", "300"])
        else:
            print("  Training data already exists, skipping")
    else:
        print("\n[3/4] Skipping data collection")
    
    # Train ML
    if not args.skip_ml:
        print("\n[4/4] Training ML model...")
        model_dir = ROOT / "ml" / "models"
        if not (model_dir / "scorer.pkl").exists():
            run([sys.executable, "ml/pipeline.py", "--train"])
        else:
            print("  Model already exists, skipping")
    else:
        print("\n[4/4] Skipping ML training")
    
    # Frontend
    if not args.skip_frontend:
        print("\n[5/5] Setting up frontend...")
        frontend_dir = ROOT / "frontend"
        if not (frontend_dir / "node_modules").exists():
            run(["npm", "install"], cwd=frontend_dir)
        else:
            print("  node_modules exists, skipping")
    
    print("""
╔═══════════════════════════════════════════════════════════════╗
║                    SETUP COMPLETE! ✅                          ║
╠═══════════════════════════════════════════════════════════════╣
║                                                               ║
║  To start the app:                                            ║
║    python scripts/run.py                                      ║
║                                                               ║
║  Or manually:                                                 ║
║    Terminal 1: uvicorn api.server:app --reload --port 8000    ║
║    Terminal 2: cd frontend && npm run dev                     ║
║                                                               ║
║  Open: http://localhost:3000                                  ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
    """)

if __name__ == "__main__":
    main()
