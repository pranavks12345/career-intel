#!/usr/bin/env python3
"""
Run the application.
Usage: python run.py
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent

def main():
    print("""
╔═══════════════════════════════════════════════════════════════╗
║                    STARTING CAREER INTEL                       ║
╚═══════════════════════════════════════════════════════════════╝
    """)
    
    processes = []
    
    try:
        print("Starting backend on http://localhost:8000...")
        backend = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api.server:app", "--reload", "--port", "8000"],
            cwd=ROOT
        )
        processes.append(backend)
        time.sleep(2)
        
        print("Starting frontend on http://localhost:3000...")
        frontend = subprocess.Popen(
            ["npm", "run", "dev"],
            cwd=ROOT / "frontend",
            shell=True
        )
        processes.append(frontend)
        
        print("""
✅ Application running!

   Backend:  http://localhost:8000
   Frontend: http://localhost:3000

   Press Ctrl+C to stop.
        """)
        
        for p in processes:
            p.wait()
            
    except KeyboardInterrupt:
        print("\nShutting down...")
        for p in processes:
            p.terminate()

if __name__ == "__main__":
    main()
