"""Copy the skill to Claude Code and install its packages: python install.py"""
import shutil
import subprocess
import sys
from pathlib import Path

source = Path(__file__).resolve().parent / "hear"
target = Path.home() / ".claude" / "skills" / "hear"

shutil.copytree(source, target, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "models", "*.part"))
subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(target / "requirements.txt")], check=True)
print(f"\nInstalled in {target}\nRestart Claude Code, then ask: what do you hear in recording.mp3?")
