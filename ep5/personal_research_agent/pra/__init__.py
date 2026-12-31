"""Personal Research Agent."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
LAUNCHER = r".\research.cmd" if os.name == "nt" else "./research"
