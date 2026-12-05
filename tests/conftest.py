import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["CLINIQUE_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")  # base jetable : ne touche jamais storage/
