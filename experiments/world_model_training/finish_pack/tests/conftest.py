"""Make the unpacked, deliberately uninstalled add-on importable for pytest."""
from pathlib import Path
import sys

PACK = Path(__file__).resolve().parents[1]
if str(PACK) not in sys.path:
    sys.path.insert(0, str(PACK))
