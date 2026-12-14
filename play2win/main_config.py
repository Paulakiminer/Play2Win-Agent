"""Shared application configuration loader."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def load_config(): return json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
