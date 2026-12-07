"""Offline test setup: no network, no real storage, no secrets needed."""
import os
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

# Dummy values so main.py imports; nothing here talks to these services.
os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_SECRET_KEY", "test")
os.environ.setdefault("SUPABASE_SERVICE_KEY", "test")
for name in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY",
             "AUTH_SUPABASE_URL", "AUTH_SUPABASE_ANON_KEY", "TAVILY_API_KEY"):
    os.environ.pop(name, None)
