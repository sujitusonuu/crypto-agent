"""Lets several paper agents share the same code and price data but keep separate portfolios and records.

AGENT_PROFILE unset    -> main agent:     models/, logs/, PERFORMANCE.md, site/main.html
AGENT_PROFILE=twoway   -> two-way agent:  models/twoway/, logs/twoway/, PERFORMANCE_TWOWAY.md, site/twoway.html
Settings for a profile live in config.json under "profiles" and override the main ones.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.environ.get("AGENT_PROFILE", "").strip().lower()
if PROFILE == "main":
    PROFILE = ""
if PROFILE and not PROFILE.isalnum():
    raise SystemExit("AGENT_PROFILE may only contain letters and digits")


def label(name):
    return {"": "Main agent", "twoway": "Two-way agent"}.get(name, f"{name.capitalize()} agent")


LABEL = label(PROFILE)
MODEL_DIR = os.path.join(ROOT, "models", PROFILE) if PROFILE else os.path.join(ROOT, "models")
LOG_DIR = os.path.join(ROOT, "logs", PROFILE) if PROFILE else os.path.join(ROOT, "logs")
PERF = os.path.join(ROOT, f"PERFORMANCE_{PROFILE.upper()}.md" if PROFILE else "PERFORMANCE.md")
PAGE = f"{PROFILE or 'main'}.html"          # details of one agent; index.html is the overview of all
REALITY = os.path.join(ROOT, f"reality_check_{PROFILE}.json" if PROFILE else "reality_check.json")


def apply_profile(cfg):
    """Overlay the profile's settings on the shared ones."""
    if not PROFILE:
        return cfg
    over = {} if PROFILE == "demo" else cfg.get("profiles", {}).get(PROFILE)
    if over is None:
        raise SystemExit(f'config.json has no profile "{PROFILE}"')
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg
