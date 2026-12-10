"""
revolver_cli.py — Full Autonomous SWE & Multi-Repo Agent Wrapper for Revolver System.

Provides two modes on top of revolver.py (core logic untouched):

  1. Brain / Library Mode
     revolver status        — inspect chamber health, latency, cost, budget
     revolver budget        — view / configure on-device budget guard
     revolver discover      — auto-detect providers, fetch models, build/refresh chambers
     revolver prune         — prune dead models + replace with healthy chambers
     revolver test          — run built-in self-test suite

  2. CLI Agent Mode
     revolver agent         — interactive coding agent (Revolver as brain)
     revolver swe           — autonomous SWE agent (plan → execute → verify loop)
     revolver build         — scaffold new projects (bot, script, web, cli)

Works on Linux and Windows. Uses pathlib.Path everywhere, loads API keys
from environment variables or ~/.revolver/config.json, and never hardcodes keys.
"""

import argparse
import curses
import json
import locale
import signal
import shutil
import unicodedata
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

# Import Revolver core (unchanged).
try:
    from revolver import (
        BudgetExceeded,
        BudgetGuard,
        KNOWN_PROVIDERS,
        Revolver,
        TIER_HEAVY,
        TIER_SPRINT,
        detect_provider,
        discover_provider_models,
        classify_model_tier,
        CHAMBERS_STATE_PATH,
        MODELS_CACHE_PATH,
        DEFAULT_MAX_DOWN_DAYS,
        DEFAULT_MIN_CONSECUTIVE_FAILURES,
    )
except ImportError as exc:  # pragma: no cover - helpful CLI error
    print(f"❌ Cannot import revolver module: {exc}")
    print("   Make sure revolver.py is on your PYTHONPATH.")
    sys.exit(1)

# Optional Pydantic for structured JSON tool-calling actions.
try:
    from pydantic import BaseModel, Field, ValidationError

    HAS_PYDANTIC = True
except ImportError:  # pragma: no cover - fallback to dict-based actions
    HAS_PYDANTIC = False

    class BaseModel:  # type: ignore[no-redef]
        pass

    class Field:  # type: ignore[no-redef]
        def __init__(self, default=None, description: Optional[str] = None, **kwargs: Any):
            self.default = default
            self.description = description

    class ValidationError(Exception):  # type: ignore[no-redef]
        pass


# ---------------------------------------------------------------------------
# Cross-platform paths & constants
# ---------------------------------------------------------------------------

IS_WINDOWS = os.name == "nt"

CONFIG_DIR = Path.home() / ".revolver"
CONFIG_FILE = CONFIG_DIR / "config.json"
BUDGET_FILE = CONFIG_DIR / "budget.json"

# Provider -> environment variable name for BYOK.
PROVIDER_ENV_KEYS: Dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "together": "TOGETHER_API_KEY",
    "fireworks": "FIREWORKS_API_KEY",
    "xai": "XAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama": "OLLAMA_API_KEY",
}

# Reverse map: env var -> provider.
ENV_PROVIDER_MAP = {v: k for k, v in PROVIDER_ENV_KEYS.items()}

# Supported project scaffolds.
PROJECT_TYPES = {
    "python-bot": "A simple Python AI bot using Revolver.",
    "python-script": "A standalone Python script using Revolver.",
    "web-app": "A FastAPI web app powered by Revolver.",
    "cli-app": "A CLI application powered by Revolver.",
}

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise, and intelligent AI assistant. "
    "Answer clearly and accurately."
)

# Directories/files ignored by the codebase indexer.
IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".env", "build", "dist", ".next", ".turbo"}
IGNORE_FILES = {".DS_Store", "Thumbs.db"}

# File extensions treated as source/code for indexing.
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java", ".kt", ".rb",
    ".php", ".cs", ".cpp", ".c", ".h", ".hpp", ".swift", ".m", ".mm",
    ".vue", ".svelte", ".dart", ".lua", ".r", ".mjml",
}
CONFIG_EXTENSIONS = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env", ".txt", ".md", ".rst"}

# SWE agent defaults.
DEFAULT_MAX_STEPS = 15
DEFAULT_SPRINT_PROVIDERS = ("groq", "gemini", "openrouter", "openai")


# ---------------------------------------------------------------------------
# Config & BYOK handling (Linux + Windows via pathlib.Path.home())
# ---------------------------------------------------------------------------

def ensure_config_dir() -> None:
    """Create ~/.revolver directory if missing (works on Linux & Windows)."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def load_config() -> Dict[str, Any]:
    """Load ~/.revolver/config.json. Returns empty dict if missing/invalid."""
    if not CONFIG_FILE.exists():
        return {}
    try:
        with CONFIG_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_config(config: Dict[str, Any]) -> None:
    """Persist config to ~/.revolver/config.json."""
    ensure_config_dir()
    with CONFIG_FILE.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def get_api_key(provider: str) -> Optional[str]:
    """
    Resolve an API key for a provider.

    Priority: environment variable > ~/.revolver/config.json.
    Never hardcodes keys.
    """
    env_var = PROVIDER_ENV_KEYS.get(provider.lower())
    if env_var:
        key = os.environ.get(env_var)
        if key:
            return key
    config = load_config()
    keys = config.get("api_keys", {})
    return keys.get(provider.lower())


def list_configured_providers() -> List[Tuple[str, Optional[str]]]:
    """Return [(provider, api_key_or_None)] for all known providers."""
    results = []
    for provider in PROVIDER_ENV_KEYS:
        results.append((provider, get_api_key(provider)))
    return results


# ---------------------------------------------------------------------------
# Revolver engine factory (budget persistence always uses BUDGET_FILE)
# ---------------------------------------------------------------------------

def build_revolver(
    providers: Optional[List[str]] = None,
    budget_limit: Optional[float] = None,
    budget_cycle: str = "monthly",
    race_mode: str = "hedged",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    budget_config_path: Optional[str] = None,
) -> Revolver:
    """
    Build a synchronous Revolver engine configured from BYOK sources.

    Args:
        providers: Provider names to register (None = all with keys available).
        budget_limit: Optional monthly/yearly USD cap (None = no budget).
        budget_cycle: Budget cycle type ("monthly", "yearly", "custom").
        race_mode: "hedged" or "concurrent".
        system_prompt: System prompt for the engine.
        budget_config_path: Path to budget JSON (defaults to ~/.revolver/budget.json).
    """
    rev = Revolver(system_prompt=system_prompt, race_mode=race_mode)

    # Budget guard (on-device, local JSON only). Always persist to BUDGET_FILE
    # so chamber tags, token rates, and cycle limits survive across commands.
    cfg_path = budget_config_path or str(BUDGET_FILE)
    if budget_limit is not None:
        rev.set_budget(
            limit_usd=budget_limit,
            cycle_type=budget_cycle,
            config_path=cfg_path,
        )

    # Register providers with available API keys.
    target_providers = providers or list(PROVIDER_ENV_KEYS.keys())
    for provider in target_providers:
        api_key = get_api_key(provider)
        if not api_key:
            continue
        try:
            rev.add_provider(provider=provider, api_key=api_key)
        except Exception as exc:  # pragma: no cover - provider registration
            print(f"⚠️  Could not register provider '{provider}': {exc}")

    if not rev._chambers:
        print(_c("⚠️  No API keys found. Set env vars (e.g. GROQ_API_KEY) or "
              "~/.revolver/config.json, or add chambers manually.", "bright_yellow"))

    return rev


def tag_chambers_by_tier(rev: Revolver, tier_map: Optional[Dict[str, str]] = None) -> None:
    """
    Tag chambers with sprint/heavy tiers for task-aware routing.

    tier_map: {chamber_name: "sprint"|"heavy"} — if omitted, chambers are
    auto-tagged based on model name heuristics.
    """
    if tier_map:
        for name, tier in tier_map.items():
            # Find chamber by name and set tier.
            for ch in rev._chambers:
                if ch["name"] == name:
                    ch["tier"] = tier
                    break
        return

    # Auto-tag: models with "flash", "lite", "mini", "8b", "20b" → sprint;
    # models with "pro", "70b", "120b", "opus", "o1" → heavy.
    sprint_markers = ("flash", "lite", "mini", "8b", "20b", "small", "fast")
    heavy_markers = ("pro", "70b", "120b", "opus", "o1", "large", "max")
    for ch in rev._chambers:
        model_lower = (ch.get("model") or "").lower()
        if any(m in model_lower for m in heavy_markers):
            ch["tier"] = TIER_HEAVY
        elif any(m in model_lower for m in sprint_markers):
            ch["tier"] = TIER_SPRINT
        else:
            ch["tier"] = None  # any tier


def select_chambers_by_tier(
    rev: Revolver,
    tier: Optional[str],
    healthy: List[Dict[str, Any]],
    cooled: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Select up to 2 chambers matching the given tier, falling back to any."""
    tiered = [c for c in healthy + cooled if c.get("tier") == tier]
    if tiered:
        return tiered[:2]
    # Fall back to chambers without tier tags, then any.
    any_tier = [c for c in healthy + cooled if c.get("tier") is None]
    if any_tier:
        return any_tier[:2]
    return (healthy + cooled)[:2]


# Re-export UI helpers and TUI renderer from split modules.
from revolver_ui import *
from revolver_tui import *
def confirm_action(prompt: str, default: bool = False) -> bool:
    """Ask the user for confirmation (styled)."""
    suffix = _c(" [Y/n] ", "bright_yellow") if default else _c(" [y/N] ", "bright_yellow")
    try:
        answer = input(_c(prompt, "bold") + suffix).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\n" + _c("❌ Cancelled.", "bright_red"))
        return False
    if not answer:
        return default
    return answer in ("y", "yes")



def cmd_ask(args: argparse.Namespace) -> int:
    """revolver ask — send a prompt directly to Revolver (supports pipes & streaming)."""
    prompt = getattr(args, "prompt", None)
    piped_data = ""
    no_stdin = getattr(args, "no_stdin", False)
    if not no_stdin and not sys.stdin.isatty():
        # Safe stdin read: don't hang on idle pipes (opencode/codex bug).
        try:
            import select as _sel
            ready, _, _ = _sel.select([sys.stdin], [], [], 0.1)
            if ready:
                piped_data = sys.stdin.read().strip()
        except Exception:
            try:
                piped_data = sys.stdin.read().strip()
            except Exception:
                piped_data = ""

    if not prompt and not piped_data:
        print('❌ No prompt provided. Usage: revolver ask "your prompt" or pipe via stdin.', file=sys.stderr)
        return 1

    if prompt and piped_data:
        full_prompt = f"{prompt}\n\nContext:\n{piped_data}"
    elif prompt:
        full_prompt = prompt
    else:
        full_prompt = piped_data

    rev = build_revolver(race_mode=getattr(args, "race_mode", "hedged"))
    tag_chambers_by_tier(rev)

    if not rev._chambers:
        print(
            "❌ No chambers registered. Set environment variables (e.g. GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY) "
            "or run 'revolver discover'.",
            file=sys.stderr,
        )
        return 1

    tier = getattr(args, "tier", None)
    if tier:
        rev._chambers = [c for c in rev._chambers if c.get("tier") == tier]
        if not rev._chambers:
            print(f"❌ No chambers available with tier '{tier}'.", file=sys.stderr)
            return 1

    try:
        if getattr(args, "stream", False):
            with Spinner("Streaming response..."):
                chunks = rev.ask(full_prompt, system_prompt=getattr(args, "system", None), stream=True)
            for chunk in chunks:
                sys.stdout.write(chunk)
                sys.stdout.flush()
            sys.stdout.write("\n")
        else:
            with Spinner("Thinking with Revolver..."):
                reply = rev.ask(full_prompt, system_prompt=getattr(args, "system", None))
            print(_c("🤖 ", "bright_cyan", "bold") + str(reply))
        return 0
    except BudgetExceeded as exc:
        print(f"⚠️  Budget exhausted: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"❌ Error: {exc}", file=sys.stderr)
        return 1


def cmd_status(args: argparse.Namespace) -> int:
    """revolver status — show chamber health, latency, cost, budget."""
    rev = build_revolver(budget_limit=getattr(args, "budget_limit", None))
    chambers = rev.get_status()

    if not chambers:
        print(_c("🔫 Revolver System — no chambers registered.", "bright_yellow", "bold"))
        return 0

    print()
    print_banner() if False else None
    print(_c("🔫 Revolver System — Chamber Status", "bright_cyan", "bold"))
    print(_c("─" * 60, "gray"))
    for ch in chambers:
        lat = f"{ch['avg_latency_ms']}ms" if ch["avg_latency_ms"] is not None else "N/A"
        last = f"{ch['last_latency_ms']}ms" if ch["last_latency_ms"] is not None else "N/A"
        status_color = "bright_green" if ch["status"] == "healthy" else ("bright_yellow" if ch["status"] == "cooling" else "bright_red")
        print(f"  {_c('•', 'bright_cyan', 'bold')} {_c(ch['name'], 'bold')} {_c('[' + str(ch['model']) + ']', 'gray')}")
        print(f"      Health : {health_bar(ch['health'])}  {_c('(' + str(ch['status']) + ')', status_color)}")
        print(f"      AvgLat : {_c(lat, 'cyan')}  |  LastLat : {_c(last, 'cyan')}")
        print(f"      Succ/Fail: {_c(str(ch['successes']), 'bright_green')}/{_c(str(ch['failures']), 'bright_red')}")
        print(f"      Tokens : {ch['prompt_tokens']} prompt / {ch['completion_tokens']} completion")
        print(f"      Cost   : {_c('$' + format(ch['cost_usd'], '.6f'), 'bright_yellow')}")
        if ch["cooldown_remaining"] > 0:
            print(f"      Cooldown: {_c(str(ch['cooldown_remaining']) + 's remaining', 'bright_red')}")
        print()

    # Engine metrics.
    metrics = rev.get_metrics()
    print(_c("📊 Engine Metrics:", "bright_magenta", "bold"))
    print(f"      Total requests  : {_c(str(metrics['total_requests']), 'bright_cyan')}")
    print(f"      Hedged saved    : {_c(str(metrics['calls_saved']) + ' calls', 'bright_green')}")
    print(f"      Hedge efficiency: {_c(str(metrics['hedge_efficiency_pct']) + '%', 'bright_green')}")
    print(f"      Total cost      : {_c('$' + format(metrics['total_cost_usd'], '.6f'), 'bright_yellow')}")
    print(f"      Race mode       : {_c(str(metrics['race_mode']), 'cyan')}")

    # Budget status.
    budget = rev.get_budget_status()
    if budget.get("budget_configured"):
        print()
        print(_c("💰 Budget Guard:", "bright_yellow", "bold"))
        print(f"      Cycle    : {budget['cycle_type']}")
        print(f"      Limit    : ${budget['limit_usd']}")
        print(f"      Spent    : ${budget['spent_usd']}")
        print(f"      Remaining: ${budget['remaining_usd']}")
        print(f"      Warning  : {budget['warning_threshold_pct']}%")

    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    """revolver dashboard — animated overview of chambers, metrics, and budget."""
    print_banner()
    return cmd_status(args)


def cmd_tui(args: argparse.Namespace) -> int:
    """revolver tui — full-screen TUI demo (alternate screen, cell diff, sync output)."""
    return tui_demo(get_caps())


def cmd_theme(args: argparse.Namespace) -> int:
    """revolver theme — show/create ~/.revolver/theme.json."""
    path = save_default_theme()
    print(f"Theme file: {path}")
    print(json.dumps(load_theme(), indent=2))
    return 0


def cmd_keybindings(args: argparse.Namespace) -> int:
    """revolver keybindings — show/create ~/.revolver/keybindings.json."""
    path = save_default_keybindings()
    print(f"Keybindings file: {path}")
    print(json.dumps(load_keybindings(), indent=2))
    return 0

def cmd_budget(args: argparse.Namespace) -> int:
    """revolver budget — view or configure the on-device budget guard."""
    # Always use BUDGET_FILE so paid/free tags, token rates, and cycle limits
    # persist and load reliably across all commands.
    rev = build_revolver(budget_config_path=str(BUDGET_FILE))

    if args.set_limit is not None:
        rev.set_budget(
            limit_usd=args.set_limit,
            cycle_type=args.cycle,
            config_path=str(BUDGET_FILE),
        )
        print(f"✅ Budget set: ${args.set_limit} / {args.cycle} (stored in {BUDGET_FILE})")

    if args.mark_paid:
        parts = args.mark_paid
        if len(parts) != 3:
            print("❌ --mark-paid requires: <chamber_name> <prompt_rate_usd_per_1k> <completion_rate_usd_per_1k>")
            return 1
        name, rate_p, rate_c = parts
        try:
            rev.mark_chamber_paid(name, float(rate_p), float(rate_c), config_path=str(BUDGET_FILE))
            print(f"✅ Marked '{name}' as paid (${rate_p}/1k prompt, ${rate_c}/1k completion)")
        except ValueError:
            print("❌ Invalid rate values. Must be numbers.")
            return 1

    if args.mark_free:
        rev.mark_chamber_free(args.mark_free, config_path=str(BUDGET_FILE))
        print(f"✅ Marked '{args.mark_free}' as free")

    budget = rev.get_budget_status()
    print("\n💰 Current Budget Status:")
    if not budget.get("budget_configured"):
        print("      No budget configured. Use --set-limit to set one.")
    else:
        print(f"      Cycle   : {budget['cycle_type']}")
        print(f"      Limit   : ${budget['limit_usd']}")
        print(f"      Spent   : ${budget['spent_usd']}")
        print(f"      Remaining: ${budget['remaining_usd']}")
        print(f"      Warning : {budget['warning_threshold_pct']}%")
        print(f"      Ignore forever: {budget.get('ignore_forever', False)}")

    print("\n🔧 Chambers:")
    for name, info in budget.get("chambers", {}).items():
        tag = "PAID" if info.get("paid") else "FREE"
        print(f"      {name}: {tag}")

    return 0


# ---------------------------------------------------------------------------
# Universal discovery & dead-model pruning (Phase 6)
# ---------------------------------------------------------------------------

def gather_discovery_targets(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Auto-detect every configured provider/endpoint for discovery.

    Sources (merged, de-duplicated by provider name):
      * environment variables / config api_keys for all known providers
      * custom ``api_keys`` entries in ~/.revolver/config.json
      * ``custom_endpoints``: [{name, base_url, api_key}] in config.json
    """
    targets: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for provider in PROVIDER_ENV_KEYS:
        key = get_api_key(provider)
        if key:
            targets.append({"provider": provider, "api_key": key, "base_url": None})
            seen.add(provider)

    api_keys = config.get("api_keys", {}) if isinstance(config, dict) else {}
    if isinstance(api_keys, dict):
        for name, key in api_keys.items():
            lname = str(name).lower().strip()
            if not key or lname in seen:
                continue
            targets.append({"provider": lname, "api_key": key, "base_url": None})
            seen.add(lname)

    endpoints = config.get("custom_endpoints", []) if isinstance(config, dict) else []
    if isinstance(endpoints, list):
        for ep in endpoints:
            if not isinstance(ep, dict):
                continue
            name = str(ep.get("name") or ep.get("provider") or "").lower().strip()
            key = ep.get("api_key")
            base_url = ep.get("base_url")
            if not name or not base_url:
                continue
            targets.append({"provider": name, "api_key": key or "", "base_url": base_url})
            seen.add(name)

    return targets


def cmd_discover(args: argparse.Namespace) -> int:
    """revolver discover — auto-detect providers, fetch models, build/refresh chambers."""
    config = load_config()
    targets = gather_discovery_targets(config)

    if not targets and not getattr(args, "provider", None):
        print("🔍 No configured providers found. Set env vars (e.g. GROQ_API_KEY),")
        print("   add api_keys/custom_endpoints to ~/.revolver/config.json, or pass --provider.")
        return 0

    # Explicit --provider/--api-key/--base-url override auto-detection.
    if getattr(args, "provider", None):
        targets = [{
            "provider": args.provider,
            "api_key": getattr(args, "api_key", None) or get_api_key(args.provider) or "",
            "base_url": getattr(args, "base_url", None),
        }]

    rev = build_revolver(budget_config_path=str(BUDGET_FILE))
    use_cache = not getattr(args, "no_cache", False)
    force = getattr(args, "force", False)

    print()
    print(_c("🔍 Revolver — Universal Provider Discovery", "bright_cyan", "bold"))
    print()
    total_chambers = 0
    for idx, target in enumerate(targets, start=1):
        provider = target["provider"]
        api_key = target["api_key"]
        base_url = target["base_url"]
        resolved = detect_provider(api_key=api_key, base_url=base_url, provider_hint=provider)
        try:
            with Spinner(f"Discovering {provider}..."):
                names = rev.refresh_provider(
                    provider,
                    api_key,
                    base_url=base_url,
                    use_cache=use_cache,
                    force_refresh=force,
                    tier=getattr(args, "tier", None),
                )
        except Exception as exc:
            print(_c(f"  ❌ {provider}: {exc}", "bright_red"))
            continue

        models = discover_provider_models(
            provider, api_key, base_url=base_url, use_cache=use_cache, force_refresh=force,
        )
        tier_counts = {"sprint": 0, "heavy": 0, "any": 0}
        for m in models:
            t = classify_model_tier(m) or "any"
            tier_counts[t if t in tier_counts else "any"] += 1
        total_chambers += len(names)
        proto = resolved["protocol"]
        endpoint = resolved["base_url"] or "(default)"
        print(f"  {_c('•', 'bright_cyan', 'bold')} {_c(provider, 'bold')} {_c('[' + proto + ']', 'gray')} @ {endpoint}")
        print(f"      models discovered: {_c(str(len(models)), 'bright_cyan')}  (sprint={tier_counts['sprint']}, "
              f"heavy={tier_counts['heavy']}, any={tier_counts['any']})")
        if models:
            preview = ", ".join(models[:5])
            more = " …" if len(models) > 5 else ""
            print(f"      e.g. {preview}{more}")

    chambers = rev.get_status()
    active = [c for c in chambers if not c.get("pruned")]
    print(f"\n✅ Discovery complete. Active chambers: {len(active)} "
          f"(registered this run: {total_chambers}).")
    print(f"   Cache: {MODELS_CACHE_PATH}")
    rev.close()
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    """revolver prune — prune dead models and replace with healthy chambers."""
    rev = build_revolver(budget_config_path=str(BUDGET_FILE))
    apply = getattr(args, "apply", False)
    max_days = getattr(args, "days", DEFAULT_MAX_DOWN_DAYS)
    force = getattr(args, "force", False)

    mode = "APPLY" if apply else "DRY-RUN"
    print()
    print(_c(f"🧹 Revolver — Dead-Model Pruning ({mode})", "bright_cyan", "bold"))
    print()
    print(f"   Thresholds: max_down_days={max_days}, "
          f"min_consecutive_failures={DEFAULT_MIN_CONSECUTIVE_FAILURES}, force={force}")

    result = rev.prune_dead_models(
        max_down_days=max_days,
        min_consecutive_failures=DEFAULT_MIN_CONSECUTIVE_FAILURES,
        force=force,
        apply=apply,
    )

    events = result.get("events", [])
    if not events:
        print("   No dead chambers detected.")
    else:
        for ev in events:
            print(f"   • {ev['name']} [{ev.get('model')}] — {ev['reason']} "
                  f"(consecutive_failures={ev['consecutive_failures']}, down_days={ev['down_days']})")

    pruned = result.get("pruned", [])
    if apply and pruned:
        rep = rev.replace_pruned_with_healthy(
            use_cache=not getattr(args, "no_cache", False),
            force_refresh=getattr(args, "force", False),
            apply=True,
        )
        added = rep.get("added", [])
        if added:
            print(f"\n   ♻️  Healthy replacements added: {len(added)}")
            for name in added:
                print(f"      + {name}")
        else:
            print("\n   ♻️  No healthy replacements found (all candidates already registered).")
    elif not apply and pruned:
        print(f"\n   (dry-run) {len(pruned)} chamber(s) would be pruned and replaced. "
              "Re-run with --apply to execute.")

    active = [c for c in rev.get_status() if not c.get("pruned")]
    print(f"\n   Active chambers after prune: {len(active)}")
    print(f"   State: {CHAMBERS_STATE_PATH}")
    rev.close()
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    """revolver test — run the built-in unit test suite."""
    print("🧪 Running Revolver System test suite...\n")
    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(Path(__file__).resolve().parent),
        pattern="test_revolver.py",
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


# ---------------------------------------------------------------------------
# Backup snapshot system for /undo
# ---------------------------------------------------------------------------

class SnapshotManager:
    """In-memory/temp backup snapshots for /undo support."""

    def __init__(self, max_snapshots: int = 50):
        self.max_snapshots = max_snapshots
        self.snapshots: List[Dict[str, Any]] = []
        self._temp_dir: Optional[Path] = None

    @property
    def temp_dir(self) -> Path:
        if self._temp_dir is None:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="revolver_swe_"))
        return self._temp_dir

    def snapshot(self, workspace: "MultiRepoWorkspace", repo_alias: str, rel_path: str) -> str:
        """Save a backup of a file before modification. Returns snapshot id."""
        snap_id = str(uuid.uuid4())
        try:
            repo = workspace.get_repo(repo_alias)
            content = repo.read_file(rel_path)
        except Exception:
            return snap_id  # file didn't exist; nothing to back up

        snap_dir = self.temp_dir / snap_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        (snap_dir / "meta.json").write_text(
            json.dumps({"repo": repo_alias, "path": rel_path, "content": content}, indent=2),
            encoding="utf-8",
        )
        self.snapshots.append({"id": snap_id, "repo": repo_alias, "path": rel_path})
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)
        return snap_id

    def undo_last(self, workspace: "MultiRepoWorkspace") -> bool:
        """Revert the last snapshot. Returns True if something was undone."""
        if not self.snapshots:
            print("❌ No snapshots to undo.")
            return False
        snap = self.snapshots.pop()
        snap_dir = self.temp_dir / snap["id"]
        meta_file = snap_dir / "meta.json"
        if not meta_file.exists():
            print("❌ Snapshot data missing.")
            return False
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        try:
            repo = workspace.get_repo(meta["repo"])
            repo.write_file(meta["path"], meta["content"], confirm=False)
            print(f"↩️  Undid changes to {meta['repo']}/{meta['path']}")
        except Exception as exc:
            print(f"❌ Undo failed: {exc}")
            return False
        return True

    def cleanup(self) -> None:
        if self._temp_dir and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Multi-Repo Workspace + Codebase Indexer
# ---------------------------------------------------------------------------

class RepoHandle:
    """A single registered repository with its own sandboxed workspace."""

    def __init__(self, alias: str, root: Path):
        self.alias = alias
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index: Dict[str, Any] = {}
        self.indexed_at: Optional[float] = None

    def resolve(self, rel_path: str) -> Path:
        # Reject absolute paths upfront to prevent escaping the workspace root
        if os.path.isabs(rel_path):
            raise ValueError(f"Absolute paths are not allowed: {rel_path}")
        p = (self.root / rel_path).resolve()
        # Verify the resolved path is under (or equal to) the workspace root
        try:
            p.relative_to(self.root)
        except ValueError:
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return p

    def list_files(self, rel_path: str = ".") -> List[Dict[str, Any]]:
        target = self.resolve(rel_path)
        if not target.exists():
            return []
        entries = []
        for item in sorted(target.iterdir()):
            name = item.name
            if name in IGNORE_DIRS or name in IGNORE_FILES:
                continue
            entries.append({
                "name": name,
                "path": str(item.relative_to(self.root)),
                "is_dir": item.is_dir(),
                "size": item.stat().st_size if item.is_file() else 0,
            })
        return entries

    def read_file(self, rel_path: str) -> str:
        target = self.resolve(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"Not a file: {rel_path}")
        return target.read_text(encoding="utf-8", errors="replace")

    def write_file(self, rel_path: str, content: str, confirm: bool = True) -> bool:
        target = self.resolve(rel_path)
        if target.exists() and confirm:
            if not confirm_action(f"Overwrite existing file: {target}"):
                print(f"⏭️  Skipped: {target}")
                return False
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        print(f"✅ Wrote: {target}")
        return True

    def edit_file(self, rel_path: str, old_string: str, new_string: str, confirm: bool = True) -> bool:
        target = self.resolve(rel_path)
        if not target.is_file():
            print(f"❌ File not found: {target}")
            return False
        content = target.read_text(encoding="utf-8", errors="replace")
        if old_string not in content:
            print(f"❌ Search string not found in {target}")
            return False
        if confirm:
            preview = new_string[:200] + ("..." if len(new_string) > 200 else "")
            if not confirm_action(f"Edit {target}?\n  New content preview: {preview}"):
                print(f"⏭️  Skipped edit: {target}")
                return False
        new_content = content.replace(old_string, new_string, 1)
        target.write_text(new_content, encoding="utf-8")
        print(f"✅ Edited: {target}")
        return True

    def delete_file(self, rel_path: str, confirm: bool = True) -> bool:
        target = self.resolve(rel_path)
        if target == self.root:
            raise ValueError(f"Cannot delete repository root: {rel_path}")
        if not target.exists():
            print(f"❌ Not found: {target}")
            return False
        if confirm:
            if not confirm_action(f"DELETE {target}? This cannot be undone."):
                print(f"⏭️  Skipped deletion: {target}")
                return False
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        print(f"🗑️  Deleted: {target}")
        return True

    def run_command(self, command: str, confirm: bool = True, cwd_override: Optional[Path] = None) -> Tuple[int, str, str]:
        """Run a shell command inside this repo's root by default.

        Security Note:
            Commands run in the local shell environment with user permissions.
            User confirmation (and mandatory confirmation for git push) provides
            operational control, but does not constitute an isolated OS sandbox.
        """
        if not command or not command.strip():
            return -1, "", "Empty command"
        is_git_push = "git push" in command
        if confirm or is_git_push:
            extra = " (git push)" if is_git_push else ""
            if not confirm_action(f"Run command{extra}: {command}"):
                print(f"⏭️  Skipped command: {command}")
                return -1, "", "Cancelled by user"

        cwd = cwd_override or self.root
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(cwd),
            )
            return result.returncode, result.stdout, result.stderr
        except Exception as exc:  # pragma: no cover - subprocess edge cases
            return -1, "", str(exc)


class MultiRepoWorkspace:
    """Manages a primary workspace plus multiple named repositories."""

    def __init__(self, primary_root: Path):
        self.primary = RepoHandle("primary", primary_root)
        self.repos: Dict[str, RepoHandle] = {"primary": self.primary}
        self.snapshots = SnapshotManager()

    def add_repo(self, alias: str, path: str) -> None:
        root = Path(path).resolve()
        if alias in self.repos:
            print(f"⚠️  Repo alias '{alias}' already exists; updating path.")
        self.repos[alias] = RepoHandle(alias, root)
        print(f"✅ Added repo '{alias}' → {root}")

    def remove_repo(self, alias: str) -> None:
        if alias == "primary":
            print("❌ Cannot remove the primary workspace.")
            return
        if alias not in self.repos:
            print(f"❌ Repo alias '{alias}' not found.")
            return
        del self.repos[alias]
        print(f"✅ Removed repo '{alias}'")

    def get_repo(self, alias: str) -> RepoHandle:
        if alias not in self.repos:
            raise KeyError(f"Repo alias '{alias}' not found. Known: {', '.join(self.repos)}")
        return self.repos[alias]

    def resolve_repo_path(self, spec: str) -> Tuple[str, str]:
        """
        Parse 'alias:path' or just 'path' → (alias, rel_path).
        Defaults to 'primary' if no alias prefix.
        """
        if ":" in spec:
            alias, rel_path = spec.split(":", 1)
            return alias.strip(), rel_path.strip()
        return "primary", spec

    # -- Indexing -----------------------------------------------------------

    def _extract_symbols(self, content: str, ext: str) -> List[str]:
        """Extract key symbols from source text using lightweight regex."""
        symbols: List[str] = []
        if ext == ".py":
            for m in re.finditer(r"^\s*(?:def|class|async def)\s+(\w+)", content, re.MULTILINE):
                symbols.append(m.group(1))
            for m in re.finditer(r"^\s*(?:from|import)\s+([\w.]+)", content, re.MULTILINE):
                symbols.append(m.group(1))
        elif ext in (".js", ".ts", ".jsx", ".tsx"):
            for m in re.finditer(r"(?:function|class|const|let|var)\s+(\w+)", content):
                symbols.append(m.group(1))
            for m in re.finditer(r"(?:import|export).*from\s+['\"]([^'\"]+)['\"]", content):
                symbols.append(m.group(1))
        return symbols[:50]  # cap to avoid bloating the index

    def index_repo(self, alias: str) -> Dict[str, Any]:
        """Build a lightweight index for a repo: file tree + key symbols."""
        repo = self.get_repo(alias)
        index: Dict[str, Any] = {
            "alias": alias,
            "root": str(repo.root),
            "files": {},
            "symbols": {},       # symbol -> [file paths]
            "indexed_at": datetime.now().isoformat(),
        }

        def walk(dir_path: Path, rel_prefix: str = "") -> None:
            try:
                items = list(dir_path.iterdir())
            except PermissionError:
                return
            for item in sorted(items):
                name = item.name
                if name in IGNORE_DIRS or name in IGNORE_FILES:
                    continue
                rel = f"{rel_prefix}/{name}" if rel_prefix else name
                if item.is_dir():
                    walk(item, rel)
                elif item.is_file() and item.stat().st_size < 2_000_000:  # skip huge files
                    ext = item.suffix.lower()
                    index["files"][rel] = {
                        "size": item.stat().st_size,
                        "ext": ext,
                        "is_code": ext in CODE_EXTENSIONS,
                        "is_config": ext in CONFIG_EXTENSIONS,
                    }
                    if ext in CODE_EXTENSIONS or ext in CONFIG_EXTENSIONS:
                        try:
                            content = item.read_text(encoding="utf-8", errors="replace")
                            syms = self._extract_symbols(content, ext)
                            for s in syms:
                                index["symbols"].setdefault(s, []).append(rel)
                        except Exception:
                            pass

        walk(repo.root)
        repo.index = index
        from time import time as _time
        repo.indexed_at = _time()
        return index

    def index_all(self) -> Dict[str, Dict[str, Any]]:
        return {alias: self.index_repo(alias) for alias in self.repos}

    def search_code(self, query: str, alias: Optional[str] = None) -> List[Dict[str, Any]]:
        """Grep-search across repo(s). Returns matches with file/line/context."""
        results: List[Dict[str, Any]] = []
        aliases = [alias] if alias else list(self.repos.keys())
        for a in aliases:
            repo = self.get_repo(a)
            for rel_path, finfo in repo.index.get("files", {}).items():
                if not finfo["is_code"] and not finfo["is_config"]:
                    continue
                abs_path = repo.resolve(rel_path)
                try:
                    lines = abs_path.read_text(encoding="utf-8", errors="replace").splitlines()
                except Exception:
                    continue
                for i, line in enumerate(lines, start=1):
                    if query.lower() in line.lower():
                        results.append({
                            "repo": a,
                            "file": rel_path,
                            "line": i,
                            "match": line.strip()[:200],
                        })
                        if len(results) >= 100:
                            return results
        return results

    def find_files(self, pattern: str, alias: Optional[str] = None) -> List[Dict[str, Any]]:
        """Find files matching a glob pattern across repo(s)."""
        results: List[Dict[str, Any]] = []
        aliases = [alias] if alias else list(self.repos.keys())
        for a in aliases:
            repo = self.get_repo(a)
            for rel_path in repo.index.get("files", {}):
                if re.search(pattern, rel_path, re.IGNORECASE):
                    results.append({"repo": a, "file": rel_path})
                    if len(results) >= 100:
                        return results
        return results


# ---------------------------------------------------------------------------
# Pydantic action model for structured JSON tool-calling
# ---------------------------------------------------------------------------

if HAS_PYDANTIC:

    class AgentAction(BaseModel):
        """Structured action emitted by the SWE agent's reasoning model."""
        tool: str = Field(
            description="Tool to call: list_files, read_file, search_code, write_file, "
                        "edit_file, delete_file, run_command, git_diff, git_status, done"
        )
        args: Dict[str, Any] = Field(default_factory=dict, description="Tool arguments")
        reasoning: str = Field(default="", description="Why this action is being taken")

else:

    class AgentAction:  # type: ignore[no-redef]
        def __init__(self, tool: str, args: Optional[Dict[str, Any]] = None, reasoning: str = ""):
            self.tool = tool
            self.args = args or {}
            self.reasoning = reasoning


# ---------------------------------------------------------------------------
# Autonomous SWE Agent: Planner → Executor → Verifier loop
# ---------------------------------------------------------------------------

class SWEAgent:
    """
    Autonomous software engineering agent powered by Revolver.

    Loop:
      1. Plan: Revolver (TIER_HEAVY) produces a multi-step implementation plan.
      2. Execute & Verify: Revolver (TIER_SPRINT for search, TIER_HEAVY for edits)
         emits JSON tool actions; each is executed, results observed, and
         verification commands run. Self-fix on failure up to max_steps.
    """

    TOOL_DESCRIPTIONS = {
        "list_files": "List files/dirs in a repo path. Args: {repo, path?}",
        "read_file": "Read a file's contents. Args: {repo, path}",
        "search_code": "Grep-search for a query across repo(s). Args: {query, repo?}",
        "find_files": "Find files matching a regex pattern. Args: {pattern, repo?}",
        "write_file": "Write/create a file. Args: {repo, path, content}",
        "edit_file": "Replace old_string with new_string in a file. Args: {repo, path, old_string, new_string}",
        "delete_file": "Delete a file (destructive, requires confirmation unless --auto). Args: {repo, path}",
        "run_command": "Run a shell command inside a repo. Args: {repo, command, confirm?}",
        "git_diff": "Show git diff in a repo. Args: {repo}",
        "git_status": "Show git status in a repo. Args: {repo}",
        "done": "Signal task completion. Args: {summary}",
    }

    def __init__(
        self,
        workspace: MultiRepoWorkspace,
        rev: Revolver,
        max_steps: int = DEFAULT_MAX_STEPS,
        auto: bool = False,
    ):
        self.workspace = workspace
        self.rev = rev
        self.max_steps = max_steps
        self.auto = auto
        self.step = 0
        self.history: List[Dict[str, Any]] = []

    # -- LLM calls with tier-aware routing --------------------------------

    def _llm_plan(self, task: str, context: str) -> str:
        """Planning call using Revolver hedged race and fallback."""
        prompt = (
            "You are an expert software engineer creating an implementation plan.\n"
            f"TASK: {task}\n\n"
            f"CONTEXT (codebase index):\n{context}\n\n"
            "Produce a concise, ordered multi-step plan. Each step should name the "
            "file(s) to touch and the change to make. Keep it under 200 words."
        )
        try:
            content = self.rev.ask(user_message=prompt, system_prompt=self.rev.system_prompt)
            return str(content) if content else ""
        except Exception as exc:
            print(f"⚠️  Planning call encountered error: {exc}")
            return ""

    def _llm_decide(
        self,
        task: str,
        context: str,
        history: str,
        available_tools: str,
    ) -> Union[AgentAction, Dict[str, Any], None]:
        """
        Ask Revolver to pick the next tool action as JSON.
        Uses response_format with Schema Judge validation and auto-healing.
        """
        system_prompt = (
            "You are an autonomous SWE agent. Respond ONLY with a valid JSON object matching this schema:\n"
            '{"tool": "<tool_name>", "args": {...}, "reasoning": "<why>"}\n\n'
            f"Available tools:\n{available_tools}\n\n"
            "Rules:\n"
            "- If the task is complete, use tool 'done' with a summary.\n"
            "- Prefer read-only tools (list_files, read_file, search_code, find_files) first.\n"
            "- Before editing, read the file. Before running tests, read them.\n"
            "- All paths are relative to a repo. Use 'repo' field to pick a repo alias.\n"
            "- For run_command, set 'confirm': false only for read-only/test commands.\n"
        )

        user_content = (
            f"TASK: {task}\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"HISTORY (recent steps):\n{history}\n\n"
            "Choose the next single action. Respond with ONLY the JSON object."
        )

        try:
            raw_result = self.rev.ask(
                user_message=user_content,
                system_prompt=system_prompt,
                response_format=AgentAction if HAS_PYDANTIC else None,
            )
        except Exception as exc:
            print(f"⚠️  LLM decide call encountered error: {exc}")
            return None

        if not raw_result:
            return None

        if HAS_PYDANTIC and isinstance(raw_result, AgentAction):
            return raw_result

        # If raw_result is a dict
        if isinstance(raw_result, dict):
            if HAS_PYDANTIC:
                try:
                    return AgentAction(**raw_result)
                except Exception:
                    pass
            return raw_result

        # If raw_result is a string (e.g. if HAS_PYDANTIC is False or ask returned string)
        raw = self.rev.sanitize_draft(str(raw_result))
        raw = self._strip_json_fences(raw)
        try:
            data = json.loads(raw)
            if HAS_PYDANTIC:
                return AgentAction(**data)
            return data
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            # Fallback regex extraction if there's surrounding text
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                    if HAS_PYDANTIC:
                        return AgentAction(**data)
                    return data
                except Exception:
                    pass
            print(f"⚠️  Could not parse agent action JSON: {exc}")
            print(f"   Raw response: {raw[:300]}")
            return None

    @staticmethod
    def _strip_json_fences(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            nl = text.find("\n")
            if nl != -1:
                text = text[nl + 1 :]
            else:
                text = ""
        if text.rstrip().endswith("```"):
            nl = text.rfind("\n")
            if nl != -1:
                text = text[:nl]
            else:
                text = ""
        return text.strip()

    # -- Tool execution ---------------------------------------------------

    def _execute_action(
        self,
        action: Union[AgentAction, Dict[str, Any]],
    ) -> Tuple[bool, str, Optional[str]]:
        """
        Execute a single agent action. Returns (success, output, new_context_hint).
        """
        if isinstance(action, AgentAction):
            tool = action.tool
            args = action.args
            reasoning = action.reasoning
        elif isinstance(action, dict):
            tool = action.get("tool", "")
            args = action.get("args", {})
            reasoning = action.get("reasoning", "")
        else:
            tool = getattr(action, "tool", "")
            args = getattr(action, "args", {})
            reasoning = getattr(action, "reasoning", "")

        print(f"\n🔧 [Step {self.step}] {tool}")
        print(f"   Reasoning: {reasoning[:150]}")
        print(f"   Args: {json.dumps(args, ensure_ascii=False)[:200]}")

        repo_alias = args.get("repo", "primary")
        rel_path = args.get("path", "")

        try:
            if tool == "list_files":
                repo = self.workspace.get_repo(repo_alias)
                entries = repo.list_files(args.get("path", "."))
                return True, json.dumps(entries, indent=2), None

            if tool == "read_file":
                repo = self.workspace.get_repo(repo_alias)
                content = repo.read_file(rel_path)
                return True, content, None

            if tool == "search_code":
                results = self.workspace.search_code(args["query"], args.get("repo"))
                return True, json.dumps(results[:50], indent=2), None

            if tool == "find_files":
                results = self.workspace.find_files(args["pattern"], args.get("repo"))
                return True, json.dumps(results[:50], indent=2), None

            if tool == "write_file":
                repo = self.workspace.get_repo(repo_alias)
                content = args["content"]
                # Backup before write.
                self.workspace.snapshots.snapshot(self.workspace, repo_alias, rel_path)
                ok = repo.write_file(rel_path, content, confirm=not self.auto)
                return ok, f"write_file {rel_path}: {'ok' if ok else 'skipped'}", None

            if tool == "edit_file":
                repo = self.workspace.get_repo(repo_alias)
                # Backup before edit.
                self.workspace.snapshots.snapshot(self.workspace, repo_alias, rel_path)
                ok = repo.edit_file(
                    rel_path,
                    args["old_string"],
                    args["new_string"],
                    confirm=not self.auto,
                )
                return ok, f"edit_file {rel_path}: {'ok' if ok else 'skipped'}", None

            if tool == "delete_file":
                # Destructive: always require confirmation unless --auto AND user pre-approved.
                if not self.auto:
                    repo = self.workspace.get_repo(repo_alias)
                    if not confirm_action(f"DELETE {repo_alias}:{rel_path}? This cannot be undone."):
                        return False, "delete_file: cancelled by user", None
                repo = self.workspace.get_repo(repo_alias)
                self.workspace.snapshots.snapshot(self.workspace, repo_alias, rel_path)
                ok = repo.delete_file(rel_path, confirm=False)
                return ok, f"delete_file {rel_path}: {'ok' if ok else 'skipped'}", None

            if tool == "run_command":
                repo = self.workspace.get_repo(repo_alias)
                command = args["command"]
                # In auto mode, the LLM may request confirm=false for read-only commands.
                # However, git push always requires explicit user confirmation regardless
                # of --auto or the LLM's requested confirm value.
                is_git_push = "git push" in command
                if is_git_push:
                    confirm = True
                elif self.auto:
                    confirm = False
                else:
                    confirm = True
                code, out, err = repo.run_command(command, confirm=confirm)
                output = f"exit_code={code}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
                return code == 0, output, None

            if tool == "git_diff":
                repo = self.workspace.get_repo(repo_alias)
                code, out, err = repo.run_command("git diff", confirm=False)
                return code == 0, out or err, None

            if tool == "git_status":
                repo = self.workspace.get_repo(repo_alias)
                code, out, err = repo.run_command("git status", confirm=False)
                return code == 0, out or err, None

            if tool == "done":
                return True, f"DONE: {args.get('summary', 'Task complete')}", "done"

            return False, f"Unknown tool: {tool}", None

        except KeyError as exc:
            return False, f"Repo '{repo_alias}' not found: {exc}", None
        except Exception as exc:  # pragma: no cover - runtime errors
            return False, f"Error executing {tool}: {exc}", None

    # -- Verification -----------------------------------------------------

    def _verify(
        self,
        repo_alias: str,
        test_commands: Optional[List[str]] = None,
    ) -> Tuple[bool, str]:
        """Run verification commands (tests/linters/build) in a repo."""
        repo = self.workspace.get_repo(repo_alias)
        if not test_commands:
            test_commands = []
            root = repo.root

            has_revolver_test = (root / "test_revolver.py").exists()
            has_pytest_config = (root / "pytest.ini").exists() or (root / "pyproject.toml").exists()
            has_tests_dir = (root / "tests").is_dir() or (root / "test").is_dir()

            if has_revolver_test:
                test_commands.append("python -m unittest test_revolver.py -v")
            elif has_pytest_config or has_tests_dir:
                try:
                    import pytest  # noqa: F401
                    test_commands.append("python -m pytest -q")
                except ImportError:
                    test_commands.append("python -m unittest discover -v")

            pkg_json = root / "package.json"
            if pkg_json.exists():
                try:
                    pkg_data = json.loads(pkg_json.read_text(encoding="utf-8"))
                    if "scripts" in pkg_data and "test" in pkg_data["scripts"]:
                        test_commands.append("npm test")
                except Exception:
                    pass

        if not test_commands:
            return True, "No test commands detected or configured; verification passed."

        all_ok = True
        outputs: List[str] = []
        for cmd in test_commands:
            code, out, err = repo.run_command(cmd, confirm=not self.auto)
            outputs.append(f"=== {cmd} ===\n{out}\n{err}")
            if code != 0:
                all_ok = False
        return all_ok, "\n".join(outputs)

    # -- Main loop --------------------------------------------------------

    def run(
        self,
        task: str,
        test_commands: Optional[List[str]] = None,
        index_first: bool = True,
    ) -> bool:
        """
        Run the autonomous SWE loop.

        Returns True if the task completed successfully (done tool called
        and verification passed), False otherwise.
        """
        if index_first:
            print("📚 Indexing codebase...")
            self.workspace.index_all()
            print("   Index complete.")

        # Build compact context from indexes.
        context_parts: List[str] = []
        for alias, idx in self.workspace.repos.items():
            files = idx.index.get("files", {})
            code_files = [f for f, finfo in files.items() if finfo.get("is_code")]
            context_parts.append(
                f"Repo '{alias}': {len(files)} files, "
                f"{len(code_files)} code files. "
                f"Key symbols: {', '.join(list(idx.index.get('symbols', {}).keys())[:20])}"
            )
        context = "\n".join(context_parts)

        # Plan phase (heavy tier).
        print(_c("\n🎯 Plan phase — generating implementation plan...", "bright_cyan", "bold"))
        with Spinner("Planning with Revolver..."):
            plan = self._llm_plan(task, context)
        print(_c(f"📋 Plan:\n{plan}\n", "bright_yellow"))

        # Execute & verify loop.
        while self.step < self.max_steps:
            self.step += 1
            print(progress_bar(self.step, self.max_steps, label=f"Step {self.step}/{self.max_steps}"))

            # Build history summary.
            recent = self.history[-5:] if self.history else []
            history_text = "\n".join(
                f"  {h['step']}: {h['tool']} → {h['success']} | {h['output'][:120]}"
                for h in recent
            ) or "(none yet)"

            # Decide next action.
            action = self._llm_decide(task, context, history_text, json.dumps(self.TOOL_DESCRIPTIONS, indent=2))
            if action is None:
                print("⚠️  Agent produced no action. Stopping.")
                break

            # Execute.
            success, output, hint = self._execute_action(action)
            action_tool = (
                action.tool
                if isinstance(action, AgentAction)
                else (action.get("tool", "") if isinstance(action, dict) else getattr(action, "tool", ""))
            )
            self.history.append({
                "step": self.step,
                "tool": action_tool,
                "success": success,
                "output": output[:500],
            })

            if hint == "done":
                print(f"\n✅ Agent reports completion: {output}")
                # Run verification.
                repo_alias = (
                    action.args.get("repo", "primary")
                    if isinstance(action, AgentAction)
                    else (action.get("args", {}).get("repo", "primary") if isinstance(action, dict) else getattr(action, "args", {}).get("repo", "primary"))
                )
                ok, verify_out = self._verify(repo_alias, test_commands)
                print(f"\n🔍 Verification:\n{verify_out}")
                return ok

            if not success:
                print(f"   ⚠️  Action failed: {output[:200]}")
                # Self-fix: continue the loop; the agent sees the failure in history.
                if self.step >= self.max_steps:
                    print("❌ Max steps reached without completion.")
                    return False
                continue

            print(f"   ✅ Action succeeded.")
            # Periodically re-verify after meaningful edits.
            if action_tool in ("write_file", "edit_file", "delete_file"):
                repo_alias = (
                    action.args.get("repo", "primary")
                    if isinstance(action, AgentAction)
                    else (action.get("args", {}).get("repo", "primary") if isinstance(action, dict) else getattr(action, "args", {}).get("repo", "primary"))
                )
                ok, verify_out = self._verify(repo_alias, test_commands)
                if not ok:
                    print(f"   ⚠️  Verification failed:\n{verify_out[:500]}")
                    # Continue loop; agent can self-fix.
                else:
                    print("   ✅ Verification passed.")

        print(f"❌ Max steps ({self.max_steps}) reached without completion.")
        return False


# ---------------------------------------------------------------------------
# CLI command implementations
# ---------------------------------------------------------------------------

def cmd_agent_dispatch(args: argparse.Namespace) -> int:
    if getattr(args, "tui", False):
        return cmd_agent_tui(args)
    return cmd_agent(args)


def cmd_agent_tui(args: argparse.Namespace) -> int:
    """Run the interactive agent in full-screen TUI mode."""
    import builtins as _builtins
    os.environ["REVOLVER_REDUCED_MOTION"] = "1"
    workspace_root = Path(args.workspace).resolve() if args.workspace else Path.cwd()
    workspace = MultiRepoWorkspace(workspace_root)
    rev = build_revolver(race_mode=args.race_mode)
    tag_chambers_by_tier(rev)

    caps = get_caps()
    renderer = TUIRenderer(caps)
    orig_stdout = sys.stdout
    renderer.stream = orig_stdout
    # TUIRenderer writes to sys.stdout by default; point it to orig_stdout.
    # (Already set via stream attr; TUIRenderer.render uses sys.stdout though.)
    # Monkeypatch TUIRenderer to use orig_stdout.
    _orig_render = renderer.render
    def _render_to_orig(lines, force=False):
        old = sys.stdout
        sys.stdout = orig_stdout
        try:
            _orig_render(lines, force=force)
        finally:
            sys.stdout = old
    renderer.render = _render_to_orig  # type: ignore[assignment]

    lines: List[str] = []
    input_buf = [""]

    class TuiOut:
        def write(self, s):
            if not s:
                return 0
            # Ignore pure control sequences.
            stripped = s.replace("\r", "").replace("\n", "")
            if stripped == "" or all(c in "\x1b[0123456789;?KJHm" for c in stripped):
                return len(s)
            for part in s.split("\n"):
                if part != "" or s.endswith("\n"):
                    lines.append(part)
            return len(s)
        def flush(self):
            pass
        def isatty(self):
            return False
        def reconfigure(self, **kw):
            pass

    tui_out = TuiOut()

    def render():
        try:
            rows, cols = term_size(orig_stdout.fileno()) if orig_stdout.isatty() else (caps.rows, caps.cols)
        except Exception:
            rows, cols = caps.rows, caps.cols
        renderer.rows, renderer.cols = rows, cols
        sidebar_w = 20
        main_w = max(10, cols - sidebar_w - 1)
        # Sidebar: session list.
        sdir = Path.home() / ".revolver" / "sessions"
        try:
            sessions = sorted(p.stem for p in sdir.glob("*.txt"))
        except Exception:
            sessions = []
        left_lines = [_c(" Sessions ", "bright_cyan", "bold"), _c("─" * sidebar_w, "gray")]
        for s in sessions[: max(1, rows - 3)]:
            left_lines.append(" • " + s[: sidebar_w - 4])
        while len(left_lines) < rows:
            left_lines.append("")
        # Main column.
        visible = max(1, rows - 2)
        tail = lines[-visible:] if len(lines) > visible else list(lines)
        prompt_line = _c("🔫 > ", "bright_cyan", "bold") + input_buf[0]
        right_lines = list(tail) + [prompt_line]
        while len(right_lines) < rows:
            right_lines.append("")
        # Truncate right lines to main_w.
        trunc_right = []
        for rl in right_lines:
            if disp_width(rl) > main_w:
                trunc_right.append(truncate_disp(rl, main_w))
            else:
                trunc_right.append(rl)
        frame = []
        for i in range(rows):
            ll = left_lines[i] if i < len(left_lines) else ""
            rl = trunc_right[i] if i < len(trunc_right) else ""
            lp = ll + " " * max(0, sidebar_w - disp_width(ll))
            frame.append(lp + _c("│", "gray") + rl)
        renderer.render(frame)

    def tui_input(prompt=""):
        input_buf[0] = ""
        render()
        while True:
            key = renderer.read_key(0.05)
            if key is None:
                continue
            if key in ("\r", "\n"):
                val = input_buf[0]
                lines.append(_c("🔫 > ", "bright_cyan", "bold") + val)
                input_buf[0] = ""
                render()
                return val
            if key in ("\x7f", "\x08"):
                input_buf[0] = input_buf[0][:-1]
                render()
                continue
            if key == "\x03":
                raise KeyboardInterrupt
            if key == "\x04":
                raise EOFError
            if key and len(key) == 1 and key.isprintable():
                input_buf[0] += key
                render()
                continue
            # ignore other escape sequences

    # Save originals
    orig_print = _builtins.print
    orig_input = _builtins.input
    _builtins.print = lambda *a, **k: tui_out.write(" ".join(str(x) for x in a) + ("\n" if k.get("end", "\n") == "\n" else ""))
    _builtins.input = tui_input
    sys.stdout = tui_out

    renderer.enter_alt_screen()
    try:
        # Call the standard agent loop (it uses print/input which are patched).
        cmd_agent(args)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        sys.stdout = orig_stdout
        _builtins.print = orig_print
        _builtins.input = orig_input
        renderer.exit_alt_screen()
        orig_print("👋 Agent exited.")
    return 0


def cmd_agent(args: argparse.Namespace) -> int:
    """
    revolver agent — interactive coding agent with Revolver as its brain.

    The agent uses Revolver to generate responses and can inspect/create/edit
    files and run shell commands with explicit user confirmation.
    """
    workspace_root = Path(args.workspace).resolve() if args.workspace else Path.cwd()
    workspace = MultiRepoWorkspace(workspace_root)

    _ver = "1.4.1"
    try:
        import revolver as _r
        _ver = _r.__version__
    except Exception:
        pass
    print_banner({"Version": _ver, "Workspace": workspace.primary.root})
    print(_c("🤖 Revolver Agent — Interactive Mode", "bright_cyan", "bold"))
    print(_c(f"   Workspace: {workspace.primary.root}", "gray"))
    print(_c("   Commands: /help | /status | /budget | /clear | /diff | /swe <task> | /run <cmd> |", "gray"))
    print(_c("             /ls <path> | /read <path> | /write <path> | /edit <path> | /undo | /quit", "gray"))
    print()

    rev = build_revolver(race_mode=args.race_mode)
    tag_chambers_by_tier(rev)
    if not rev._chambers:
        print("⚠️  No chambers registered. Agent will have limited capability without API keys.")

    while True:
        try:
            user_input = input(_c("🔫 > ", "bright_cyan", "bold")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n" + _c("👋 Agent exited.", "bright_yellow", "bold"))
            return 0

        if not user_input:
            continue
        if user_input in ("/quit", "/exit", "quit", "exit"):
            print("👋 Agent exited.")
            return 0

        if user_input in ("/help", "help", "?"):
            print()
            print(_c("═" * 62, "bright_cyan", "bold"))
            print(_c("🤖 REVOLVER AGENT — INTERACTIVE COMMANDS", "bright_cyan", "bold"))
            print(_c("═" * 62, "bright_cyan", "bold"))
            print(_c("SWE & Coding:", "bright_yellow", "bold"))
            print("  /swe <task>                  Run autonomous plan → execute → verify loop")
            print("  /undo                        Undo last workspace file modification")
            print("  /diff [alias]                View git diff of repo (default: primary)")
            print("  /image <path>                Display an inline image (Kitty/iTerm2)")
            print("  /hyperlink <url> <text>       Print an OSC 8 hyperlink")
            print("  /session list|save|load|new   Manage chat sessions")
            print("  /run <cmd>                   Run shell command in workspace repo")
            print(_c("Workspace & Files:", "bright_yellow", "bold"))
            print("  /ls [alias:path]             List files in directory")
            print("  /read <alias:path>           Display file contents")
            print("  /write <alias:path>          Write/create file interactively")
            print("  /edit <alias:path>           Find and replace string in file")
            print("  /repo list                   List registered repositories")
            print("  /repo add <alias> <path>     Mount a new repository")
            print("  /repo remove <alias>         Unmount a repository")
            print(_c("Brain & Providers:", "bright_yellow", "bold"))
            print("  /status                      Show live chamber health, latency, & cost")
            print("  /budget                      Show current BudgetGuard spending & limits")
            print("  /discover                    Refresh models & discover new chambers")
            print("  /prune [--days N] [--apply]  Detect and prune dead model endpoints")
            print(_c("Session:", "bright_yellow", "bold"))
            print("  /clear                       Clear terminal screen")
            print("  /quit, /exit                 Exit interactive agent session")
            print("  <message>                    Send prompt directly to Revolver brain")
            print("  @path                       Inject file content into prompt (e.g. @src/main.py)")
            print("  /<partial>                  Fuzzy command palette")
            print(_c("═" * 62, "bright_cyan", "bold") + "\n")
            continue

        if user_input == "/status":
            cmd_status(argparse.Namespace(budget_limit=None))
            continue

        if user_input == "/budget":
            budget = rev.get_budget_status()
            print("\n💰 Budget Status:")
            if not budget.get("budget_configured"):
                print("   No budget configured. Run 'revolver budget --set-limit <USD>' to configure.")
            else:
                print(f"   Cycle    : {budget.get('cycle_type', 'N/A')}")
                print(f"   Limit    : ${budget.get('limit_usd', 0.0):.2f}")
                print(f"   Spent    : ${budget.get('spent_usd', 0.0):.4f}")
                print(f"   Remaining: ${budget.get('remaining_usd', 0.0):.4f}")
            print()
            continue

        if user_input == "/clear":
            os.system("cls" if os.name == "nt" else "clear")
            continue

        if user_input == "/diff" or user_input.startswith("/diff "):
            parts = user_input.split()
            alias = parts[1] if len(parts) > 1 else "primary"
            try:
                repo = workspace.get_repo(alias)
                code, out, err = repo.run_command("git diff", confirm=False)
                if out:
                    print(f"\n--- [{alias}] git diff ---")
                    print(colorize_git_diff(out, get_caps()))
                    print("--- end diff ---\n")
                elif err:
                    print(f"⚠️ {err}")
                else:
                    print(f"   [{alias}] Working tree clean (no uncommitted changes).")
            except KeyError as exc:
                print(f"❌ {exc}")
            continue

        if user_input.startswith("/image "):
            path = user_input[7:].strip()
            print(inline_image(path, get_caps()))
            continue

        if user_input.startswith("/hyperlink "):
            parts = user_input[11:].strip().split(None, 1)
            if len(parts) == 2:
                print(hyperlink(parts[1], parts[0], get_caps()))
            else:
                print("   Usage: /hyperlink <url> <text>")
            continue

        if user_input.startswith("/session"):
            parts = user_input.split()
            sub = parts[1] if len(parts) > 1 else "list"
            sdir = Path.home() / ".revolver" / "sessions"
            sdir.mkdir(parents=True, exist_ok=True)
            if sub == "list":
                names = sorted(p.stem for p in sdir.glob("*.txt"))
                print("   Sessions: " + (", ".join(names) if names else "(none)"))
            elif sub == "save" and len(parts) > 2:
                name = parts[2]
                # Save current scrollback? In normal mode, no scrollback buffer.
                # Save a placeholder marker file.
                (sdir / (name + ".txt")).write_text("saved", encoding="utf-8")
                print(f"   Session '{name}' saved.")
            elif sub == "load" and len(parts) > 2:
                name = parts[2]
                p = sdir / (name + ".txt")
                if p.exists():
                    print(f"   Session '{name}' loaded.")
                else:
                    print(f"   Session '{name}' not found.")
            elif sub == "new":
                print("   New session started.")
            else:
                print("   Usage: /session list | save <name> | load <name> | new")
            continue

        # --- Repo management ---
        if user_input.startswith("/repo "):
            parts = user_input[6:].strip().split()
            if not parts:
                print("   Usage: /repo add <alias> <path> | /repo list | /repo remove <alias>")
                continue
            sub = parts[0]
            if sub == "list":
                for alias in workspace.repos:
                    repo = workspace.repos[alias]
                    print(f"   • {alias} → {repo.root}")
            elif sub == "add" and len(parts) == 3:
                workspace.add_repo(parts[1], parts[2])
            elif sub == "remove" and len(parts) == 2:
                workspace.remove_repo(parts[1])
            else:
                print("   Usage: /repo add <alias> <path> | /repo list | /repo remove <alias>")
            continue

        if user_input == "/undo":
            workspace.snapshots.undo_last(workspace)
            continue

        # --- File system slash commands ---
        if user_input.startswith("/ls "):
            spec = user_input[4:].strip()
            alias, rel_path = workspace.resolve_repo_path(spec)
            try:
                repo = workspace.get_repo(alias)
                entries = repo.list_files(rel_path)
                if not entries:
                    print("   (empty or not found)")
                for e in entries:
                    marker = "📁" if e["is_dir"] else "📄"
                    print(f"   {marker} [{alias}] {e['path']}")
            except KeyError as exc:
                print(f"❌ {exc}")
            continue

        if user_input.startswith("/read "):
            spec = user_input[6:].strip()
            alias, rel_path = workspace.resolve_repo_path(spec)
            try:
                repo = workspace.get_repo(alias)
                # Inline image display for image files.
                if rel_path.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp")):
                    full_path = str(repo.root / rel_path)
                    print(inline_image(full_path, get_caps()))
                    continue
                content = repo.read_file(rel_path)
                highlighted = syntax_highlight(content, _detect_lang(rel_path), get_caps())
                print(f"\n--- [{alias}] {rel_path} ---")
                print(highlighted)
                print(f"--- end ---\n")
            except Exception as exc:
                print(f"❌ {exc}")
            continue

        if user_input.startswith("/write "):
            spec = user_input[7:].strip()
            alias, rel_path = workspace.resolve_repo_path(spec)
            print(f"   Enter content for [{alias}] {rel_path}. Type /end on its own line to finish.")
            lines = []
            while True:
                try:
                    line = input("   ")
                except (EOFError, KeyboardInterrupt):
                    print("\n❌ Cancelled.")
                    break
                if line.strip() == "/end":
                    break
                lines.append(line)
            content = "\n".join(lines)
            workspace.get_repo(alias).write_file(rel_path, content)
            continue

        if user_input.startswith("/edit "):
            spec = user_input[6:].strip()
            alias, rel_path = workspace.resolve_repo_path(spec)
            print(f"   Enter old string for [{alias}] {rel_path} (type /end on its own line to finish):")
            old_lines = []
            while True:
                try:
                    line = input("   ")
                except (EOFError, KeyboardInterrupt):
                    print("\n❌ Cancelled.")
                    break
                if line.strip() == "/end":
                    break
                old_lines.append(line)
            old_string = "\n".join(old_lines)

            print("   Enter new string (type /end on its own line to finish):")
            new_lines = []
            while True:
                try:
                    line = input("   ")
                except (EOFError, KeyboardInterrupt):
                    print("\n❌ Cancelled.")
                    break
                if line.strip() == "/end":
                    break
                new_lines.append(line)
            new_string = "\n".join(new_lines)
            workspace.get_repo(alias).edit_file(rel_path, old_string, new_string)
            continue

        if user_input.startswith("/run "):
            command = user_input[5:].strip()
            # Default to primary repo; command runs in its cwd.
            repo = workspace.get_repo("primary")
            code, out, err = repo.run_command(command, confirm=not args.auto)
            if out:
                print(out)
            if err:
                print(err, file=sys.stderr)
            print(f"   (exit code: {code})")
            continue

        if user_input.startswith("/build "):
            parts = user_input[7:].strip().split()
            if not parts:
                print("   Usage: /build <project_name> [python-bot|python-script|web-app|cli-app]")
                continue
            name = parts[0]
            ptype = parts[1] if len(parts) > 1 else "python-bot"
            if ptype not in PROJECT_TEMPLATES:
                print(f"   Unknown project type: {ptype}. Options: {', '.join(PROJECT_TEMPLATES)}")
                continue
            wire = confirm_action("Wire Revolver System as the project's AI brain", default=False)
            scaffold_project(workspace.primary, name, ptype, wire)
            continue

        if user_input.startswith("/swe ") or user_input == "/swe":
            task = user_input[5:].strip() if user_input.startswith("/swe ") else ""
            if not task:
                task = input("   Enter SWE task description: ").strip()
            if not task:
                print("   ❌ No task provided.")
                continue
            auto = args.auto or confirm_action("Run in auto-approve mode?", default=False)
            agent = SWEAgent(workspace, rev, max_steps=args.max_steps, auto=auto)
            test_cmds = args.test_cmd.split(",") if args.test_cmd else None
            success = agent.run(task, test_commands=test_cmds)
            print(f"\n{'✅ SWE task completed.' if success else '❌ SWE task did not complete.'}")
            continue

        if user_input.startswith("/discover") or user_input == "/discover":
            cfg = load_config()
            targets = gather_discovery_targets(cfg)
            if not targets:
                print("   No configured providers. Set env vars or ~/.revolver/config.json first.")
                continue
            print("   (discovering providers...)")
            for target in targets:
                try:
                    rev.refresh_provider(
                        target["provider"], target["api_key"], base_url=target["base_url"],
                    )
                    print(f"   • refreshed '{target['provider']}'")
                except Exception as exc:
                    print(f"   ❌ {target['provider']}: {exc}")
            tag_chambers_by_tier(rev)
            active = [c for c in rev.get_status() if not c.get("pruned")]
            print(f"   Active chambers: {len(active)}")
            continue

        if user_input.startswith("/prune"):
            parts = user_input.split()
            apply = "--apply" in parts
            force = "--force" in parts
            days = DEFAULT_MAX_DOWN_DAYS
            if "--days" in parts:
                try:
                    days = int(parts[parts.index("--days") + 1])
                except (IndexError, ValueError):
                    print("   Usage: /prune [--days N] [--force] [--apply]")
                    continue
            mode = "APPLY" if apply else "DRY-RUN"
            print(f"   (pruning dead models — {mode})")
            result = rev.prune_dead_models(max_down_days=days, force=force, apply=apply)
            pruned = result.get("pruned", [])
            if not pruned:
                print("   No dead chambers detected.")
            else:
                for ev in result.get("events", []):
                    print(f"   • {ev['name']} — {ev['reason']}")
                if apply:
                    rep = rev.replace_pruned_with_healthy(apply=True)
                    added = rep.get("added", [])
                    print(f"   ♻️  Healthy replacements added: {len(added)}")
                    for name in added:
                        print(f"      + {name}")
                    tag_chambers_by_tier(rev)
                else:
                    print(f"   (dry-run) {len(pruned)} would be pruned. Use /prune --apply to execute.")
            continue

        # --- @file references: inject file content into the prompt ---
        if "@" in user_input:
            user_input = resolve_at_files(user_input, workspace)

        # --- Command palette: fuzzy filter slash commands ---
        if user_input.startswith("/") and not user_input.split()[:1][0] in (
            "/help", "/status", "/budget", "/clear", "/diff", "/swe", "/run", "/ls",
            "/read", "/write", "/edit", "/repo", "/undo", "/discover", "/prune", "/build", "/quit", "/exit",
        ):
            # Show fuzzy suggestions.
            _cmds = [
                ("/help", "Show commands"), ("/status", "Chamber status"),
                ("/budget", "Budget status"), ("/diff", "Git diff"), ("/swe", "Run SWE agent"),
                ("/run", "Run shell cmd"), ("/ls", "List files"), ("/read", "Read file"),
                ("/write", "Write file"), ("/edit", "Edit file"), ("/repo", "Manage repos"),
                ("/undo", "Undo last change"), ("/discover", "Discover providers"),
                ("/prune", "Prune dead models"), ("/quit", "Exit"),
            ]
            q = user_input[1:].strip()
            suggestions = command_palette(_cmds, q)
            if suggestions:
                print(_c("Command palette:", "bright_cyan", "bold"))
                for name, desc in suggestions[:8]:
                    print(f"  {_c(name, 'bright_yellow')}  {_c(desc, 'gray')}")
                print()
            continue

        # --- Natural language: use Revolver as the brain ---
        try:
            with Spinner("Thinking with Revolver..."):
                reply = rev.ask(user_input)
        except BudgetExceeded as exc:
            print(_c(f"⚠️  Budget exhausted: {exc}", "bright_red", "bold"))
            for opt in exc.options:
                print(f"      {_c('•', 'bright_yellow')} {opt['label']} ({opt['action']})")
            continue
        except Exception as exc:
            print(_c(f"❌ Revolver error: {exc}", "bright_red"))
            continue

        type_text(_c("🤖 ", "bright_cyan", "bold") + str(reply))
        print()


def cmd_swe(args: argparse.Namespace) -> int:
    """
    revolver swe — autonomous SWE agent (non-interactive).

    Runs the plan → execute → verify loop on a given task.
    """
    workspace_root = Path(args.workspace).resolve() if args.workspace else Path.cwd()
    workspace = MultiRepoWorkspace(workspace_root)

    # Add any --repo aliases.
    for repo_spec in args.repo:
        if "=" in repo_spec:
            alias, path = repo_spec.split("=", 1)
            workspace.add_repo(alias.strip(), path.strip())
        else:
            print(f"❌ Invalid --repo format: {repo_spec} (expected alias=path)")
            return 1

    rev = build_revolver(race_mode=args.race_mode)
    tag_chambers_by_tier(rev)

    agent = SWEAgent(workspace, rev, max_steps=args.max_steps, auto=args.auto)
    test_cmds = args.test_cmd.split(",") if args.test_cmd else None

    print_banner()
    print(_c("🚀 Revolver SWE Agent — Autonomous Mode", "bright_cyan", "bold"))
    print(_c(f"   Task: {args.task}", "bright_yellow"))
    print(_c(f"   Workspace: {workspace.primary.root}", "gray"))
    print(_c(f"   Max steps: {args.max_steps} | Auto: {args.auto}", "gray"))
    if args.repo:
        print(f"   Repos: {', '.join(workspace.repos.keys())}")

    success = agent.run(args.task, test_commands=test_cmds)
    print(f"\n{'✅ SWE task completed successfully.' if success else '❌ SWE task did not complete.'}")
    return 0 if success else 1


def cmd_build(args: argparse.Namespace) -> int:
    """
    revolver build — scaffold a new project powered by Revolver.

    Non-interactive variant of agent project creation. Useful for scripting.
    """
    name = args.name
    ptype = args.type
    if ptype not in PROJECT_TEMPLATES:
        print(f"❌ Unknown project type: {ptype}")
        print(f"   Options: {', '.join(PROJECT_TEMPLATES)}")
        return 1

    workspace = MultiRepoWorkspace(Path.cwd())
    wire = args.wire_revolver or (
        not args.yes and confirm_action("Wire Revolver System as the project's AI brain", default=False)
    )

    project_dir = scaffold_project(workspace.primary, name, ptype, wire)
    print(f"\n🎉 Project created at: {project_dir}")
    print("   Next steps:")
    print(f"     cd {project_dir}")
    print("     pip install -r requirements.txt")
    return 0


# ---------------------------------------------------------------------------
# Project scaffolding (BYOK templates, no hardcoded keys)
# ---------------------------------------------------------------------------

PROJECT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "python-bot": {
        "main.py": '''"""
{project_name} — AI bot powered by Revolver System.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from revolver import Revolver


def build_bot() -> Revolver:
    rev = Revolver(
        system_prompt="You are a helpful AI assistant.",
        race_mode="hedged",
    )
    # Auto-load API keys from environment variables (BYOK — no hardcoded keys).
    for provider in ("groq", "gemini", "openrouter", "openai"):
        key = os.environ.get(f"{provider.upper()}_API_KEY", "")
        if key:
            rev.add_provider(provider=provider, api_key=key)
    return rev


def main():
    rev = build_bot()
    print("🤖 Bot ready. Type your message (Ctrl+C to exit).")
    while True:
        try:
            user = input("> ")
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break
        if not user.strip():
            continue
        try:
            reply = rev.ask(user)
            print(f"🤖 {reply}")
        except Exception as exc:
            print(f"❌ Error: {exc}")


if __name__ == "__main__":
    main()
''',
        "requirements.txt": "revolver-system\nrequests>=2.28.0\nhttpx>=0.25.0\n",
        "README.md": "# {project_name}\n\nAI bot powered by Revolver System.\n",
    },
    "python-script": {
        "script.py": '''"""
{project_name} — Standalone script powered by Revolver System.
"""
import os
from revolver import Revolver


def main():
    rev = Revolver(system_prompt="You are a helpful assistant.")
    # Auto-load API keys from environment variables (BYOK).
    key = os.environ.get("GROQ_API_KEY", "")
    if key:
        rev.add_provider("groq", api_key=key)
    reply = rev.ask("Hello from {project_name}!")
    print(reply)


if __name__ == "__main__":
    main()
''',
        "requirements.txt": "revolver-system\nrequests>=2.28.0\nhttpx>=0.25.0\n",
        "README.md": "# {project_name}\n\nStandalone script using Revolver System.\n",
    },
    "web-app": {
        "main.py": '''"""
{project_name} — FastAPI web app powered by Revolver System.
"""
import os
from fastapi import FastAPI
from pydantic import BaseModel
from revolver import Revolver

app = FastAPI(title="{project_name}")
rev = Revolver(system_prompt="You are a helpful AI assistant.")
# Auto-load API keys from environment variables (BYOK).
key = os.environ.get("GROQ_API_KEY", "")
if key:
    rev.add_provider("groq", api_key=key)


class AskRequest(BaseModel):
    message: str


@app.post("/ask")
def ask(req: AskRequest):
    reply = rev.ask(req.message)
    return {"reply": reply}


@app.get("/status")
def status():
    return {"chambers": rev.get_status()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
''',
        "requirements.txt": "revolver-system\nfastapi\nuvicorn\npydantic\nrequests>=2.28.0\nhttpx>=0.25.0\n",
        "README.md": "# {project_name}\n\nFastAPI web app powered by Revolver System.\n",
    },
    "cli-app": {
        "main.py": '''"""
{project_name} — CLI app powered by Revolver System.
"""
import argparse
import os
from revolver import Revolver


def main():
    parser = argparse.ArgumentParser(description="{project_name}")
    parser.add_argument("message", help="Message to send to Revolver")
    parser.add_argument("--provider", default="groq", help="Provider to use")
    args = parser.parse_args()

    rev = Revolver()
    # Auto-load API key from environment variable (BYOK).
    env_var = f"{args.provider.upper()}_API_KEY"
    key = os.environ.get(env_var, "")
    if key:
        rev.add_provider(args.provider, api_key=key)
    reply = rev.ask(args.message)
    print(reply)


if __name__ == "__main__":
    main()
''',
        "requirements.txt": "revolver-system\nrequests>=2.28.0\nhttpx>=0.25.0\n",
        "README.md": "# {project_name}\n\nCLI app powered by Revolver System.\n",
    },
}


def render_template(content: str, project_name: str, provider: str = "groq") -> str:
    """Replace {project_name} and {provider} placeholders in template content."""
    return content.replace("{project_name}", project_name).replace("{provider}", provider)


def scaffold_project(
    workspace: Any,
    project_name: str,
    project_type: str,
    wire_revolver: bool,
) -> Path:
    """
    Create a new project directory with scaffold files.

    If wire_revolver is True, copies revolver.py into the project.
    """
    # workspace may be AgentWorkspace (legacy) or RepoHandle (new).
    root = workspace.root if hasattr(workspace, "root") else workspace
    project_dir = root / project_name
    project_dir.mkdir(parents=True, exist_ok=True)

    templates = PROJECT_TEMPLATES[project_type]

    for filename, template_content in templates.items():
        rendered = render_template(template_content, project_name)
        (project_dir / filename).write_text(rendered, encoding="utf-8")
        print(f"✅ Created: {project_dir / filename}")

    revolver_source = Path(__file__).resolve().parent / "revolver.py"
    if wire_revolver and revolver_source.exists():
        dest = project_dir / "revolver.py"
        shutil.copy2(revolver_source, dest)
        print(f"✅ Copied revolver.py into project: {dest}")
        print("✅ Revolver System wired as the project's AI brain.")
    elif wire_revolver:
        print("⚠️  revolver.py not found next to this CLI; skipping auto-wire.")

    return project_dir


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="revolver",
        description="Revolver System — Full Autonomous SWE & Multi-Repo Agent (Linux & Windows)",
    )
    parser.add_argument("--no-color", action="store_true", help="Disable colored output")
    parser.add_argument("--no-animate", action="store_true", help="Disable animations")
    parser.add_argument("--plain", action="store_true", help="Plain text only (no borders/glyphs)")
    parser.add_argument("--ascii", action="store_true", help="Force ASCII glyphs")
    parser.add_argument("--screen-reader", action="store_true", help="Accessibility mode: linear text, no animation")
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # --- ask ---
    p_ask = sub.add_parser("ask", help="Send a prompt directly to Revolver (supports pipes & streaming)")
    p_ask.add_argument("prompt", nargs="?", default=None, help="User prompt (or piped from stdin)")
    p_ask.add_argument("--stream", action="store_true", help="Stream response tokens in real-time (TTFT race)")
    p_ask.add_argument("--system", default=None, help="Custom system prompt")
    p_ask.add_argument("--race-mode", choices=["hedged", "concurrent"], default="hedged", help="Race mode")
    p_ask.add_argument("--tier", choices=["sprint", "heavy"], default=None, help="Filter chambers to sprint or heavy tier")
    p_ask.add_argument("--no-stdin", action="store_true", help="Do not read from stdin")
    p_ask.set_defaults(func=cmd_ask)

    # --- status ---
    p_status = sub.add_parser("status", help="Show chamber health, latency, cost")
    p_status.add_argument("--budget-limit", type=float, default=None, help="Optional budget limit for this check")
    p_status.set_defaults(func=cmd_status)

    p_dashboard = sub.add_parser("dashboard", help="Animated dashboard of chambers, metrics, and budget")
    p_dashboard.add_argument("--budget-limit", type=float, default=None, help="Optional budget limit for this check")
    p_dashboard.set_defaults(func=cmd_dashboard)

    p_tui = sub.add_parser("tui", help="Full-screen TUI demo (alternate screen, cell diff, sync output)")
    p_tui.set_defaults(func=cmd_tui)

    p_theme = sub.add_parser("theme", help="Show/create ~/.revolver/theme.json")
    p_theme.set_defaults(func=cmd_theme)

    p_kb = sub.add_parser("keybindings", help="Show/create ~/.revolver/keybindings.json")
    p_kb.set_defaults(func=cmd_keybindings)

    # --- budget ---
    p_budget = sub.add_parser("budget", help="View / configure on-device budget guard")
    p_budget.add_argument("--set-limit", type=float, default=None, help="Set spending limit (USD)")
    p_budget.add_argument("--cycle", choices=["monthly", "yearly", "custom"], default="monthly", help="Budget cycle")
    p_budget.add_argument("--mark-paid", nargs=3, metavar=("NAME", "PROMPT_RATE", "COMPLETION_RATE"), help="Mark a chamber as paid")
    p_budget.add_argument("--mark-free", metavar="NAME", help="Mark a chamber as free")
    p_budget.set_defaults(func=cmd_budget)

    # --- test ---
    p_test = sub.add_parser("test", help="Run the built-in test suite")
    p_test.set_defaults(func=cmd_test)

    # --- discover ---
    p_discover = sub.add_parser("discover", help="Auto-detect providers, fetch models, build chambers")
    p_discover.add_argument("--provider", default=None, help="Explicit provider name (overrides auto-detect)")
    p_discover.add_argument("--api-key", default=None, help="API key for --provider")
    p_discover.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base_url")
    p_discover.add_argument("--tier", choices=["sprint", "heavy"], default=None, help="Force a tier for discovered chambers")
    p_discover.add_argument("--no-cache", action="store_true", help="Bypass the local models cache")
    p_discover.add_argument("--force", action="store_true", help="Force a fresh discovery (refresh cache)")
    p_discover.set_defaults(func=cmd_discover)

    # --- prune ---
    p_prune = sub.add_parser("prune", help="Prune dead models and replace with healthy chambers")
    p_prune.add_argument("--days", type=int, default=DEFAULT_MAX_DOWN_DAYS, help="Max consecutive down days before pruning")
    p_prune.add_argument("--force", action="store_true", help="Prune any chamber with an outage regardless of thresholds")
    p_prune.add_argument("--apply", action="store_true", help="Apply pruning + replacement (default is dry-run)")
    p_prune.add_argument("--no-cache", action="store_true", help="Bypass the local models cache during replacement")
    p_prune.set_defaults(func=cmd_prune)

    # --- agent ---
    p_agent = sub.add_parser("agent", help="Interactive coding agent (Revolver as brain)")
    p_agent.add_argument("--workspace", default=".", help="Workspace directory (default: current dir)")
    p_agent.add_argument("--race-mode", choices=["hedged", "concurrent"], default="hedged", help="Race mode")
    p_agent.add_argument("--auto", action="store_true", help="Auto-approve safe workspace edits & read-only/test commands")
    p_agent.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Max SWE agent steps")
    p_agent.add_argument("--test-cmd", default=None, help="Comma-separated verification commands (e.g. 'pytest,python -m unittest')")
    p_agent.add_argument("--tui", action="store_true", help="Run agent in full-screen TUI mode")
    p_agent.set_defaults(func=cmd_agent_dispatch)

    # --- swe ---
    p_swe = sub.add_parser("swe", help="Autonomous SWE agent (plan → execute → verify loop)")
    p_swe.add_argument("task", help="SWE task description")
    p_swe.add_argument("--workspace", default=".", help="Workspace directory (default: current dir)")
    p_swe.add_argument("--repo", action="append", default=[], help="Additional repo: alias=path (repeatable)")
    p_swe.add_argument("--race-mode", choices=["hedged", "concurrent"], default="hedged", help="Race mode")
    p_swe.add_argument("--auto", action="store_true", help="Auto-approve safe workspace edits & read-only/test commands")
    p_swe.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Max SWE agent steps")
    p_swe.add_argument("--test-cmd", default=None, help="Comma-separated verification commands")
    p_swe.set_defaults(func=cmd_swe)

    # --- build ---
    p_build = sub.add_parser("build", help="Scaffold a new project")
    p_build.add_argument("name", help="Project name")
    p_build.add_argument("--type", choices=list(PROJECT_TYPES.keys()), default="python-bot", help="Project type")
    p_build.add_argument("--wire-revolver", action="store_true", help="Wire Revolver into the project (skip prompt)")
    p_build.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompts")
    p_build.set_defaults(func=cmd_build)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    harden_streams()
    plain = getattr(args, "plain", False)
    ascii_only = getattr(args, "ascii", False) or plain
    sr = getattr(args, "screen_reader", False)
    set_ui(color=not getattr(args, "no_color", False) and not plain,
           animate=not getattr(args, "no_animate", False) and not plain and not sr,
           ascii_only=ascii_only,
           screen_reader=sr)
    if getattr(args, "no_color", False):
        set_ui(animate=False)

    if not args.command:
        print_banner()
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
