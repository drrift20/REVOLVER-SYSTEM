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
# Adaptive capability detection (color depth, Unicode, size, motion, glyphs)
# ---------------------------------------------------------------------------

# Color depth tiers (bits), mirroring node's getColorDepth.
COL_NONE, COL_16, COL_256, COL_TRUE = 0, 4, 8, 24

# Glyph sets: same shape across tiers so layout never shifts when degrading.
GLYPH_SETS: Dict[str, Dict[str, str]] = {
    "ascii": {
        "hline": "-", "vline": "|", "tl": "+", "tr": "+", "bl": "+", "br": "+",
        "ml": "+", "mr": "+",
        "bar": "#", "spark": "._-=", "ok": "ok", "fail": "x", "spin": "|/-\\",
        "dot": "*", "arrow": "->", "ellipsis": "...",
    },
    "unicode": {
        "hline": "─", "vline": "│", "tl": "╭", "tr": "╮", "bl": "╰", "br": "╯",
        "ml": "├", "mr": "┤",
        "bar": "█", "spark": "▁▂▃▄▅▆▇█", "ok": "✔", "fail": "✘", "spin": "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏",
        "dot": "●", "arrow": "→", "ellipsis": "…",
    },
}


def _env_val(name: str) -> Optional[str]:
    v = os.environ.get(name)
    return v if v else None


def is_dumb_terminal() -> bool:
    t = (_env_val("TERM") or "").strip().lower()
    return t in ("dumb", "unknown", "")


def enable_windows_vt(fd: int = 1) -> bool:
    """Try to enable ANSI processing on legacy Windows consoles."""
    if os.name != "nt":
        return True
    try:
        import ctypes
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        h = k32.GetStdHandle(-10 if fd == 0 else -11)
        mode = ctypes.c_uint32()
        if not k32.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        ENABLE_VT = 0x0004
        return bool(k32.SetConsoleMode(h, mode.value | ENABLE_VT))
    except Exception:
        return False


def terminfo_colors(fd: int) -> Optional[int]:
    try:
        curses.setupterm(fd=fd)
    except (curses.error, OSError, ValueError):
        return None
    n = curses.tigetnum("colors")
    return n if (n and n > 0) else None


def detect_color_depth(stream: Any, color_flag: str = "auto") -> int:
    """Resolve color depth: user intent > env > heuristics."""
    if color_flag == "never":
        return COL_NONE
    forced = color_flag == "always" or bool(_env_val("FORCE_COLOR")) or bool(_env_val("CLICOLOR_FORCE"))
    if forced:
        v = (_env_val("FORCE_COLOR") or "").lower()
        return {"0": COL_NONE, "1": COL_16, "2": COL_256, "3": COL_TRUE}.get(v, COL_TRUE)
    # NO_COLOR: present AND non-empty suppresses added color only.
    if _env_val("NO_COLOR") is not None:
        return COL_NONE
    if is_dumb_terminal() and not _env_val("COLORTERM"):
        return COL_NONE
    try:
        if not stream.isatty():
            return COL_NONE
    except Exception:
        return COL_NONE
    if os.name == "nt" and not enable_windows_vt(stream.fileno()):
        return COL_NONE
    ct = (_env_val("COLORTERM") or "").lower()
    term = (_env_val("TERM") or "").lower()
    if ct in ("truecolor", "24bit", "16m"):
        return COL_TRUE
    if term.endswith(("-direct", "-truecolor")) or term in ("xterm-kitty", "wezterm", "alacritty", "foot"):
        return COL_TRUE
    try:
        n = terminfo_colors(stream.fileno())
    except (ValueError, Exception):
        n = None
    if n is None:
        n = 256 if "256color" in term else (16 if term else 0)
    if n >= 256:
        # Only claim truecolor if terminfo advertises RGB (rare).
        try:
            curses.setupterm(fd=stream.fileno())
            if curses.tigetflag("RGB") == 1:
                return COL_TRUE
        except Exception:
            pass
        return COL_256
    return COL_16 if n >= 8 else COL_NONE


def unicode_ok(stream: Any) -> bool:
    if os.name == "nt":
        return True
    enc = (getattr(stream, "encoding", None) or locale.getpreferredencoding(False) or "").lower()
    norm = enc.replace("-", "").replace("_", "")
    return norm in ("utf8", "utf8mb4", "utf16", "utf32")


def cell_width(ch: str) -> int:
    """Approximate display width (stdlib has no wcwidth)."""
    if unicodedata.combining(ch) or ch in "\u200b\u200d\ufe0f":
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    cp = ord(ch)
    if 0x1F300 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF:
        return 2
    return 1


def disp_width(s: str) -> int:
    # Strip ANSI escapes first.
    plain = re.sub(r"\033\[[0-9;]*m", "", s)
    return sum(cell_width(c) for c in plain)


def truncate_disp(s: str, limit: int, ellipsis: str = "…") -> str:
    plain = re.sub(r"\033\[[0-9;]*m", "", s)
    if disp_width(plain) <= limit:
        return s
    # Work on plain text, then return truncated plain (color lost, acceptable for truncation).
    out: List[str] = []
    w = 0
    budget = max(0, limit - cell_width(ellipsis))
    for ch in plain:
        cw = cell_width(ch)
        if w + cw > budget:
            break
        out.append(ch)
        w += cw
    return "".join(out) + ellipsis


def term_size(fd: int = 1, fallback: Tuple[int, int] = (80, 24)) -> Tuple[int, int]:
    try:
        size = os.get_terminal_size(fd)
        cols, rows = size.columns, size.lines
    except (OSError, ValueError):
        size = shutil.get_terminal_size(fallback)
        cols, rows = size.columns, size.lines
    return (cols or fallback[0], rows or fallback[1])


def motion_allowed(flag: Optional[bool] = None) -> bool:
    if flag is not None:
        return bool(flag)
    if _env_val("NO_ANIMATION") or _env_val("REDUCE_MOTION"):
        return False
    if _env_val("CI") or _env_val("CONTINUOUS_INTEGRATION"):
        return False
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


def screen_reader_mode() -> bool:
    return bool(_env_val("INK_SCREEN_READER") or _env_val("SCREEN_READER") or _env_val("ACCESSIBILITY"))


class Caps:
    """Detected terminal capabilities."""
    def __init__(self, stream: Any = None, color_flag: str = "auto",
                 ascii_only: bool = False, nerd_font: bool = False,
                 motion_flag: Optional[bool] = None):
        self.stream = stream if stream is not None else sys.stdout
        self.color_depth = detect_color_depth(self.stream, color_flag)
        self.unicode = unicode_ok(self.stream)
        if ascii_only or not self.unicode:
            self.glyph_tier = "ascii"
        elif nerd_font:
            self.glyph_tier = "nerdfont"
        else:
            self.glyph_tier = "unicode"
        self.glyphs = GLYPH_SETS[self.glyph_tier]
        try:
            self.cols, self.rows = term_size(self.stream.fileno())
        except Exception:
            self.cols, self.rows = term_size()
        try:
            self.tty = bool(self.stream.isatty())
        except Exception:
            self.tty = False
        self.motion = motion_allowed(motion_flag) and self.tty
        self.screen_reader = screen_reader_mode()
        if self.screen_reader:
            self.motion = False
            self.glyph_tier = "ascii"
            self.glyphs = GLYPH_SETS["ascii"]

    def describe(self) -> str:
        return (f"color={self.color_depth}bit unicode={self.unicode} glyphs={self.glyph_tier} "
                f"size={self.cols}x{self.rows} motion={self.motion} sr={self.screen_reader}")


# Color quantization: RGB -> 256 (6x6x6 cube) or 16.
_CUBE = [0, 95, 135, 175, 215, 255]
_ANSI16 = [
    (0, 0, 0), (205, 0, 0), (0, 205, 0), (205, 205, 0),
    (0, 0, 238), (205, 0, 205), (0, 205, 205), (229, 229, 229),
    (127, 127, 127), (255, 0, 0), (0, 255, 0), (255, 255, 0),
    (92, 92, 255), (255, 0, 255), (0, 255, 255), (255, 255, 255),
]


def _nearest_rgb(rgb: Tuple[int, int, int], palette: List[Tuple[int, int, int]]) -> int:
    r, g, b = rgb
    best = 0
    best_d = 10 ** 9
    for i, (pr, pg, pb) in enumerate(palette):
        d = (pr - r) ** 2 + (pg - g) ** 2 + (pb - b) ** 2
        if d < best_d:
            best_d = d
            best = i
    return best


def _rgb_to_256(rgb: Tuple[int, int, int]) -> int:
    r, g, b = rgb
    def q(v: int) -> int:
        return min(range(6), key=lambda i: abs(_CUBE[i] - v))
    cube_idx = 16 + 36 * q(r) + 6 * q(g) + q(b)
    gray_avg = (r + g + b) // 3
    gray_idx = min(range(24), key=lambda i: abs(8 + 10 * i - gray_avg))
    gray_code = 232 + gray_idx
    # Compare error.
    cr, cg, cb = _CUBE[q(r)], _CUBE[q(g)], _CUBE[q(b)]
    cube_err = (cr - r) ** 2 + (cg - g) ** 2 + (cb - b) ** 2
    gr = 8 + 10 * gray_idx
    gray_err = 3 * (gr - gray_avg) ** 2
    return cube_idx if cube_err <= gray_err else gray_code


def colorize_rgb(rgb: Tuple[int, int, int], caps: Caps, bg: bool = False) -> str:
    """Emit SGR for an RGB color, quantized to the terminal's depth."""
    if caps.color_depth <= COL_NONE:
        return ""
    r, g, b = rgb
    if caps.color_depth >= COL_TRUE:
        code = 48 if bg else 38
        return f"\033[{code};2;{r};{g};{b}m"
    if caps.color_depth >= COL_256:
        code = 48 if bg else 38
        return f"\033[{code};5;{_rgb_to_256((r, g, b))}m"
    # 16-color fallback.
    idx = _nearest_rgb((r, g, b), _ANSI16)
    if idx < 8:
        base = 40 if bg else 30
        return f"\033[{base + idx}m"
    base = 100 if bg else 90
    return f"\033[{base + (idx - 8)}m"


def gradient_text(text: str, start: Tuple[int, int, int], end: Tuple[int, int, int],
                 caps: Caps, enabled: bool = True) -> str:
    """Render a 1-D gradient across text, quantized to caps."""
    if not enabled or caps.color_depth <= COL_NONE or len(text) < 2:
        return text
    out: List[str] = []
    n = len(text) - 1
    for i, ch in enumerate(text):
        t = i / n
        r = round(start[0] + (end[0] - start[0]) * t)
        g = round(start[1] + (end[1] - start[1]) * t)
        b = round(start[2] + (end[2] - start[2]) * t)
        out.append(colorize_rgb((r, g, b), caps) + ch)
    return "".join(out) + "\033[0m"


def sgr_for(name: str, caps: Caps) -> str:
    """Named color from THEME-like palette, quantized."""
    palette = {
        "accent": (0, 200, 255),
        "success": (80, 220, 120),
        "warning": (255, 200, 60),
        "error": (255, 90, 90),
        "muted": (120, 120, 120),
        "info": (100, 180, 255),
    }
    rgb = palette.get(name, (200, 200, 200))
    return colorize_rgb(rgb, caps)


def harden_streams() -> None:
    """Never crash on encoding errors in pipes."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="backslashreplace")  # type: ignore[union-attr]
        except (AttributeError, ValueError, Exception):
            pass


def sync_output_begin() -> str:
    """DEC 2026 begin synchronized update (probe not done; safe to emit)."""
    return "\033[?2026h"


def sync_output_end() -> str:
    return "\033[?2026l"


def with_synced_frame(body: str) -> str:
    return sync_output_begin() + body + sync_output_end()


# ---------------------------------------------------------------------------
# UI / Animation helpers (ANSI colors, spinners, progress bars, banners)
# ---------------------------------------------------------------------------

import time as _ui_time
import threading as _ui_threading

# Global UI toggles (updated by main() from CLI flags).
UI_COLOR: bool = True
UI_ANIMATE: bool = True
_THEME: Dict[str, Any] = {}


def load_theme() -> Dict[str, Any]:
    """Load optional ~/.revolver/theme.json and apply color overrides."""
    global _THEME
    try:
        path = Path.home() / ".revolver" / "theme.json"
        if path.exists():
            _THEME = json.loads(path.read_text(encoding="utf-8")) or {}
    except Exception:
        _THEME = {}
    return _THEME


def theme_color(name: str) -> str:
    v = _THEME.get(name)
    return v if isinstance(v, str) else name


def save_default_theme() -> Path:
    path = Path.home() / ".revolver" / "theme.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        import json as _j
        path.write_text(_j.dumps({
            "bright_cyan": "bright_cyan",
            "bright_yellow": "bright_yellow",
            "bright_green": "bright_green",
            "bright_red": "bright_red",
            "gray": "gray",
        }, indent=2), encoding="utf-8")
    return path


_KEYBINDINGS: Dict[str, str] = {}


def load_keybindings() -> Dict[str, str]:
    global _KEYBINDINGS
    try:
        path = Path.home() / ".revolver" / "keybindings.json"
        if path.exists():
            _KEYBINDINGS = json.loads(path.read_text(encoding="utf-8")) or {}
    except Exception:
        _KEYBINDINGS = {}
    return _KEYBINDINGS


def get_keybinding(action: str, default: str = "") -> str:
    return _KEYBINDINGS.get(action, default)


def save_default_keybindings() -> Path:
    path = Path.home() / ".revolver" / "keybindings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        import json as _j
        path.write_text(_j.dumps({
            "quit": "q",
            "resize": "r",
            "help": "?",
        }, indent=2), encoding="utf-8")
    return path
_CAPS: Optional[Caps] = None


def get_caps() -> Caps:
    global _CAPS
    if _CAPS is None:
        try:
            _CAPS = Caps(sys.stdout, color_flag="always" if UI_COLOR else "never",
                         motion_flag=UI_ANIMATE)
        except Exception:
            _CAPS = Caps()
    return _CAPS


def set_ui(color: Optional[bool] = None, animate: Optional[bool] = None,
          ascii_only: bool = False, screen_reader: bool = False) -> None:
    """Update global UI toggles and rebuild caps."""
    global UI_COLOR, UI_ANIMATE, _CAPS
    if color is not None:
        UI_COLOR = bool(color)
    if animate is not None:
        UI_ANIMATE = bool(animate)
    if screen_reader:
        os.environ["SCREEN_READER"] = "1"
    # Rebuild caps.
    try:
        cf = "always" if UI_COLOR else "never"
        _CAPS = Caps(sys.stdout, color_flag=cf, ascii_only=ascii_only,
                     motion_flag=UI_ANIMATE)
    except Exception:
        _CAPS = None


def _env_truthy(name: str) -> bool:
    val = os.environ.get(name, "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _detect_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if _env_truthy("FORCE_COLOR"):
        return True
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


def _detect_animate() -> bool:
    if os.environ.get("NO_ANIMATE"):
        return False
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


# Initialize from environment at import time.
UI_COLOR = _detect_color()
UI_ANIMATE = _detect_animate()


class _Ansi:
    """ANSI escape helpers that respect the global UI_COLOR toggle."""

    _codes = {
        "reset": 0, "bold": 1, "dim": 2, "italic": 3, "underline": 4,
        "red": 31, "green": 32, "yellow": 33, "blue": 34, "magenta": 35,
        "cyan": 36, "white": 37, "gray": 90,
        "bright_red": 91, "bright_green": 92, "bright_yellow": 93,
        "bright_blue": 94, "bright_magenta": 95, "bright_cyan": 96,
        "bg_blue": 44, "bg_cyan": 46, "bg_magenta": 45,
    }

    @classmethod
    def code(cls, name: str) -> str:
        if not UI_COLOR:
            return ""
        n = cls._codes.get(name)
        if n is None:
            return ""
        return f"\033[{n}m"

    @classmethod
    def style(cls, text: str, *names: str) -> str:
        if not UI_COLOR or not names:
            return text
        prefix = "".join(cls.code(n) for n in names)
        return f"{prefix}{text}{cls.code('reset')}"


def _c(text: str, *names: str) -> str:
    return _Ansi.style(text, *(theme_color(n) for n in names))


# Box-drawing helpers.
BOX_TL = "╭"
BOX_TR = "╮"
BOX_BL = "╰"
BOX_BR = "╯"
BOX_H = "─"
BOX_V = "│"
BOX_ML = "├"
BOX_MR = "┤"


def print_panel(title: str, body: str, color: str = "cyan") -> None:
    """Print a bordered panel with a colored title, width-aware and glyph-adaptive."""
    caps = get_caps()
    g = caps.glyphs
    lines = body.splitlines() if body else [""]
    title_w = disp_width(title)
    body_w = max((disp_width(_strip_ansi(l)) for l in lines), default=0)
    width = max(title_w, body_w) + 4
    # Clamp to terminal width.
    if width > caps.cols - 2:
        width = max(10, caps.cols - 2)
    top = _c(g["tl"] + g["hline"] * width + g["tr"], color, "bold")
    print(top)
    title_pad = width - 2 - title_w
    print(f"{_c(g['vline'], color)} {_c(title, color, 'bold')}{' ' * max(0, title_pad)} {_c(g['vline'], color)}")
    print(_c(g["ml"] + g["hline"] * width + g["mr"], color))
    for line in lines:
        lw = disp_width(_strip_ansi(line))
        pad = width - 2 - lw
        print(f"{_c(g['vline'], color)} {line}{' ' * max(0, pad)} {_c(g['vline'], color)}")
    print(_c(g["bl"] + g["hline"] * width + g["br"], color, "bold"))


def _strip_ansi(text: str) -> str:
    return re.sub(r"\033\[[0-9;]*m", "", text)


def markdown_render(text: str, caps: Optional[Caps] = None) -> str:
    """Lightweight Markdown -> ANSI renderer (headings, code, bold, lists, links, tables, hr)."""
    if caps is None:
        caps = get_caps()
    out: List[str] = []
    in_code = False
    code_lang = ""
    code_buf: List[str] = []
    table_rows: List[List[str]] = []
    def flush_code() -> None:
        nonlocal code_buf, code_lang
        if not code_buf:
            return
        highlighted = syntax_highlight("\n".join(code_buf), code_lang or "generic")
        for hl in highlighted.splitlines():
            out.append(_c("│ ", "gray") + hl)
        code_buf = []
    def flush_table() -> None:
        nonlocal table_rows
        if not table_rows:
            return
        widths = [max(len(c) for c in col) for col in zip(*table_rows)] if table_rows else []
        for ri, row in enumerate(table_rows):
            cells = [c.ljust(w) for c, w in zip(row, widths)]
            line = " │ ".join(cells)
            if ri == 0:
                out.append(_c(line, "bright_cyan", "bold"))
                out.append(_c("─" * (sum(widths) + 3 * (len(widths) - 1)), "gray"))
            else:
                out.append(line)
        table_rows = []
    for line in text.splitlines():
        stripped = line.strip()
        # Table row.
        if "|" in stripped and stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue  # separator row
            table_rows.append(cells)
            continue
        else:
            flush_table()
        if stripped.startswith("```"):
            if in_code:
                # Closing fence: flush buffered code with highlighting.
                flush_code()
                out.append(_c("└" + "─" * max(0, (caps.cols or 80) - 3), "gray"))
                in_code = False
                code_lang = ""
            else:
                # Opening fence: capture language.
                code_lang = stripped[3:].strip().split()[0] if len(stripped) > 3 else ""
                out.append(_c("┌─ code " + (code_lang or "") + " " + "─" * max(0, (caps.cols or 80) - 12 - len(code_lang)), "gray"))
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
            continue
        if stripped in ("---", "***", "___"):
            out.append(_c("─" * min(caps.cols - 2, 40), "gray"))
            continue
        if stripped.startswith("# "):
            out.append(gradient_text(stripped[2:], (0, 200, 255), (180, 120, 255), caps, enabled=(caps.color_depth > 0)))
            out.append(_c("─" * min(len(stripped) - 2, caps.cols - 2), "gray"))
            continue
        if stripped.startswith("## "):
            out.append(_c(stripped[3:], "bright_cyan", "bold"))
            continue
        if stripped.startswith("### "):
            out.append(_c(stripped[4:], "cyan", "bold"))
            continue
        # Nested lists.
        m = re.match(r"^(\s*)[-*+]\s+(.*)", line)
        if m:
            indent = len(m.group(1))
            out.append(" " * indent + _c("• ", "bright_cyan") + m.group(2))
            continue
        m = re.match(r"^(\s*)\d+\.\s+(.*)", line)
        if m:
            indent = len(m.group(1))
            out.append(" " * indent + _c(m.group(0).strip().split(".")[0] + ". ", "bright_cyan") + m.group(2))
            continue
        if stripped.startswith("> "):
            out.append(_c("  │ ", "gray") + _c(stripped[2:], "italic"))
            continue
        # Links [text](url).
        line = re.sub(r"\[([^\]]+)\]\(([^)]+)\)",
                      lambda m: _c(m.group(1), "bright_blue", "underline") + _c(f" ({m.group(2)})", "gray"), line)
        # Bold **text** and italic *text*.
        line = re.sub(r"\*\*(.+?)\*\*", lambda m: _c(m.group(1), "bold"), line)
        line = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", lambda m: _c(m.group(1), "italic"), line)
        # Inline code `code`.
        line = re.sub(r"`([^`]+)`", lambda m: _c(m.group(1), "bright_green"), line)
        out.append(line)
    flush_table()
    flush_code()
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Syntax highlighting (regex-based, dependency-free)
# ---------------------------------------------------------------------------

_SYNTAX_KEYWORDS: Dict[str, List[str]] = {
    "python": ["def", "class", "import", "from", "return", "if", "else", "elif", "for", "while",
               "try", "except", "finally", "with", "as", "pass", "break", "continue", "lambda",
               "True", "False", "None", "and", "or", "not", "in", "is", "async", "await", "yield"],
    "js": ["function", "const", "let", "var", "return", "if", "else", "for", "while", "class",
           "import", "export", "from", "async", "await", "try", "catch", "finally", "throw",
           "new", "this", "true", "false", "null", "undefined"],
    "go": ["func", "package", "import", "return", "if", "else", "for", "range", "type", "struct",
           "interface", "var", "const", "defer", "go", "chan", "select", "case", "default",
           "true", "false", "nil", "map"],
    "rust": ["fn", "let", "mut", "const", "struct", "enum", "impl", "trait", "pub", "use",
             "mod", "return", "if", "else", "for", "while", "match", "Some", "None", "Ok",
             "Err", "true", "false"],
    "generic": ["if", "else", "for", "while", "return", "true", "false", "null", "class", "function"],
}


def _detect_lang(path: str) -> str:
    ext = (path.rsplit(".", 1)[-1].lower() if "." in path else "")
    mapping = {
        "py": "python", "js": "js", "ts": "js", "jsx": "js", "tsx": "js",
        "go": "go", "rs": "rust", "java": "generic", "c": "generic", "cpp": "generic",
        "rb": "generic", "sh": "generic",
    }
    return mapping.get(ext, "generic")


def syntax_highlight(code: str, lang: str = "generic", caps: Optional[Caps] = None) -> str:
    """Apply keyword/string/comment coloring to source code."""
    if caps is None:
        caps = get_caps()
    if caps.color_depth <= COL_NONE:
        return code
    keywords = _SYNTAX_KEYWORDS.get(lang, _SYNTAX_KEYWORDS["generic"])
    out_lines: List[str] = []
    for line in code.splitlines():
        # Comments (Python/JS style).
        comment_idx = -1
        for marker in ("#", "//"):
            idx = line.find(marker)
            if idx != -1 and (comment_idx == -1 or idx < comment_idx):
                comment_idx = idx
        code_part = line if comment_idx == -1 else line[:comment_idx]
        comment_part = "" if comment_idx == -1 else line[comment_idx:]
        # Strings (double/single quotes) — simple.
        result = code_part
        # Highlight strings.
        def repl_str(m: re.Match) -> str:
            return colorize_rgb((180, 220, 120), caps) + m.group(0) + "\033[0m"
        result = re.sub(r'"[^"]*"|\'[^\']*\'', repl_str, result)
        # Highlight numbers.
        result = re.sub(r'\b\d+(\.\d+)?\b', lambda m: colorize_rgb((255, 200, 100), caps) + m.group(0) + "\033[0m", result)
        # Highlight keywords.
        for kw in keywords:
            result = re.sub(r'\b' + re.escape(kw) + r'\b',
                            lambda m, k=kw: colorize_rgb((120, 180, 255), caps) + m.group(0) + "\033[0m",  # type: ignore[misc]
                            result)
        if comment_part:
            result += colorize_rgb((100, 100, 100), caps) + comment_part + "\033[0m"
        out_lines.append(result)
    return "\n".join(out_lines)


def colorize_git_diff(text: str, caps: Optional[Caps] = None) -> str:
    """Colorize raw git diff output."""
    if caps is None:
        caps = get_caps()
    out: List[str] = []
    for line in text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            out.append(_c(line, "bright_cyan", "bold"))
        elif line.startswith("@@"):
            out.append(_c(line, "bright_magenta"))
        elif line.startswith("+"):
            bg = colorize_rgb((20, 50, 20), caps, bg=True) if caps.color_depth > 0 else ""
            out.append(bg + _c(line, "bright_green") + "\033[0m")
        elif line.startswith("-"):
            bg = colorize_rgb((60, 20, 20), caps, bg=True) if caps.color_depth > 0 else ""
            out.append(bg + _c(line, "bright_red") + "\033[0m")
        elif line.startswith("diff ") or line.startswith("index "):
            out.append(_c(line, "bright_yellow", "bold"))
        else:
            out.append(line)
    return "\n".join(out)


def fuzzy_filter(items: List[str], query: str) -> List[str]:
    """Simple fuzzy filter: case-insensitive subsequence match, sorted by score."""
    q = query.lower().strip()
    if not q:
        return list(items)
    results: List[Tuple[int, str]] = []
    for item in items:
        low = item.lower()
        # subsequence check
        qi = 0
        score = 0
        last_pos = -1
        for i, ch in enumerate(low):
            if qi < len(q) and ch == q[qi]:
                score += 10
                if last_pos != -1 and i == last_pos + 1:
                    score += 5  # consecutive bonus
                if i == 0 or low[i - 1] in " _-/":
                    score += 8  # boundary bonus
                qi += 1
                last_pos = i
        if qi == len(q):
            results.append((score, item))
    results.sort(key=lambda x: -x[0])
    return [r[1] for r in results]


def resolve_at_files(text: str, workspace: Any) -> str:
    """Replace @path references in text with file content snippets."""
    import re as _re
    def repl(m: re.Match) -> str:
        spec = m.group(1)
        try:
            alias, rel = workspace.resolve_repo_path(spec)
            repo = workspace.get_repo(alias)
            content = repo.read_file(rel)
            lang = _detect_lang(rel)
            highlighted = syntax_highlight(content, lang, get_caps())
            return f"\n--- @{spec} ---\n{highlighted}\n--- end @{spec} ---\n"
        except Exception as exc:
            return f"\n(@{spec}: {exc})\n"
    return _re.sub(r"@(\S+)", repl, text)


def command_palette(commands: List[Tuple[str, str]], query: str = "") -> List[Tuple[str, str]]:
    """Filter command list by query (fuzzy on name+description)."""
    if not query:
        return list(commands)
    names = [c[0] for c in commands]
    filtered_names = fuzzy_filter(names, query)
    name_set = set(filtered_names)
    return [c for c in commands if c[0] in name_set]



# ---------------------------------------------------------------------------
# OSC 8 hyperlinks
# ---------------------------------------------------------------------------

def hyperlink(text: str, url: str, caps: Optional[Caps] = None) -> str:
    """Wrap text in an OSC 8 hyperlink (terminals that support it)."""
    if caps is None:
        caps = get_caps()
    if caps.color_depth <= COL_NONE or not caps.tty:
        return f"{text} ({url})"
    # OSC 8 ; params ; url ST ... OSC 8 ; ; ST
    return f"\033]8;;{url}\033\\{text}\033]8;;\033\\"


# ---------------------------------------------------------------------------
# Inline images (Kitty graphics protocol + iTerm2 inline images)
# ---------------------------------------------------------------------------

def _detect_image_protocol(caps: Optional[Caps] = None) -> str:
    """Detect supported inline image protocol: 'kitty', 'iterm2', 'sixel', or 'none'."""
    if caps is None:
        caps = get_caps()
    if not caps.tty:
        return "none"
    term_program = (_env_val("TERM_PROGRAM") or "").lower()
    term = (_env_val("TERM") or "").lower()
    if _env_val("KITTY_WINDOW_ID") or "kitty" in term or term_program == "ghostty":
        return "kitty"
    if term_program in ("iterm.app", "wezterm", "vscode"):
        return "iterm2"
    # Sixel: DA1 probe would be needed; assume from term name.
    if "sixel" in term or term in ("foot", "mlterm", "xterm"):
        return "sixel"
    return "none"


def inline_image_kitty(png_bytes: bytes, cols: int = 0, rows: int = 0) -> str:
    """Encode PNG bytes as a Kitty graphics protocol transmission."""
    import base64 as _b64
    b64 = _b64.b64encode(png_bytes).decode("ascii")
    # Transmit in chunks (4096 bytes each).
    chunk_size = 4096
    chunks = [b64[i:i + chunk_size] for i in range(0, len(b64), chunk_size)]
    out: List[str] = []
    for idx, chunk in enumerate(chunks):
        more = 1 if idx < len(chunks) - 1 else 0
        if idx == 0:
            params = f"a=T,f=100,c={cols},r={rows},m={more}"
        else:
            params = f"m={more}"
        out.append(f"\033_G{params};{chunk}\033\\")
    return "".join(out)


def inline_image_iterm2(png_bytes: bytes, name: str = "image.png",
                        width: str = "auto", height: str = "auto") -> str:
    """Encode PNG bytes as an iTerm2 inline image (OSC 1337)."""
    import base64 as _b64
    b64 = _b64.b64encode(png_bytes).decode("ascii")
    args = f"name={_b64.b64encode(name.encode()).decode()},size={len(png_bytes)},inline=1,width={width},height={height}"
    return f"\033]1337;File={args}:{b64}\007"


def inline_image(path: str, caps: Optional[Caps] = None,
                 cols: int = 0, rows: int = 0) -> str:
    """Read an image file and emit the appropriate inline escape sequence."""
    if caps is None:
        caps = get_caps()
    proto = _detect_image_protocol(caps)
    if proto == "none":
        return f"[image: {path}] (terminal does not support inline images)"
    try:
        with open(path, "rb") as f:
            data = f.read()
    except Exception as exc:
        return f"[image: {path} — {exc}]"
    if proto == "kitty":
        return inline_image_kitty(data, cols=cols, rows=rows)
    if proto == "iterm2":
        return inline_image_iterm2(data, name=path.split("/")[-1], width="auto", height="auto")
    return f"[image: {path}]"


# ---------------------------------------------------------------------------
# Bracketed paste mode
# ---------------------------------------------------------------------------

def enable_bracketed_paste(stream: Any = None) -> None:
    if stream is None:
        stream = sys.stdout
    stream.write("\033[?2004h")
    stream.flush()


def disable_bracketed_paste(stream: Any = None) -> None:
    if stream is None:
        stream = sys.stdout
    stream.write("\033[?2004l")
    stream.flush()


def parse_bracketed_paste(data: str) -> Tuple[bool, str]:
    """Return (is_paste, content) if data contains a bracketed paste."""
    start = "\033[200~"
    end = "\033[201~"
    if start in data and end in data:
        s = data.index(start) + len(start)
        e = data.index(end, s)
        return True, data[s:e]
    return False, data


# ---------------------------------------------------------------------------
# Mouse support (SGR mode)
# ---------------------------------------------------------------------------

def enable_mouse(stream: Any = None) -> None:
    if stream is None:
        stream = sys.stdout
    # SGR extended mouse mode.
    stream.write("\033[?1000h\033[?1002h\033[?1006h")
    stream.flush()


def disable_mouse(stream: Any = None) -> None:
    if stream is None:
        stream = sys.stdout
    stream.write("\033[?1006l\033[?1002l\033[?1000l")
    stream.flush()


def parse_mouse_event(data: str) -> Optional[Dict[str, Any]]:
    """Parse an SGR mouse event: ESC[<btn;x;yM or m. Returns dict or None."""
    import re as _re
    m = _re.search(r"\033\[<(\d+);(\d+);(\d+)([Mm])", data.replace(" ", ""))
    if not m:
        return None
    btn = int(m.group(1))
    x = int(m.group(2))
    y = int(m.group(3))
    pressed = m.group(4) == "M"
    return {"button": btn, "x": x, "y": y, "pressed": pressed}


# ---------------------------------------------------------------------------
# Streaming markdown renderer
# ---------------------------------------------------------------------------

class StreamingMarkdown:
    """Incrementally render markdown as tokens arrive."""

    def __init__(self, caps: Optional[Caps] = None):
        self.caps = caps if caps is not None else get_caps()
        self.buffer = ""
        self.rendered_lines: List[str] = []

    def feed(self, chunk: str) -> str:
        """Append chunk and return newly rendered text (delta)."""
        self.buffer += chunk
        # Re-render the whole buffer; return full rendered text.
        self.rendered_lines = markdown_render(self.buffer, self.caps).splitlines()
        return "\n".join(self.rendered_lines)

    def reset(self) -> None:
        self.buffer = ""
        self.rendered_lines = []


# ---------------------------------------------------------------------------
# Tree-sitter syntax highlighting (optional, with regex fallback)
# ---------------------------------------------------------------------------

_HAS_TREE_SITTER = False
try:
    import tree_sitter as _ts
    _HAS_TREE_SITTER = True
except Exception:
    _HAS_TREE_SITTER = False


def syntax_highlight_ts(code: str, lang: str = "python", caps: Optional[Caps] = None) -> str:
    """Tree-sitter based highlighting when available, else regex fallback."""
    if caps is None:
        caps = get_caps()
    if not _HAS_TREE_SITTER:
        return syntax_highlight(code, lang, caps)
    # Map language to module.
    mod_name = {
        "python": "tree_sitter_python",
        "js": "tree_sitter_javascript",
        "javascript": "tree_sitter_javascript",
        "go": "tree_sitter_go",
        "rust": "tree_sitter_rust",
    }.get(lang.lower(), None)
    if mod_name is None:
        return syntax_highlight(code, lang, caps)
    try:
        import importlib
        mod = importlib.import_module(mod_name)
        from tree_sitter import Language, Parser
        language = Language(mod.language())
    except Exception:
        return syntax_highlight(code, lang, caps)
    try:
        parser = Parser(language)
        tree = parser.parse(code.encode("utf-8"))
    except Exception:
        return syntax_highlight(code, lang, caps)
    # Keyword sets per language.
    keywords = set(_SYNTAX_KEYWORDS.get(lang if lang in _SYNTAX_KEYWORDS else "generic", []))
    # Collect colored spans (byte offsets).
    spans: List[Tuple[int, int, str]] = []
    def add_span(start: int, end: int, color: str) -> None:
        if end > start:
            spans.append((start, end, color))
    # Walk tree.
    cursor = tree.walk()
    # We'll iterate all nodes via a stack.
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        # Anonymous keyword nodes: type equals text.
        if node.child_count == 0:
            text = node.text.decode("utf-8", "replace") if isinstance(node.text, (bytes, bytearray)) else str(node.text)
            ntype = node.type
            if ntype == "comment" or ntype.endswith("comment"):
                add_span(node.start_byte, node.end_byte, "bright_green" if False else "gray")
            elif "string" in ntype:
                add_span(node.start_byte, node.end_byte, "bright_green")
            elif ntype in ("integer", "float", "number"):
                add_span(node.start_byte, node.end_byte, "bright_yellow")
            elif ntype in keywords or text in keywords:
                add_span(node.start_byte, node.end_byte, "bright_blue")
            elif ntype == "identifier":
                # Check parent for definition name.
                pass
        else:
            # Function/class definition names.
            if node.type in ("function_definition", "class_definition", "function_declaration", "class_declaration"):
                # Find name child.
                for child in node.children:
                    if child.type in ("identifier", "name"):
                        color = "bright_yellow" if node.type.startswith("function") else "bright_cyan"
                        add_span(child.start_byte, child.end_byte, color)
                        break
        for child in reversed(node.children):
            stack.append(child)
    if not spans:
        return syntax_highlight(code, lang, caps)
    # Render: sort spans, build output with ANSI resets.
    spans.sort()
    # Merge overlapping (keep first).
    merged: List[Tuple[int, int, str]] = []
    for s, e, c in spans:
        if merged and s < merged[-1][1]:
            # skip overlapping
            continue
        merged.append((s, e, c))
    out: List[str] = []
    pos = 0
    data = code.encode("utf-8")
    for s, e, c in merged:
        if s > pos:
            out.append(data[pos:s].decode("utf-8", "replace"))
        out.append(_Ansi.style(data[s:e].decode("utf-8", "replace"), c))
        pos = e
    if pos < len(data):
        out.append(data[pos:].decode("utf-8", "replace"))
    return "".join(out)


def colored_diff(old: str, new: str, caps: Optional[Caps] = None) -> str:
    """Render a simple line-based diff with colored +/- and background."""
    if caps is None:
        caps = get_caps()
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    out: List[str] = []
    # Simple LCS-ish: show removed then added per changed block (basic).
    import difflib
    sm = difflib.SequenceMatcher(a=old_lines, b=new_lines)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for l in old_lines[i1:i2]:
                out.append(_c("  " + l, "gray"))
        elif tag == "delete":
            for l in old_lines[i1:i2]:
                bg = colorize_rgb((60, 20, 20), caps, bg=True) if caps.color_depth > 0 else ""
                out.append(bg + _c("- " + l, "bright_red") + "\033[0m")
        elif tag == "insert":
            for l in new_lines[j1:j2]:
                bg = colorize_rgb((20, 50, 20), caps, bg=True) if caps.color_depth > 0 else ""
                out.append(bg + _c("+ " + l, "bright_green") + "\033[0m")
        elif tag == "replace":
            for l in old_lines[i1:i2]:
                bg = colorize_rgb((60, 20, 20), caps, bg=True) if caps.color_depth > 0 else ""
                out.append(bg + _c("- " + l, "bright_red") + "\033[0m")
            for l in new_lines[j1:j2]:
                bg = colorize_rgb((20, 50, 20), caps, bg=True) if caps.color_depth > 0 else ""
                out.append(bg + _c("+ " + l, "bright_green") + "\033[0m")
    return "\n".join(out)


def print_banner(info: Optional[Dict[str, Any]] = None) -> None:
    """Print the Revolver animated ASCII banner, optionally with context info."""
    art = [
        "  ██████╗ ███████╗██╗   ██╗ ██████╗ ██╗   ██╗███████╗██████╗ ",
        "  ██╔══██╗██╔════╝██║   ██║██╔═══██╗██║   ██║██╔════╝██╔══██╗",
        "  ██████╔╝█████╗  ██║   ██║██║   ██║██║   ██║█████╗  ██████╔╝",
        "  ██╔══██╗██╔══╝  ╚██╗ ██╔╝██║   ██║╚██╗ ██╔╝██╔══╝  ██╔══██╗",
        "  ██║  ██║███████╗ ╚████╔╝ ╚██████╔╝ ╚████╔╝ ███████╗██║  ██║",
        "  ╚═╝  ╚═╝╚══════╝  ╚═══╝   ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═╝",
    ]
    colors = ["bright_cyan", "cyan", "bright_blue", "blue", "magenta", "bright_magenta"]
    for i, line in enumerate(art):
        print(_c(line, colors[i % len(colors)], "bold"))
    caps = get_caps()
    print(gradient_text("  ⚡ Self-Healing • Hedged Racing • Multi-Repo SWE Agent ⚡", (0, 200, 255), (255, 120, 200), caps, enabled=(caps.color_depth > 0)))
    if info:
        for key, val in info.items():
            print(_c(f"  {key}: ", "gray") + _c(str(val), "bright_cyan"))
    print()


def context_bar(pct: float, width: int = 10) -> str:
    """Render a 10-cell block progress bar with color thresholds (Claude Code style)."""
    pct = max(0.0, min(1.0, float(pct)))
    filled = int(width * pct)
    empty = width - filled
    if pct >= 0.9:
        color = "bright_red"
    elif pct >= 0.7:
        color = "bright_yellow"
    else:
        color = "bright_green"
    bar = _c("█" * filled, color) + _c("░" * empty, "gray")
    return f"[{bar}] {_c(f'{int(pct * 100)}%', color, 'bold')}"


def health_bar(health: float, width: int = 20) -> str:
    """Render a colored health bar for a chamber."""
    health = max(0.0, min(100.0, float(health)))
    filled = int(width * health / 100.0)
    empty = width - filled
    color = "bright_green" if health >= 70 else ("bright_yellow" if health >= 40 else "bright_red")
    bar = _c("█" * filled, color) + _c("░" * empty, "gray")
    return f"[{bar}] {_c(f'{health:5.1f}%', color, 'bold')}"


def progress_bar(current: int, total: int, width: int = 28, label: str = "") -> None:
    """Print an in-place progress bar."""
    if total <= 0:
        total = 1
    pct = max(0.0, min(1.0, current / total))
    filled = int(width * pct)
    empty = width - filled
    bar = _c("█" * filled, "bright_cyan") + _c("░" * empty, "gray")
    text = f"\r{label} [{bar}] {_c(f'{int(pct * 100):3d}%', 'bright_cyan', 'bold')}"
    sys.stdout.write(text)
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


class Spinner:
    """Animated spinner context manager. No-op animation when not a TTY."""

    # Braille frames (80 ms/frame) — matches OpenCode/Continue reference.
    FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    ASCII_FRAMES = ["|", "/", "-", "\\"]
    # Rotating verbs/tips shown alongside the spinner (Claude Code style).
    TIPS = [
        "Thinking", "Reasoning", "Planning", "Drafting", "Checking",
        "Verifying", "Synthesizing", "Refining",
    ]

    def __init__(
        self,
        text: str = "Working...",
        show_elapsed: bool = True,
        cancel_hint: str = "Ctrl+C to cancel",
        reduced_motion: bool = False,
    ):
        self.text = text
        self.show_elapsed = show_elapsed
        self.cancel_hint = cancel_hint
        self.reduced_motion = reduced_motion or (os.environ.get("REVOLVER_REDUCED_MOTION") == "1")
        self._stop = _ui_threading.Event()
        self._thread: Optional[_ui_threading.Thread] = None
        self._started = _ui_time.monotonic()

    def __enter__(self) -> "Spinner":
        if self.reduced_motion or not UI_ANIMATE or not (hasattr(sys.stdout, "isatty") and sys.stdout.isatty()):
            print(f"{_c('•', 'cyan')} {self.text}")
            return self
        self._started = _ui_time.monotonic()
        self._thread = _ui_threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        try:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
        except Exception:
            pass

    def update(self, text: str) -> None:
        self.text = text

    def _spin(self) -> None:
        i = 0
        frames = self.FRAMES if UI_COLOR else self.ASCII_FRAMES
        while not self._stop.is_set():
            frame = frames[i % len(frames)]
            elapsed = _ui_time.monotonic() - self._started
            tip = self.TIPS[(i // 10) % len(self.TIPS)]
            parts = [f"\r{_c(frame, 'bright_cyan', 'bold')} {_c(self.text, 'bold')}"]
            if self.show_elapsed:
                parts.append(_c(f" ({elapsed:.1f}s)", 'gray'))
            parts.append(_c(f"  · {tip}", 'dim'))
            if self.cancel_hint:
                parts.append(_c(f"  · {self.cancel_hint}", 'gray'))
            try:
                sys.stdout.write("".join(parts))
                sys.stdout.write("\033[K")
                sys.stdout.flush()
            except Exception:
                break
            _ui_time.sleep(0.08)
            i += 1


# Theme: central color vocabulary (inspired by Claude Code / Aider).
THEME = {
    "accent": "bright_cyan",
    "muted": "gray",
    "success": "bright_green",
    "warning": "bright_yellow",
    "error": "bright_red",
    "info": "cyan",
}


def scan_animation(width: int = 20, cycles: int = 2, delay: float = 0.04) -> None:
    """Animate a marker scanning back and forth along a track (Aider-style)."""
    if not UI_ANIMATE or not (hasattr(sys.stdout, "isatty") and sys.stdout.isatty()):
        return
    track = list("─" * width)
    pos = 0
    direction = 1
    steps = cycles * (width - 1) * 2
    for _ in range(steps):
        line = list(track)
        if 0 <= pos < width:
            line[pos] = _c("●", "bright_cyan", "bold")
        sys.stdout.write("\r" + "".join(line))
        sys.stdout.flush()
        _ui_time.sleep(delay)
        pos += direction
        if pos >= width - 1 or pos <= 0:
            direction *= -1
    sys.stdout.write("\r" + " " * width + "\r")
    sys.stdout.flush()


def approval_prompt(title: str, options: List[str]) -> int:
    """
    Render a scannable approval prompt with numbered choices (Claude Code style).
    Returns the 0-based index of the chosen option, or -1 on cancel.
    """
    print()
    print(_c("┌─ " + title, "bright_yellow", "bold"))
    for i, opt in enumerate(options, start=1):
        print(_c(f"│  [{i}] {opt}", "bright_yellow"))
    print(_c("└─ " + "Choose (number) or Enter to cancel", "gray"))
    try:
        raw = input(_c("› ", "bright_cyan", "bold")).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return -1
    if not raw:
        return -1
    try:
        idx = int(raw)
    except ValueError:
        return -1
    if 1 <= idx <= len(options):
        return idx - 1
    return -1


class LiveTable:
    """Redraw a small table in place (for status dashboards)."""

    def __init__(self, headers: List[str]):
        self.headers = headers
        self._prev = 0

    def render(self, rows: List[List[Any]]) -> None:
        lines = ["  ".join(str(h).ljust(12) for h in self.headers)]
        for row in rows:
            lines.append("  ".join(str(c).ljust(12) for c in row))
        text = "\n".join(lines)
        if not (hasattr(sys.stdout, "isatty") and sys.stdout.isatty()):
            print(text)
            return
        if self._prev:
            sys.stdout.write(f"\x1b[{self._prev}F")
        for line in lines:
            sys.stdout.write("\x1b[2K" + line + "\n")
        sys.stdout.flush()
        self._prev = len(lines)

    def close(self) -> None:
        self._prev = 0


def type_text(text: str, delay: float = 0.008) -> None:
    """Print text with a subtle typing animation."""
    if not UI_ANIMATE or not (hasattr(sys.stdout, "isatty") and sys.stdout.isatty()):
        print(text)
        return
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        _ui_time.sleep(delay)
    sys.stdout.write("\n")
    sys.stdout.flush()

__all__ = ['GLYPH_SETS', '_env_val', 'is_dumb_terminal', 'enable_windows_vt', 'terminfo_colors', 'detect_color_depth', 'unicode_ok', 'cell_width', 'disp_width', 'truncate_disp', 'term_size', 'motion_allowed', 'screen_reader_mode', 'Caps', '_CUBE', '_ANSI16', '_nearest_rgb', '_rgb_to_256', 'colorize_rgb', 'gradient_text', 'sgr_for', 'harden_streams', 'sync_output_begin', 'sync_output_end', 'with_synced_frame', 'UI_COLOR', 'UI_ANIMATE', '_THEME', 'load_theme', 'theme_color', 'save_default_theme', '_KEYBINDINGS', 'load_keybindings', 'get_keybinding', 'save_default_keybindings', '_CAPS', 'get_caps', 'set_ui', '_env_truthy', '_detect_color', '_detect_animate', '_Ansi', '_c', 'BOX_TL', 'BOX_TR', 'BOX_BL', 'BOX_BR', 'BOX_H', 'BOX_V', 'BOX_ML', 'BOX_MR', 'print_panel', '_strip_ansi', 'markdown_render', '_SYNTAX_KEYWORDS', '_detect_lang', 'syntax_highlight', 'colorize_git_diff', 'fuzzy_filter', 'resolve_at_files', 'command_palette', 'hyperlink', '_detect_image_protocol', 'inline_image_kitty', 'inline_image_iterm2', 'inline_image', 'enable_bracketed_paste', 'disable_bracketed_paste', 'parse_bracketed_paste', 'enable_mouse', 'disable_mouse', 'parse_mouse_event', 'StreamingMarkdown', '_HAS_TREE_SITTER', 'syntax_highlight_ts', 'colored_diff', 'print_banner', 'context_bar', 'health_bar', 'progress_bar', 'Spinner', 'THEME', 'scan_animation', 'approval_prompt', 'LiveTable', 'type_text']

try:
    load_theme()
    load_keybindings()
except Exception:
    pass
