"""revolver_tui.py — Full-screen TUI renderer (alt screen, cell diff, sync output)."""
import signal
import sys
from typing import Any, List, Optional, Tuple
from revolver_ui import (Caps, get_caps, term_size, disp_width, truncate_disp,
                        sync_output_begin, sync_output_end, _c, gradient_text,
                        context_bar, health_bar)

# ---------------------------------------------------------------------------
# Full TUI renderer (alternate screen, cell diff, synchronized output)
# ---------------------------------------------------------------------------

import atexit as _atexit
import termios as _termios
import tty as _tty


class TUIRenderer:
    """Minimal full-screen TUI renderer: alt screen, row-level diff, sync output."""

    def __init__(self, caps: Optional[Caps] = None):
        self.caps = caps if caps is not None else get_caps()
        self.rows, self.cols = self.caps.rows, self.caps.cols
        self.prev_lines: List[str] = []
        self.alt_active = False
        self._old_termios: Optional[Any] = None
        self._setup_signals()

    # ---- screen lifecycle ----
    def enter_alt_screen(self) -> None:
        if self.alt_active:
            return
        sys.stdout.write("\033[?1049h\033[?25l\033[?2004h\033[?1000h\033[?1002h\033[?1006h")  # alt screen + hide cursor + bracketed paste + mouse
        sys.stdout.flush()
        self.alt_active = True
        self._enable_raw_mode()
        _atexit.register(self.exit_alt_screen)

    def exit_alt_screen(self) -> None:
        if not self.alt_active:
            return
        self._disable_raw_mode()
        sys.stdout.write("\033[?1006l\033[?1002l\033[?1000l\033[?2004l\033[?25h\033[?1049l")  # disable mouse + paste + show cursor + main screen
        sys.stdout.flush()
        self.alt_active = False

    # ---- raw input ----
    def _enable_raw_mode(self) -> None:
        if not sys.stdin.isatty():
            return
        try:
            self._old_termios = _termios.tcgetattr(sys.stdin.fileno())
            _tty.setraw(sys.stdin.fileno())
        except Exception:
            self._old_termios = None

    def _disable_raw_mode(self) -> None:
        if self._old_termios is not None:
            try:
                _termios.tcsetattr(sys.stdin.fileno(), _termios.TCSADRAIN, self._old_termios)
            except Exception:
                pass
            self._old_termios = None

    def read_key(self, timeout: float = 0.0) -> Optional[str]:
        """Read a single key (non-blocking if timeout=0). Returns None if none."""
        if not sys.stdin.isatty():
            return None
        import select as _sel
        ready, _, _ = _sel.select([sys.stdin], [], [], timeout)
        if not ready:
            return None
        try:
            ch = sys.stdin.read(1)
        except Exception:
            return None
        if ch == "\x1b":
            # Try to read escape sequence.
            ready2, _, _ = _sel.select([sys.stdin], [], [], 0.05)
            if ready2:
                seq = sys.stdin.read(8)
                return ch + seq
            return ch
        return ch

    # ---- resize handling ----
    def _setup_signals(self) -> None:
        if hasattr(signal, "SIGWINCH"):
            try:
                signal.signal(signal.SIGWINCH, lambda *_: self._on_resize())
            except Exception:
                pass

    def _on_resize(self) -> None:
        try:
            self.rows, self.cols = term_size(sys.stdout.fileno())
        except Exception:
            pass
        self.prev_lines = []  # force full redraw

    def update_size(self) -> None:
        self._on_resize()

    # ---- rendering ----
    def _normalize_lines(self, lines: List[str]) -> List[str]:
        """Pad/truncate lines to screen dimensions."""
        out: List[str] = []
        for i in range(self.rows):
            if i < len(lines):
                line = lines[i]
                # Truncate by display width.
                if disp_width(line) > self.cols:
                    line = truncate_disp(line, self.cols)
                # Pad to full width (so diff is clean).
                pad = self.cols - disp_width(line)
                out.append(line + " " * max(0, pad))
            else:
                out.append(" " * self.cols)
        return out

    def render(self, lines: List[str], force: bool = False) -> None:
        """Render lines to screen using row-level diff + sync output."""
        norm = self._normalize_lines(lines)
        if force or not self.prev_lines or len(self.prev_lines) != len(norm):
            # Full redraw.
            buf = sync_output_begin()
            buf += "\033[H"  # home cursor
            for i, line in enumerate(norm):
                buf += line
                if i < len(norm) - 1:
                    buf += "\r\n"
            buf += sync_output_end()
            sys.stdout.write(buf)
            sys.stdout.flush()
            self.prev_lines = list(norm)
            return
        # Row-level diff.
        changed: List[int] = []
        for i, line in enumerate(norm):
            if i >= len(self.prev_lines) or line != self.prev_lines[i]:
                changed.append(i)
        if not changed:
            return
        buf = sync_output_begin()
        # Group consecutive changed rows.
        groups: List[List[int]] = []
        for idx in changed:
            if groups and idx == groups[-1][-1] + 1:
                groups[-1].append(idx)
            else:
                groups.append([idx])
        for group in groups:
            start_row = group[0]
            buf += f"\033[{start_row + 1};1H"  # move cursor
            for i, row_idx in enumerate(group):
                if i > 0:
                    buf += "\r\n"
                buf += norm[row_idx]
        buf += sync_output_end()
        sys.stdout.write(buf)
        sys.stdout.flush()
        self.prev_lines = list(norm)

    def clear(self) -> None:
        sys.stdout.write(sync_output_begin() + "\033[2J\033[H" + sync_output_end())
        sys.stdout.flush()
        self.prev_lines = []

    def put_status_bar(self, text: str, row: Optional[int] = None) -> None:
        """Render a status bar at the bottom row."""
        if row is None:
            row = self.rows
        # Truncate/pad.
        line = truncate_disp(text, self.cols)
        line = line + " " * max(0, self.cols - disp_width(line))
        sys.stdout.write(f"\033[{row};1H" + line)
        sys.stdout.flush()


def tui_demo(caps: Optional[Caps] = None) -> int:
    """Run a full-screen TUI demo showing the renderer capabilities."""
    if caps is None:
        caps = get_caps()
    if not caps.motion or not sys.stdout.isatty():
        print("TUI demo requires an interactive terminal.")
        return 1
    renderer = TUIRenderer(caps)
    renderer.enter_alt_screen()
    try:
        frame = 0
        spin_chars = caps.glyphs["spin"]
        while True:
            key = renderer.read_key(0.05)
            if key in ("q", "Q", "\x03"):  # q or Ctrl+C
                break
            if key == "r":
                renderer.update_size()
            # Build frame.
            lines: List[str] = []
            lines.append(_c("┌" + "─" * (renderer.cols - 2) + "┐", "bright_cyan", "bold"))
            lines.append(_c("│ " + gradient_text("Revolver TUI Demo", (0, 200, 255), (255, 120, 200), caps, enabled=True).ljust(renderer.cols - 4) + " │", "bright_cyan"))
            lines.append(_c("├" + "─" * (renderer.cols - 2) + "┤", "bright_cyan"))
            for i in range(3, renderer.rows - 2):
                spin = spin_chars[frame % len(spin_chars)]
                if i == 5:
                    lines.append(_c("│ ", "bright_cyan") + f"{spin} Working... frame {frame}  cols={renderer.cols} rows={renderer.rows}".ljust(renderer.cols - 4) + _c(" │", "bright_cyan"))
                elif i == 7:
                    bar = context_bar(frame % 100 / 100.0, width=min(20, renderer.cols - 20))
                    lines.append(_c("│ ", "bright_cyan") + f"Progress: {bar}".ljust(renderer.cols - 4) + _c(" │", "bright_cyan"))
                elif i == 9:
                    lines.append(_c("│ ", "bright_cyan") + _c("Press q to quit, r to resize", "gray").ljust(renderer.cols - 4) + _c(" │", "bright_cyan"))
                else:
                    lines.append(_c("│", "bright_cyan") + " " * (renderer.cols - 2) + _c("│", "bright_cyan"))
            lines.append(_c("└" + "─" * (renderer.cols - 2) + "┘", "bright_cyan", "bold"))
            renderer.render(lines)
            frame += 1
    finally:
        renderer.exit_alt_screen()
    print("TUI demo exited.")
    return 0



__all__ = ['TUIRenderer', 'tui_demo']
