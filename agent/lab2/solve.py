import os, time

class Block:
    """One fixed status block redrawn in place (for a visible terminal tab)."""

    def __init__(self, title, on=True, limit_s=None):
        self.title, self.on, self.t0, self.limit, self.last = title, on, time.time(), limit_s, 0
        self.phase, self.events = "", []

    def event(self, msg):
        self.events = (self.events + [msg])[-3:]
        if not self.on:
            print(msg, flush=True)

    def __call__(self, done, total, doing):
        if not self.on or time.time() - self.last < 1.0:
            return
        self.last = time.time()
        try:
            w = os.get_terminal_size().columns - 2
        except OSError:
            w = 110
        el = time.time() - self.t0
        pct = int(100 * done / max(total, 1))
        if self.limit:
            pct_t = int(100 * el / self.limit)
            eta = time.strftime("%H:%M", time.localtime(self.t0 + self.limit))
        else:
            pct_t, eta = pct, "-"
        bar = "#" * (pct // 4) + "." * (25 - pct // 4)
        lines = [f"{self.title}   {time.strftime('%H:%M:%S')}", f"phase: {self.phase}",
                 f"[{bar}] {pct}%  {done}/{total} actions   elapsed {int(el // 60)}m{int(el % 60):02d}s   "
                 f"time budget {pct_t}% (hard stop {eta})", f"doing now: {doing}"] + ["  " + e for e in self.events]
        os.system("cls")
        print("\n".join(l[:w] for l in lines), flush=True)
