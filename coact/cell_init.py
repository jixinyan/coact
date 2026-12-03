"""The cell that runs first in each CoAct agent's sandbox: one function per Board operation, each a
``robot._call`` to the session, so the agent's cells call them by name.

News lists and the table of shared facts print one line per item (they stay a list of dicts and a dict of
dicts): every printed line goes back into the agent's next prompt.
"""

from __future__ import annotations

from collections.abc import Iterable

#: the operations whose list results print one line per item, and the line function each uses
COMPACT = {"inbox": "_news_line", "wait_inbox": "_news_line"}

HELPERS = '''
class _Rows(list):
    """A list whose printout is one line per item; the items stay as they are."""
    def __init__(self, items, line):
        super().__init__(items or [])
        self._line = line
    def __repr__(self):
        return "\\n".join(self._line(x) for x in self) if self else "[]"
    __str__ = __repr__
    def __reduce__(self):
        return (list, (list(self),))     # passed back to a call, it is a plain list on the other side

class _Facts(dict):
    """The shared facts by name, printed one line per fact; the facts stay dicts."""
    def __repr__(self):
        return "\\n".join(_fact_line(k, v) for k, v in self.items()) if self else "{}"
    __str__ = __repr__
    def __reduce__(self):
        return (dict, (dict(self),))

def _news_line(e):
    return f"[{e.get('kind')} from {e.get('from') or 'system'} @{float(e.get('t') or 0):.1f}s] {e.get('text')}"

def _fact_line(name, f):
    parts = [name + ":"]
    if f.get("xyz") is not None:
        parts.append("(" + ", ".join(f"{float(v):.3f}" for v in f["xyz"]) + ")")
    if f.get("err_m") is not None:
        parts.append(f"\\u00b1{float(f['err_m']) * 1000:.0f} mm")
    if f.get("size"):
        parts.append("size " + "\\u00d7".join(f"{float(v):.3f}" for v in f["size"]))
    if f.get("top") is not None:
        parts.append(f"top {float(f['top']):.3f}")
    parts.append(f"by {f.get('by')} at {float(f.get('t') or 0):.1f} s")
    rest = {k: v for k, v in f.items() if k not in ("xyz", "err_m", "size", "top", "by", "t", "views", "label",
                                                     "grip_yaw")}
    if rest:
        parts.append(", ".join(f"{k}: {v}" for k, v in rest.items()))
    return " ".join(parts)

def shared(name=None):
    if name is not None:
        return robot._call("shared", (name,), {})
    return _Facts(robot._call("shared", (), {}))
'''

#: the operations HELPERS defines itself
OWN = ("shared",)


def cell_init(names: Iterable[str]) -> str:
    out = [HELPERS]
    for name in names:
        if name in OWN:
            continue
        call = f"robot._call({name!r}, args, kwargs)"
        if name in COMPACT:
            call = f"_Rows({call}, {COMPACT[name]})"
        out.append(f"def {name}(*args, **kwargs):\n    return {call}\n")
    return "\n".join(out)
