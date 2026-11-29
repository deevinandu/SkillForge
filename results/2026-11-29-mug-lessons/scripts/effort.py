"""Effort per Claude Code session: dev_eval calls, seeds evaluated, tool calls, wall time, from its log."""
import glob, json, re, sys
from datetime import datetime
for d in sys.argv[1:]:
    ts, ev, seeds, tools = [], 0, 0, 0
    for f in glob.glob(d + "/*.jsonl"):
        for line in open(f):
            try: x = json.loads(line)
            except Exception: continue
            if "timestamp" in x: ts.append(datetime.fromisoformat(x["timestamp"].replace("Z", "+00:00")))
            if x.get("type") != "assistant": continue
            for c in x.get("message", {}).get("content", []):
                if isinstance(c, dict) and c.get("type") == "tool_use":
                    tools += 1
                    cmd = str(c.get("input", {}).get("command", ""))
                    for m in re.finditer(r"\./dev_eval(?:\s+(\d+))?", cmd):
                        ev += 1; seeds += int(m.group(1) or 30)
    mins = (max(ts) - min(ts)).total_seconds() / 60 if ts else 0
    print(f"{d.split('sf-runs-')[-1][:40]:40s} dev_eval {ev:3d}  dev seeds {seeds:5d}  tool calls {tools:3d}  wall {mins:5.1f} min")
