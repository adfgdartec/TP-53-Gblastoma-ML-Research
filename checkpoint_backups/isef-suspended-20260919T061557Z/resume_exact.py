#!/usr/bin/env python3
"""Resume the suspended sweep only if every saved PID still has the same identity."""
import json, os, signal, subprocess
from pathlib import Path
rows=json.loads(Path(__file__).with_name('processes.json').read_text())
for r in rows:
    pid=str(r['pid'])
    start=subprocess.check_output(['ps','-p',pid,'-o','lstart='],text=True).strip()
    cmd=subprocess.check_output(['ps','-p',pid,'-o','command='],text=True).strip()
    state=subprocess.check_output(['ps','-p',pid,'-o','state='],text=True).strip()
    if start != r['started'] or cmd != r['command'] or 'T' not in state:
        raise SystemExit(f"Refusing resume: PID {pid} is missing, changed, or not suspended. See README.md.")
os.killpg(rows[0]['pgid'],signal.SIGCONT)
print('Resumed original sweep and nine workers from their exact in-memory positions.')
