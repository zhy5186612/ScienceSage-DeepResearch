# Read-only: CoPilot feedback split by recorded mode, for sessions created up to the snapshot date (default 20261128).
import json, os, sys, collections
root = os.environ.get('LIBRARY_ROOT', 'Data/library')  # the app's library folder
cutoff = os.environ.get('SNAPSHOT', '20261128')
C = collections.Counter
dirs = bad = 0; mode = C(); conv = C(); fb = C(); turns = C(); late = 0
for d in sorted(os.listdir(root)):
    p = os.path.join(root, d)
    if not os.path.isdir(p): continue
    if d[:8] > cutoff: late += 1; continue
    dirs += 1
    try: m = json.load(open(os.path.join(p, 'meta.json')))
    except Exception: bad += 1; continue
    md = m.get('mode') or 'None'; mode[md] += 1
    cp = os.path.join(p, 'conversation.json')
    if os.path.exists(cp):
        try:
            c = json.load(open(cp)); n = sum(1 for t in c if isinstance(t, dict) and t.get('role') == 'You')
            conv[md] += 1; turns[md] += n; fb[md] += n > 0
        except Exception: conv[md + ' (unreadable)'] += 1
print('snapshot<=', cutoff, 'dirs', dirs, 'bad_meta', bad, 'later dirs', late)
print('mode', dict(mode))
print('with conversation.json', dict(conv))
print('with >=1 user turn', dict(fb))
print('user turns', dict(turns))
