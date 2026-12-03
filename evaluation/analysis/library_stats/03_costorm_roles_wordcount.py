import json, os, collections
root=os.environ.get('LIBRARY_ROOT', 'Data/library')  # the app's library folder
C=collections.Counter; roles=C(); runs_with_user=0; co=0; turns=[]; user_turns=[]; ex_keys=C(); refs=[]; rep_words=[]
for d in sorted(os.listdir(root)):
    p=os.path.join(root,d)
    try: m=json.load(open(os.path.join(p,'meta.json')))
    except Exception: continue
    if m.get('status')=='completed':
        try: rep_words.append(len(open(os.path.join(p,'report.md'),errors='ignore').read().split()))
        except Exception: pass
    ip=os.path.join(p,'instance_dump.json')
    if m.get('mode')=='Co-Storm' and os.path.exists(ip):
        try: j=json.load(open(ip))
        except Exception: continue
        co+=1
        h=j.get('conversation_history') or []
        r=[ (t.get('role') or t.get('speaker') or '?') if isinstance(t,dict) else '?' for t in h]
        if h and isinstance(h[0],dict): ex_keys.update(h[0].keys())
        roles.update(r); turns.append(len(h))
        u=sum(1 for x in r if 'guest' in str(x).lower() or 'user' in str(x).lower() or 'human' in str(x).lower())
        user_turns.append(u); runs_with_user+= u>0
    kb=None
import statistics as s
print('co-storm dumps',co,'runs with user turns',runs_with_user)
print('turn keys',dict(ex_keys)); print('roles',roles.most_common(15))
if turns: print('turns median',s.median(turns),'user turns median',s.median(user_turns),'max',max(user_turns))
if rep_words: print('completed report words: n',len(rep_words),'median',s.median(rep_words),'p25',sorted(rep_words)[len(rep_words)//4],'p75',sorted(rep_words)[3*len(rep_words)//4])
