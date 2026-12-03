import json, os, collections, re, statistics as s, datetime as dt
root=os.environ.get('LIBRARY_ROOT', 'Data/library')  # the app's library folder
C=collections.Counter; route=C(); route_runs=0; nsrc=C(); fallback=0
you=[]; dur=[]; refs={'Storm':[], 'Co-Storm':[]}; tok=[]; auto_runs_with_routes=0
for d in sorted(os.listdir(root)):
    p=os.path.join(root,d)
    try: m=json.load(open(os.path.join(p,'meta.json')))
    except Exception: continue
    mode=m.get('mode') or 'Co-Storm'
    lp=os.path.join(p,'run.log')
    if os.path.exists(lp):
        txt=open(lp,errors='ignore').read()
        rs=re.findall(r'Routing to:\s*(\[[^\]]*\])',txt)
        if rs: route_runs+=1
        for r in rs:
            srcs=tuple(sorted(re.findall(r"'([a-z0-9_]+)'",r)))
            nsrc[len(srcs)]+=1
            for x in srcs: route[x]+=1
        fallback+=len(re.findall(r'fallback',txt,re.I)) and 0
    cp=os.path.join(p,'conversation.json')
    if mode=='Co-Storm' and os.path.exists(cp):
        try:
            c=json.load(open(cp)); you.append(sum(1 for t in c if isinstance(t,dict) and t.get('role')=='You'))
        except Exception: pass
    if m.get('status')=='completed':
        ip=os.path.join(p,'instance_dump.json')
        if os.path.exists(ip):
            try:
                j=json.load(open(ip)); n=len((j.get('knowledge_base') or {}).get('info_uuid_to_info_dict') or {})
                refs.setdefault(mode,[]).append(n)
            except Exception: pass
        if mode=='Storm':
            try:
                st=dt.datetime.strptime(m['archived_at'],'%Y%m%d_%H%M%S')
                # estimate end from report.md mtime (UTC) vs start (container local, assume UTC)
                en=dt.datetime.utcfromtimestamp(os.path.getmtime(os.path.join(p,'report.md')))
                mins=(en-st).total_seconds()/60
                if 0<mins<240: dur.append(mins)
            except Exception: pass
            lh=[os.path.join(r,f) for r,_,fs in os.walk(p) for f in fs if f=='llm_call_history.jsonl']
            t=0
            for f in lh:
                for line in open(f,errors='ignore'):
                    try:
                        u=json.loads(line).get('usage') or {}; t+=(u.get('prompt_tokens') or 0)+(u.get('completion_tokens') or 0)
                    except Exception: pass
            if t: tok.append(t)
def q(v):
    v=sorted(v); return f'n={len(v)} median={s.median(v):.1f} p25={v[len(v)//4]:.1f} p75={v[3*len(v)//4]:.1f}' if v else 'n=0'
print('runs with Auto routing lines',route_runs,'routing decisions',sum(nsrc.values()))
print('source selected (per decision)',route.most_common()); print('#sources per decision',sorted(nsrc.items()))
print('CoPilot "You" turns per session',q(you),'sessions>=1',sum(1 for x in you if x>0),'total',sum(you))
print('AutoPilot minutes (report mtime - start)',q(dur))
print('refs per completed report Storm',q(refs['Storm']),' Co-Storm',q(refs.get('Co-Storm',[])))
print('AutoPilot tokens/run',q(tok))
