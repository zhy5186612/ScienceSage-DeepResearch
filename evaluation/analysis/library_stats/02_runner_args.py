import json, os, collections, re
root=os.environ.get('LIBRARY_ROOT', 'Data/library')  # the app's library folder
C=collections.Counter; rk=C(); vals=collections.defaultdict(C); logpat=C(); kbk=C()
for d in sorted(os.listdir(root)):
    p=os.path.join(root,d)
    ip=os.path.join(p,'instance_dump.json')
    if os.path.exists(ip):
        try: j=json.load(open(ip))
        except Exception: continue
        ra=j.get('runner_argument') or {}
        for k,v in ra.items():
            rk[k]+=1
            if isinstance(v,(str,int,float,bool)) or v is None: vals[k][str(v)[:40]]+=1
        kb=j.get('knowledge_base') or {}
        if isinstance(kb,dict): kbk.update(kb.keys())
    lp=os.path.join(p,'run.log')
    if os.path.exists(lp):
        txt=open(lp,errors='ignore').read()
        for pat in ['user','email','retriever','source','auto','patent','semantic','serper','bing','google','slr','internal','jtbd','feedback','elapsed','duration']:
            if re.search(pat,txt,re.I): logpat[pat]+=1
print('## runner_argument keys'); [print('  ',k,v) for k,v in rk.most_common()]
print('## scalar values (top 6 per key)')
for k,c in vals.items():
    if len(c)<=15: print('  ',k,dict(c.most_common(6)))
    else: print('  ',k,'<%d distinct>'%len(c))
print('## knowledge_base keys',dict(kbk))
print('## run.log files mentioning pattern',dict(logpat))
