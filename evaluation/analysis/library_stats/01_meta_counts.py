import json, os, collections, re
root=os.environ.get('LIBRARY_ROOT', 'Data/library')  # the app's library folder
C=collections.Counter; months=C(); status=C(); mode=C(); style=C(); keys=C(); files=C(); dumpkeys=C()
by_month_status=C(); langs=C(); n=0; bad=0
for d in sorted(os.listdir(root)):
    p=os.path.join(root,d)
    if not os.path.isdir(p): continue
    n+=1
    for f in os.listdir(p): files[f]+=1
    try: m=json.load(open(os.path.join(p,'meta.json')))
    except Exception: bad+=1; continue
    keys.update(m.keys())
    mo=d[:6]; months[mo]+=1
    st=m.get('status'); status[st]+=1; by_month_status[(mo,st)]+=1
    mode[m.get('mode')]+=1
    s=m.get('style') or {}; style[s.get('id') if isinstance(s,dict) else s]+=1
    t=m.get('topic','') or ''
    langs['non-ascii' if re.search(r'[^\x00-\x7f]',t) else 'ascii']+=1
    ip=os.path.join(p,'instance_dump.json')
    if os.path.exists(ip):
        try:
            j=json.load(open(ip)); dumpkeys.update(j.keys() if isinstance(j,dict) else ['<list>'])
        except Exception: pass
print('dirs',n,'bad_meta',bad)
for name,c in [('months',months),('status',status),('mode',mode),('style',style),('meta keys',keys),('files',files),('instance_dump keys',dumpkeys),('topic script',langs)]:
    print('##',name); [print('  ',k,v) for k,v in sorted(c.items(),key=lambda x:str(x[0]))]
print('## month x status'); [print('  ',k,v) for k,v in sorted(by_month_status.items(),key=lambda x:str(x[0]))]
