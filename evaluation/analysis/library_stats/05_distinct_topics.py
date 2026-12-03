import json, os, re
root=os.environ.get('LIBRARY_ROOT', 'Data/library')  # the app's library folder
topics=[]; nonlatin=0; n=0
for d in sorted(os.listdir(root)):
    p=os.path.join(root,d)
    if not os.path.isdir(p): continue
    try: m=json.load(open(os.path.join(p,'meta.json')))
    except Exception: continue
    t=(m.get('topic') or '').strip()
    if not t:
        try: t=(json.load(open(os.path.join(p,'instance_dump.json'))).get('runner_argument') or {}).get('topic','').strip()
        except Exception: t=''
    if not t: continue
    n+=1; topics.append(re.sub(r'\s+',' ',t.lower()))
    if re.search(r'[^\x00-\x7f]', t) and re.search(r'[　-鿿가-힯Ѐ-ӿ]', t): nonlatin+=1
print('sessions_with_topic', n, 'distinct_topics', len(set(topics)), 'nonlatin_script_topics', nonlatin)
