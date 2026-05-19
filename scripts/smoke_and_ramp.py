#!/usr/bin/env python3
import concurrent.futures as cf
import json, time, urllib.request
from pathlib import Path
ROOT=Path('.')
RUN=Path((ROOT/'current_run.txt').read_text().strip())
API='http://127.0.0.1:8000/v1/chat/completions'
MODEL='gemma4-31b-it-nvfp4-native'
def chat(prompt,max_tokens=256):
    data={'model':MODEL,'messages':[{'role':'user','content':prompt}],'temperature':0,'max_tokens':max_tokens,'stream':False}
    req=urllib.request.Request(API,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    t=time.time()
    with urllib.request.urlopen(req,timeout=300) as r: obj=json.loads(r.read().decode())
    msg=obj['choices'][0]['message']; text=(msg.get('content') or '')
    return {'seconds':time.time()-t,'tokens':obj.get('usage',{}).get('completion_tokens',0),'text':text[:1000]}
checks=[('arith','What is 19 + 23? Reply with only the number.','42'),('exact','Reply exactly: native nvfp4 ok','native nvfp4 ok'),('location','What state is Louisville in? Reply with only the state.','Kentucky'),('code','Write a Python fib(n) function. Code only.','def')]
smoke=[]
for n,p,needle in checks:
    r=chat(p,256); r['name']=n; r['ok']=needle.lower() in r['text'].lower(); smoke.append(r)
single=chat('Write a concise Python Mandelbrot escape-time renderer. Code only.',512)
def one(_): return chat('Write a concise Python Mandelbrot escape function. Code only.',256)
ramp=[]
for c in [1,2,4,8]:
    t=time.time(); rows=[]; errors=[]
    with cf.ThreadPoolExecutor(max_workers=c) as ex:
        futs=[ex.submit(one,i) for i in range(c)]
        for fut in futs:
            try: rows.append(fut.result())
            except Exception as e: errors.append(repr(e))
    sec=time.time()-t; toks=sum(r.get('tokens') or 0 for r in rows)
    ramp.append({'concurrency':c,'seconds':sec,'tokens':toks,'tok_s':(toks/sec if sec else 0),'errors':errors})
out={'smoke_passed':sum(r['ok'] for r in smoke),'smoke_total':len(smoke),'smoke':smoke,'single_long':{'seconds':single['seconds'],'tokens':single['tokens'],'tok_s':single['tokens']/single['seconds']},'ramp':ramp}
(RUN/'smoke_and_ramp.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
