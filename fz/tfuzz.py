"""tfuzz.py SEED COUNT [tlc]: random specs; typed engine vs ordinary engine (and TLC)."""
import random,sys,os,subprocess,tempfile,re,glob,collections
from concurrent.futures import ThreadPoolExecutor
B=os.environ['DB']; JAR=os.environ['DJ']; JAVA=os.environ['DV']; N=os.environ['DN']; os.makedirs(N+'/sym',exist_ok=True)
class G:
    def __init__(g,seed): g.r=random.Random(seed); g.n=0; g.risky=g.r.random()<0.6
    def c(g,*a): return g.r.choice(a)
    def var(g): g.n+=1; return f'v{g.n}'
    def int(g,d,e):
        o=[lambda:str(g.r.randint(0,3)),lambda:'x',lambda:'x',lambda:'r.a']+[(lambda v=v:v) for v,t in e if t=='i']*2
        if d>0:
            I=lambda:g.int(d-1,e)
            o+=[lambda:f'({I()} + {I()}) % 4',lambda:f'({I()} * {I()}) % 4',lambda:f'IF {g.bool(d-1,e)} THEN {I()} ELSE {I()}',
                lambda:f'Cardinality({g.set(d-1,e)}) % 4',lambda:f'f[{I()} % 3]',lambda:f'({I()} \\div {g.c(1,2,3)})',
                lambda:g.let(d,e,'i'),lambda:f'[a |-> {I()}, b |-> {I()}].{g.c("a","b")}',lambda:f'<<{I()}, {I()}>>[{g.c(1,2)}]',
                lambda:f'Pick({I()}, {I()})',lambda:g.fun(d-1,e)+f'[{I()} % 3]',lambda:f'({I()} - {I()}) % 4']
            if g.risky: o+=[lambda:f'f[{I()}]',lambda:g.choose(d,e),lambda:g.choose(d,e),lambda:f'(CASE {g.bool(d-1,e)} -> {I()} [] {g.bool(d-1,e)} -> {I()})',
                lambda:f'<<{I()}, {I()}>>[{I()}]',lambda:f'Part({I()})']
        return '('+g.r.choice(o)()+')'
    def choose(g,d,e):
        v=g.var(); return f'CHOOSE {v} \\in {g.set(d-1,e)} : {g.bool(d-1,e+[(v,"i")])}'
    def let(g,d,e,t):
        v=g.var(); k=g.c('i','s','b'); mk={'i':g.int,'s':g.set,'b':g.bool}
        return f'LET {v} == {mk[k](d-1,e)} IN {mk[t](d-1,e+[(v,k)])}'
    def set(g,d,e):
        o=[lambda:'s',lambda:'s',lambda:'{'+', '.join(str(g.r.randint(0,3)) for _ in range(g.r.randint(0,3)))+'}',lambda:'(0..3)']+[(lambda v=v:v) for v,t in e if t=='s']*2
        if d>0:
            T=lambda:g.set(d-1,e)
            def flt(): v=g.var(); return f'{{{v} \\in {T()} : {g.bool(d-1,e+[(v,"i")])}}}'
            def mp(): v=g.var(); return f'{{{g.int(d-1,e+[(v,"i")])} : {v} \\in {T()}}}'
            o+=[lambda:f'({T()} \\cup {T()})',lambda:f'({T()} \\cap {T()})',lambda:f'({T()} \\ {T()})',flt,flt,mp,mp,lambda:f'{{{g.int(d-1,e)}, {g.int(d-1,e)}}}',
                lambda:f'IF {g.bool(d-1,e)} THEN {T()} ELSE {T()}',lambda:g.let(d,e,'s'),lambda:f'({g.int(d-1,e)}..{g.int(d-1,e)})',lambda:f'UNION {{{T()}, {T()}}}']
        return '('+g.r.choice(o)()+')'
    def fun(g,d,e):
        v=g.var(); return '('+g.c('f',f'[{v} \\in 0..2 |-> {g.int(d-1 if d>0 else 0,e+[(v,"i")])}]',f'[f EXCEPT ![{g.int(0,e)} % 3] = {g.int(max(d-1,0),e)}]',f'[f EXCEPT ![{g.c(0,1,2)}] = (@ + 1) % 4]')+')'
    def bool(g,d,e):
        i0=lambda:g.int(0,e)
        o=[lambda:f'{i0()} = {i0()}',lambda:f'{i0()} \\in s',lambda:'r.b',lambda:'m = "a"',lambda:f'{i0()} < {i0()}',lambda:g.c('TRUE','FALSE')]+[(lambda v=v:v) for v,t in e if t=='b']*2
        if d>0:
            P=lambda:g.bool(d-1,e); I=lambda:g.int(d-1,e); T=lambda:g.set(d-1,e)
            def q(k):
                v=g.var(); return f'{k} {v} \\in {T()} : {g.bool(d-1,e+[(v,"i")])}'
            o+=[lambda:f'{P()} /\\ {P()}',lambda:f'{P()} \\/ {P()}',lambda:f'~{P()}',lambda:f'{P()} => {P()}',lambda:f'{P()} <=> {P()}',lambda:q('\\A'),lambda:q('\\E'),lambda:q('\\A'),lambda:q('\\E'),
                lambda:f'{I()} {g.c("=","#","<",">","<=",">=")} {I()}',lambda:f'{I()} {g.c("\\in","\\notin")} {T()}',lambda:f'{T()} {g.c("=","\\subseteq")} {T()}',lambda:g.let(d,e,'b'),
                lambda:f'{g.fun(d-1,e)} = {g.fun(d-1,e)}',lambda:f'{g.fun(d-1,e)} \\in [0..2 -> {T()}]',lambda:f'[a |-> {I()}, b |-> {P()}] \\in [a : {T()}, b : BOOLEAN]',
                lambda:f'{T()} \\in SUBSET {T()}',lambda:f'IF {P()} THEN {P()} ELSE {P()}',lambda:f'<<{I()}, {I()}>> = <<{I()}, {I()}>>',lambda:f'{I()} \\in {I()}..{I()}',lambda:f'r = [a |-> {I()}, b |-> {P()}]',lambda:f'm \\in {{"a", {g.c(chr(34)+"b"+chr(34),chr(34)+"c"+chr(34))}}}']
            if g.risky: o+=[lambda:f'(CASE {P()} -> {P()} [] {P()} -> {P()})',lambda:f'{I()} \\in {{{I()}, Part({I()})}}',lambda:f'[a |-> {I()}, b |-> Part({I()})].a = {I()}',lambda:f'({I()} = "a") \\/ TRUE' if g.r.random()<.2 else P()]
        return '('+g.r.choice(o)()+')'
    def act(g,d):
        un=['x','s','f','r','m']; g.r.shuffle(un); k=g.r.randint(1,3); ch=un[:k]; parts=[]; e=[]
        pre=''
        for _ in range(g.c(0,0,1,1,2)): parts.append(g.bool(d,e))
        binds=[]
        if g.r.random()<.6:
            v=g.var(); dom=g.set(1,e); e=e+[(v,'i')]; binds.append(f'\\E {v} \\in {dom} : ')
        for v in ch:
            if v=='x': parts.append(g.c(f"x' = {g.int(d,e)}",f"x' \\in {g.set(1,e)}",f"x' = {g.int(d,e)}"))
            if v=='s': parts.append(f"s' = {g.set(d,e)}")
            if v=='f': parts.append(f"f' = {g.fun(d,e)}")
            if v=='r': parts.append(g.c(f"r' = [r EXCEPT !.a = {g.int(d,e)}]",f"r' = [a |-> {g.int(d,e)}, b |-> {g.bool(d,e)}]",f"r' = [r EXCEPT !.b = {g.bool(d,e)}, !.a = @]"))
            if v=='m': parts.append(f"m' = {g.c(chr(34)+'a'+chr(34),chr(34)+'b'+chr(34),'(IF '+g.bool(d,e)+' THEN m ELSE '+chr(34)+'c'+chr(34)+')')}")
        if g.r.random()<.4: parts.append(g.bool(1,e))
        if g.r.random()<.3: parts.append(f'({g.bool(1,e)} \\/ {g.bool(1,e)})')
        if g.r.random()<.15:
            v=g.var(); parts.append(f'(\\A {v} \\in {g.c("{0, 1}","s")} : \\E w{v} \\in {{0, {v}}} : {g.bool(0,e+[(v,"i"),("w"+v,"i")])})')
        if len(un)>k: parts.append('UNCHANGED <<'+', '.join(un[k:])+'>>')
        if len(un)>k and g.r.random()<.4: parts.insert(g.r.randint(0,len(parts)-1),parts.pop())
        body=''.join(binds)+'('+' /\\ '.join(parts)+')'
        if g.r.random()<.15: body=f'IF {g.bool(1,[])} THEN {body} ELSE FALSE'
        return body
def spec(seed):
    g=G(seed); acts=[g.act(2) for _ in range(g.r.randint(2,5))]; p=g.bool(3,[]); q=g.bool(2,[])
    inv=f'({p}) \\/ ({q})'
    con=g.r.random()<.3
    t='---- MODULE Spec ----\nEXTENDS Integers, FiniteSets\nVARIABLES x, s, f, r, m\nPick(a, b) == IF a < b THEN a ELSE b\nPart(i) == [j \\in 1..2 |-> j][i]\nInit == /\\ x \\in 0..3 /\\ s \\in SUBSET {0, 2} /\\ f = [i \\in 0..2 |-> 0] /\\ r = [a |-> 0, b |-> FALSE] /\\ m = "a"\n'
    t+=''.join(f'A{i} == {a}\n' for i,a in enumerate(acts))+'Next == '+' \\/ '.join(f'A{i}' for i in range(len(acts)))+f'\nInv == {inv}\nCon == {q}\n====\n'
    c='INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK '+('TRUE' if seed%2 else 'FALSE')+'\n'+('CONSTRAINT Con\n' if con else '')
    return t,c
def stats(o):
    m=re.findall(r'(\d+) states generated, (\d+) distinct',o); d=re.findall(r'graph search is (\d+)',o)
    return (m[-1] if m else None,d[-1] if d else None)
def one(seed,tlc):
    t,c=spec(seed)
    with tempfile.TemporaryDirectory(dir=N+'/sym') as d:
        open(d+'/Spec.tla','w').write(t); open(d+'/Spec.cfg','w').write(c)
        def go(mode,w):
            p=subprocess.run([B,'-workers',w,d+'/Spec.tla'],cwd=d,capture_output=True,text=True,timeout=60,env={**os.environ,'DIODOR_TYPED':mode}); return p.returncode,p.stdout+p.stderr
        ty=go('only','1')
        r=re.search(r'typed engine: (.*)',ty[1])
        if r: return seed,'declined',r[1]
        if ty[0]!=0: return seed,'BAD',f'exit {ty[0]} {ty[1][-600:]}'
        four=go('only','4')
        if stats(four[1])!=stats(ty[1]) or four[0]: return seed,'WORKERS',f'{stats(ty[1])} {stats(four[1])}'
        off=go('off','1')
        res='same' if off[0]==0 and stats(off[1])==stats(ty[1]) else 'offdiff'
        info=f'typed {stats(ty[1])} off {off[0]} {stats(off[1])} {off[1][-160:] if off[0] else ""}'
        if tlc or res=='offdiff':
            p=subprocess.run([JAVA,'-XX:+UseSerialGC','-Xmx800m','-jar',JAR,'-workers','1','-metadir',d+'/m','Spec'],cwd=d,capture_output=True,text=True,timeout=300)
            ts=stats(p.stdout); same=p.returncode==0 and ts==stats(ty[1])
            info+=f' tlc {p.returncode} {ts}'
            if not same: return seed,'WRONG',info+p.stdout[-300:]
            res='same' if res=='same' else 'tlc-only'
        return seed,res,info
if __name__=='__main__':
    a,n=int(sys.argv[1]),int(sys.argv[2]); tlc=len(sys.argv)>3
    cnt=collections.Counter(); why=collections.Counter(); sizes=[]
    with ThreadPoolExecutor(3) as ex:
        for seed,k,i in ex.map(lambda s:one(s,tlc),range(a,a+n)):
            cnt[k]+=1
            if k in('BAD','WRONG','WORKERS'): print(k,seed,i[:700],flush=True)
            if k=='declined': why[i[:70]]+=1
            if k in('same','tlc-only'): sizes.append(int(re.search(r"\('(\d+)', '(\d+)'",i)[2]))
    print(dict(cnt),'distinct states median',sorted(sizes)[len(sizes)//2] if sizes else 0,'max',max(sizes or [0])); [print(v,k) for k,v in why.most_common(12)]
