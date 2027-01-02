"""sfuzz.py SEED COUNT: sequences, optional values, functions with changing domains, counters without a bound."""
import random,sys,os,subprocess,tempfile,re,collections,signal
from concurrent.futures import ThreadPoolExecutor
B=os.environ['DB']; JAR=os.environ['DJ']; JAVA=os.environ['DV']
MIX=os.environ.get('MIX'); EDGE=os.environ.get('EDGE'); FAST=os.environ.get('FAST')
class G:
    def __init__(g,seed):
        g.r=random.Random(seed*13+5); g.n=0; g.sym=g.r.random()<.35; g.risky=g.r.random()<.35
        if MIX: g.kinds=g.r.choice([['none','i'],['none','t'],['none','r'],['none','S'],['s','i'],['s','i','t'],['i','t'],['none','i','t'],['s','r'],['s','b'],['none','s','i']]+([['i','r','r2'],['none','r','r2'],['r','r2'],['i','f','t'],['none','f','t'],['i','F']] if EDGE else []))
    def c(g,*a): return g.r.choice(a)
    def v(g): g.n+=1; return f'v{g.n}'
    def pick(g,o): return '('+g.r.choice(o)()+')'
    def nm(g,e,t): return [(lambda v=v:v) for v,k in e if k==t]*3
    def node(g,d,e):
        o=g.nm(e,'n') or ([lambda:'n1',lambda:'n2'] if not g.sym else [lambda:'own'])
        if g.risky: o+=[lambda:'own',lambda:f'Head(q[{g.node(0,e)}]).from' if d else 'own',lambda:f'opt[{g.node(0,e)}].by']
        return g.pick(o)
    def num(g,d,e):
        o=[lambda:str(g.r.randint(0,2)),lambda:'cnt',lambda:f'Len(q[{g.node(0,e)}])',lambda:'Len(log)']+g.nm(e,'i')
        if d>0:
            I=lambda:g.num(d-1,e)
            o+=[lambda:f'{I()} + {g.c(1,2)}',lambda:f'{I()} - 1',lambda:f'Cardinality({g.doms(d-1,e)})',lambda:f'IF {g.bool(d-1,e)} THEN {I()} ELSE {I()}',lambda:f'Len({g.seq(d-1,e)})',lambda:f'IF opt[{g.node(0,e)}] = None THEN {I()} ELSE {I()}',lambda:f'IF Len(log) > 0 THEN log[Len(log)] ELSE {I()}',lambda:f'IF {g.num(0,e)} \\in DOMAIN log THEN log[{g.num(0,e)}] ELSE 0',lambda:f'({I()} % {g.c(2,3)})']
            if g.risky: o+=[lambda:f'log[{I()}]',lambda:'Head(log)',lambda:f'opt[{g.node(0,e)}].k',lambda:f'fun[{g.node(0,e)}]',lambda:f'({I()} \\div {I()})']
        return g.pick(o)
    def seq(g,d,e): # sequence of ints
        o=[lambda:'log',lambda:'log',lambda:'<<>>',lambda:f'<<{g.num(0,e)}>>']
        if d>0:
            S=lambda:g.seq(d-1,e)
            def sel():
                v=g.v(); return f'SelectSeq({S()}, LAMBDA {v} : {g.bool(d-1,e+[(v,"i")])})'
            def fn():
                v=g.v(); return f'[{v} \\in 1..{g.c("Len(log)",2,1)} |-> {g.num(d-1,e+[(v,"i")])}]'
            o+=[lambda:f'Append({S()}, {g.num(d-1,e)})',lambda:f'Append({S()}, {g.num(d-1,e)})',lambda:f'{S()} \\o {S()}',sel,fn,lambda:f'IF {g.bool(d-1,e)} THEN {S()} ELSE {S()}',lambda:f'SubSeq({S()}, {g.c(1,2)}, {g.c("Len(log)",1,2)})' if g.risky else 'SubSeq(log, 1, Len(log))',lambda:f'IF Len(log) > 0 THEN Tail(log) ELSE {S()}',lambda:f'IF Len(log) > 1 THEN [log EXCEPT ![{g.c(1,2)}] = {g.num(d-1,e)}] ELSE log']
            if g.risky: o+=[lambda:f'Tail({S()})']
        return g.pick(o)
    def doms(g,d,e):
        o=[lambda:'DOMAIN fun',lambda:'{}',lambda:'P',lambda:f'{{{g.node(0,e)}}}']
        if d>0:
            def fl():
                v=g.v(); return f'{{{v} \\in P : {g.bool(d-1,e+[(v,"n")])}}}'
            o+=[fl,lambda:f'{g.doms(d-1,e)} \\cup {g.doms(d-1,e)}',lambda:f'{g.doms(d-1,e)} \\ {{{g.node(0,e)}}}']
        return g.pick(o)
    def bool(g,d,e):
        n=lambda:g.node(0,e)
        o=[lambda:f'opt[{n()}] = None',lambda:f'{n()} \\in DOMAIN fun',lambda:f'q[{n()}] = <<>>',lambda:f'{g.num(0,e)} {g.c("<","=",">")} {g.num(0,e)}',lambda:f'{n()} = {n()}',lambda:'Len(log) < 3']
        if d>0:
            P=lambda:g.bool(d-1,e)
            def al(): v=g.v(); return f'\\{g.c("A","E")} {v} \\in {g.c("DOMAIN log","1..Len(log)")} : {g.bool(d-1,e+[(v,"i")]).replace("log[","log[")} /\\ log[{v}] >= 0'
            def an(): v=g.v(); return f'\\{g.c("A","E")} {v} \\in {g.doms(d-1,e)} : {g.bool(d-1,e+[(v,"n")])}'
            def qm(): v=g.v(); return f'\\{g.c("A","E")} {v} \\in DOMAIN q[{n()}] : TRUE'
            o+=[lambda:f'{P()} /\\ {P()}',lambda:f'{P()} \\/ {P()}',lambda:f'~{P()}',lambda:f'{P()} => {P()}',al,an,qm,lambda:f'{g.seq(d-1,e)} {g.c("=","#")} {g.seq(d-1,e)}',lambda:f'opt[{n()}] {g.c("=","#")} opt[{n()}]',lambda:f'q[{n()}] {g.c("=","#")} q[{n()}]',lambda:f'log \\in Seq({g.c("Int","Nat","0..3")})',lambda:f'{g.doms(d-1,e)} {g.c("=","\\subseteq")} {g.doms(d-1,e)}',lambda:f'(opt[{n()}] # None /\\ q[{n()}] # <<>>) => opt[{n()}] # None',lambda:f'fun = {g.fun(d-1,e)}',
                lambda w=g.v():f'(LET {w} == {n()} IN opt[{w}] # None /\\ opt[{w}].k {g.c("<",">","=")} {g.num(d-1,e)})',lambda w=g.v():f'(LET {w} == {n()} IN {w} \\in DOMAIN fun /\\ fun[{w}] {g.c("<",">","=")} {g.num(d-1,e)})',lambda w=g.v():f'(LET {w} == {n()} IN q[{w}] # <<>> /\\ Head(q[{w}]).from {g.c("=","#")} {n()})']
        if EDGE and d>0 and g.r.random()<.45:
            I=lambda:g.num(0,e); X,Y=g.bool(0,e),g.bool(0,e); R=g.c(X,f'({I()} \\div {I()}) = {I()}',f'log[{I()}] = {I()}',f'Head(log) = {I()}')
            L=lambda:g.c('log',f'[zl \\in 1..{g.c(3,4,5,15,16,17,31,32,33)} |-> zl]','<<>>')
            o=[lambda:f'({R} /\\ ({Y} /\\ {R}))',lambda:f'({R} \\/ ({Y} \\/ {R}))',lambda:f'(({Y} /\\ {R}) /\\ {R})',lambda:f'~({R} /\\ ({Y} => {R}))',
                lambda:f'Len({L()} \\o {L()}) {g.c("<","=",">")} {g.c(0,1,4,5,17,32,33,34)}',lambda:f'Len(SubSeq({L()}, {g.c(1,2,I())}, {g.c(I(),"Len(log)",f"{I()} \\div {I()}")})) {g.c("=","#")} {I()}',lambda:f'SubSeq(<<>>, 1, {I()} \\div {I()}) = <<>>',
                lambda:f'(IF {X} THEN <<>> ELSE <<1, 2>>) {g.c("=","#")} {L()}',lambda:f'Len(IF {X} THEN <<>> ELSE <<1, 2>>) = {I()}',
                lambda:f'{g.node(0,e)} \\in {g.c("SUBSET {1}","[P -> BOOLEAN]","Seq(P)","[k : 0..1]","P \\X P","SUBSET P","STRING","Nat","BOOLEAN")}',lambda:f'{g.c("log","fun",f"q[{n()}]",f"opt[{n()}]")} \\in {g.c("SUBSET {1}","[P -> Int]","[DOMAIN fun -> Int]","Seq(Int)","[k : 0..1, by : P]","Int \\X Int","[1..2 -> Int]","STRING")}',
                lambda:f'fun {g.c("=","#")} log',lambda:f'fun {g.c("=","#")} {g.c("<<1>>","[zi \\in 1..1 |-> 0]","[zi \\in {} |-> 0]","<<>>")}',lambda:f'DOMAIN fun {g.c("=","#","\\subseteq")} DOMAIN log',lambda:f'(fun @@ log) {g.c("=","#")} (log @@ fun)',lambda:f'{{log, fun}} # {{}}',lambda:f'Cardinality({{log, {g.c("fun","<<>>","<<1>>",f"q[{n()}]")}}}) = {g.c(1,2)}']
        return g.pick(o)
    def fun(g,d,e):
        o=[lambda:'fun',lambda:'fun']
        if d>0:
            def f(): v=g.v(); return f'[{v} \\in {g.doms(d-1,e)} |-> IF {v} \\in DOMAIN fun THEN fun[{v}] ELSE {g.num(d-1,e+[(v,"n")])}]'
            o+=[f,f,lambda:f'({g.node(0,e)} :> {g.num(d-1,e)}) @@ {g.fun(d-1,e)}',lambda:f'{g.fun(d-1,e)} @@ ({g.node(0,e)} :> {g.num(d-1,e)})',lambda:f'IF {g.bool(d-1,e)} THEN {g.fun(d-1,e)} ELSE fun']
        return g.pick(o)
    def mix(g,d,e):
        o=[]; K=g.kinds
        for k in K: o.append({'none':lambda:'None','i':lambda:g.num(d,e),'t':lambda:f'<<{g.num(0,e)}, {g.node(0,e)}>>','r':lambda:f'[k |-> {g.num(0,e)}]','s':lambda:g.c('"a"','"b"'),'r2':lambda:f'[z |-> {g.num(0,e)}]','f':lambda:f'({g.node(0,e)} :> {g.num(0,e)})','F':lambda:g.fun(0,e),'b':lambda:g.c('TRUE','FALSE'),'S':lambda:g.doms(d,e)}[k])
        o+=[lambda:f'mix[{g.node(0,e)}]']
        if d: o+=[lambda:f'IF {g.bool(d-1,e)} THEN {g.mix(d-1,e)} ELSE {g.mix(d-1,e)}',lambda:f'(CASE {g.bool(d-1,e)} -> {g.mix(d-1,e)} [] OTHER -> {g.mix(0,e)})']
        return g.pick(o)
    def mixed(g,e): # a condition on mix that often does not fail
        n=g.node(0,e); m=f'mix[{n}]'; K=g.kinds
        o=[lambda:f'{m} # None',lambda:f'{m} = None',lambda:f'{m} = {m}']
        if 'none' in K:
            if 'i' in K and len(K)==2: o+=[lambda:f'({m} # None /\\ {m} {g.c("<",">","=")} {g.num(0,e)})',lambda:f'({m} = None \\/ {m} \\in 0..{g.c(2,5)})']
            if 't' in K and len(K)==2: o+=[lambda:f'({m} # None /\\ {m}[1] = {g.num(0,e)})',lambda:f'({m} # None => {m}[2] = {g.node(0,e)})']
            if 'r' in K: o+=[lambda:f'({m} = None \\/ {m}.k >= {g.num(0,e)})']
            if 'S' in K: o+=[lambda:f'({m} # None /\\ {g.node(0,e)} \\in {m})']
        if g.risky: o+=[lambda:f'{m} = {g.mix(0,e)}',lambda:f'{m} \\in {{{g.mix(0,e)}, {g.mix(0,e)}}}',lambda:f'{m} = mix[{g.node(0,e)}]',lambda:f'{m} \\in {g.c("0..3","STRING","BOOLEAN","Nat","SUBSET P","{None}")}']
        return g.pick(o)
    def act(g):
        p=g.v(); e=[(p,'n')]; pre=f'\\E {p} \\in P : '
        if g.r.random()<.35: m=g.v(); pre+=f'\\E {m} \\in P : '; e.append((m,'n'))
        vs=['q','opt','fun','log','cnt','own']+(['mix'] if MIX else []); g.r.shuffle(vs); k=g.r.randint(1,3); ch=vs[:k]; parts=[g.bool(g.c(1,2),e) for _ in range(g.c(0,0,0,1,1))]+([g.mixed(e)] if MIX and g.r.random()<.5 else [])
        n=lambda:g.node(0,e); msg=lambda:f'[from |-> {n()}, n |-> {g.num(1,e)}]'
        for v in ch:
            parts.append({'q':lambda:g.c(f"Len(q[{p}]) < 2 /\\ q' = [q EXCEPT ![{p}] = Append(@, {msg()})]",f"q[{p}] # <<>> /\\ q' = [q EXCEPT ![{p}] = Tail(@)]",f"q' = [q EXCEPT ![{p}] = <<>>]",f"q[{p}] # <<>> /\\ q' = [q EXCEPT ![{p}] = Tail(@), ![{n()}] = <<Head(q[{p}])>>]"),
              'opt':lambda:g.c(f"opt' = [opt EXCEPT ![{p}] = None]",f"opt' = [opt EXCEPT ![{n()}] = [by |-> {n()}, k |-> {g.num(1,e)}]]",f"opt' = [opt EXCEPT ![{p}] = opt[{n()}]]",f"opt[{p}] # None /\\ opt' = [opt EXCEPT ![{p}].k = @ + 1]"),
              'fun':lambda:f"fun' = {g.fun(2,e)}",'log':lambda:f"log' = {g.seq(2,e)}",
              'cnt':lambda:g.c("cnt' = cnt + 1",f"cnt' = {g.num(1,e)}","cnt' = cnt + 1"),'own':lambda:f"own' = {g.node(1,e)}",'mix':lambda:g.c(f"mix' = [mix EXCEPT ![{n()}] = {g.mix(2,e)}]",f"mix' = [mix EXCEPT ![{n()}] = {g.mix(1,e)}]",f"mix' = [{p}x \\in P |-> {g.mix(1,e+[(p+'x','n')])}]")}[v]())
        if k<len(vs): parts.append('UNCHANGED <<'+', '.join(vs[k:])+'>>')
        return pre+'('+' /\\ '.join(f'({x})' for x in parts)+')'
def spec(seed):
    g=G(seed); acts=[g.act() for _ in range(g.r.randint(4,7))]; b=g.r.choice([1,1,2,2,3,5,9]); w=g.v()
    inv=f'\\A {w} \\in P : '+g.bool(3,[(w,'n')])+(f' /\\ ({g.mixed([(w,"n")])} \\in BOOLEAN)' if MIX else '')
    t='---- MODULE Spec ----\nEXTENDS Integers, FiniteSets, Sequences, TLC\nCONSTANTS n1, n2, P, None\nVARIABLES q, opt, fun, log, cnt, own'+(', mix' if MIX else '')+'\nSym == Permutations(P)\n'
    t+='Init == q = [p \\in P |-> <<>>] /\\ opt = [p \\in P |-> None] /\\ fun = [p \\in {} |-> 0] /\\ log = <<>> /\\ cnt = 0 /\\ own \\in P'+(f' /\\ mix = [p \\in P |-> {dict(none="None",i="0",s=chr(34)+"a"+chr(34),r="[k |-> 0]")[g.kinds[0]]}]' if MIX else '')+'\n'
    t+=''.join(f'A{i} == {a}\n' for i,a in enumerate(acts))+'Next == '+' \\/ '.join(f'A{i}' for i in range(len(acts)))
    t+=f'\nInv == ({inv}) \\in BOOLEAN\nCon == cnt < {b} /\\ cnt > -3 /\\ Len(log) < 3 /\\ (\\A p \\in DOMAIN fun : fun[p] < {b+1} /\\ fun[p] > -3) /\\ (\\A i \\in DOMAIN log : log[i] < {b+1} /\\ log[i] > -3) /\\ \\A p \\in P : (opt[p] = None \\/ (opt[p].k < {b} /\\ opt[p].k > -3)) /\\ \\A i \\in DOMAIN q[p] : q[p][i].n < {b} /\\ q[p][i].n > -3\n====\n'
    return t,'CONSTANTS n1 = n1 n2 = n2 P = {n1, n2} None = None\nINIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT Con\nCHECK_DEADLOCK FALSE\n'+('SYMMETRY Sym\n' if g.sym else '')
def run(c,d,env={},t=40):
    p=subprocess.Popen(c,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env={**os.environ,**env},start_new_session=True)
    try: o,_=p.communicate(timeout=t)
    except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); p.communicate(); return 'timeout',None,None,''
    m=re.findall(r'(\d+) states generated, (\d+) distinct states found',o); g=re.findall(r'graph search is (\d+)',o)
    return p.returncode,(m[-1] if m and p.returncode==0 else None),(g[-1] if g else None),([l for l in o.splitlines() if 'rror:' in l]+[''])[0][:130]
def one(seed):
    t,c=spec(seed)
    with tempfile.TemporaryDirectory() as d:
        open(d+'/Spec.tla','w').write(t); open(d+'/Spec.cfg','w').write(c)
        y=off=run([B,'-workers','1','--max-states','60000','Spec.tla'],d,{'DIODOR_TYPED':'off'},6)
        if y[0]=='timeout' or 'max' in y[3].lower() or y[0]==4: return seed,'large',''
        if y[0]==150: return seed,'parse',y[3]
        y=run([B,'-workers','1','Spec.tla'],d,{'DIODOR_TYPED':'only'},20)
        if 'typed engine' in y[3]: return seed,'declined',y[3]
        if y[0]!=0: return seed,'BAD',str(y)
        z=run([B,'-workers','3','Spec.tla'],d,{'DIODOR_TYPED':'only'},20)
        if z!=y: return seed,'WORKERS',f'{y} {z}'
        if FAST and off[0]==0 and off[1][1]==y[1][1] and off[2]==y[2]: return seed,'same',f'typed {y}'
        k=run([JAVA,'-XX:+UseSerialGC','-Xmx700m','-cp',JAR,'tlc2.TLC','-workers','1','-metadir',d+'/m','Spec'],d)
        if k[0]=='timeout': return seed,'tlc-slow',''
        return seed,'same' if k[:3]==y[:3] else 'WRONG',f'typed {y} tlc {k}'
if __name__=='__main__':
    a,n=int(sys.argv[1]),int(sys.argv[2])
    if n==0: print(*spec(a),sep='\n'); sys.exit()
    cnt=collections.Counter(); why=collections.Counter(); sizes=[]
    with ThreadPoolExecutor(int(os.environ.get('J','4'))) as ex:
        for s,k,i in ex.map(one,range(a,a+n)):
            cnt[k]+=1
            if k in('WRONG','BAD','WORKERS'): print(k,s,i,flush=True)
            if k in('declined','parse'): why[k+' '+i[-80:]]+=1
            if k=='same': sizes.append(int(re.search(r"\('\d+', '(\d+)'",i)[1]))
    print(dict(cnt),'distinct states median',sorted(sizes)[len(sizes)//2] if sizes else 0,'max',max(sizes or [0])); [print('  ',v,k) for k,v in why.most_common(9)]
