"""tfuzz2.py SEED COUNT [tlc]: protocol-like random specs with model values, messages and nested functions."""
import random,sys,collections,re
from concurrent.futures import ThreadPoolExecutor
import tfuzz
import os
REC=os.environ.get('REC'); SYM=os.environ.get('SYM')
DEF='''RECURSIVE Sm(_)
Sm(S) == IF S = {} THEN 0 ELSE LET x == CHOOSE y \\in S : TRUE IN bal[x] + Sm(S \\ {x})
RECURSIVE Path(_, _)
Path(n, seen) == IF n \\in seen THEN seen ELSE Path(pr[n][1], seen \\cup {n})
RECURSIVE Cnt(_, _)
Cnt(n, k) == IF k <= 0 THEN 0 ELSE IF st[n] = "idle" THEN Cnt(pr[n][1], k - 1) ELSE 1 + Cnt(n, k - 2)
RECURSIVE Dn(_)
Dn(i) == IF i <= 0 THEN i ELSE IF i > 2 THEN Dn(i - 2) ELSE Dn(i - 1)
''' if REC else ''
class G:
    def __init__(g,seed): g.r=random.Random(seed*7+3); g.n=0; g.risky=g.r.random()<0.5
    def c(g,*a): return g.r.choice(a)
    def v(g): g.n+=1; return f'v{g.n}'
    def pick(g,o): return '('+g.r.choice(o)()+')'
    def names(g,e,t): return [(lambda v=v:v) for v,k in e if k==t]*3
    def node(g,d,e):
        o=[lambda:g.c('n1','n2','n3')]+g.names(e,'n')
        if SYM and g.names(e,'n') and g.r.random()<.995: o=g.names(e,'n')
        elif SYM: o=[lambda:'(CHOOSE nx \\in Node : st[nx] = "wait")' if g.r.random()<.3 else 'leader' if g.risky else 'n1']
        if d>0:
            v=lambda:None
            def ch(): v=g.v(); return f'CHOOSE {v} \\in Node : {g.bool(d-1,e+[(v,"n")])}'
            o+=[lambda:f'IF {g.bool(d-1,e)} THEN {g.node(d-1,e)} ELSE {g.node(d-1,e)}',lambda:f'IF leader = None THEN {g.node(0,e)} ELSE leader']
            if g.risky: o+=[ch,lambda:'leader']
        return g.pick(o)
    def num(g,d,e):
        o=[lambda:str(g.r.randint(0,2)),lambda:f'bal[{g.node(0,e)}]',lambda:f'bal[{g.node(0,e)}]']+g.names(e,'i')
        if d>0:
            I=lambda:g.num(d-1,e)
            def mx(): v,w=g.v(),g.v(); return f'LET S{v} == {g.nums(d-1,e)} \\cup {{0}} IN CHOOSE {v} \\in S{v} : \\A {w} \\in S{v} : {v} >= {w}'
            o+=[lambda:f'({I()} + {I()}) % 3',lambda:f'Cardinality({g.nodes(d-1,e)})',lambda:f'IF {g.bool(d-1,e)} THEN {I()} ELSE {I()}',lambda:f'Cardinality({g.msgs(d-1,e)}) % 3',mx,lambda:f'Max({I()}, {I()})',lambda:f'pr[{g.node(0,e)}][2]',lambda:f'Len(<<{I()}, {I()}>>)',lambda:f'<<{I()}, {I()}>>[2]']
            if g.risky: o+=[lambda:f'{g.msg(d-1,e)}.val',lambda:f'<<{I()}, {I()}>>[{I()}]']
        if d>0 and REC:
            def gl():
                v=g.v(); return f'LET {v} == {g.num(d-1,e)} IN IF {v} {g.c("<","<=",">","=","#")} {g.num(0,e)} THEN {g.num(d-1,e+[(v,"i")])} ELSE {v} + {g.num(0,e+[(v,"i")])}'
            o+=[lambda:f'Sm({g.nodes(d-1,e)}) % 3',lambda:f'Cnt({g.node(0,e)}, {g.num(0,e)})',lambda:f'Cardinality(Path({g.node(0,e)}, {{}}))',gl,gl,lambda:f'Dn({g.num(d-1,e)})']
        return g.pick(o)
    def nums(g,d,e):
        o=[lambda:f'votes[{g.node(0,e)}]',lambda:f'votes[{g.node(0,e)}]',lambda:g.c('{}','{0}','{0, 1}','0..2')]+g.names(e,'S')
        if d>0:
            S=lambda:g.nums(d-1,e)
            def mp(): v=g.v(); return f'{{{g.num(d-1,e+[(v,"n")])} : {v} \\in {g.nodes(d-1,e)}}}'
            def un(): v=g.v(); return f'UNION {{votes[{v}] : {v} \\in {g.nodes(d-1,e)}}}'
            def fl(): v=g.v(); return f'{{{v} \\in {S()} : {g.bool(d-1,e+[(v,"i")])}}}'
            o+=[lambda:f'{S()} \\cup {S()}',lambda:f'{S()} \\cap {S()}',lambda:f'{S()} \\ {S()}',mp,un,fl,lambda:f'{{{g.num(d-1,e)}}}']
        return g.pick(o)
    def nodes(g,d,e):
        o=[lambda:'Node',lambda:'Node',lambda:g.c('{}','{}' if SYM else '{n1}','Node' if SYM else '{n1, n3}')]+g.names(e,'N')
        if d>0:
            def fl(): v=g.v(); return f'{{{v} \\in Node : {g.bool(d-1,e+[(v,"n")])}}}'
            def mp(): v=g.v(); return f'{{{v}.from : {v} \\in {g.msgs(d-1,e)}}}'
            o+=[fl,fl,mp,lambda:f'{g.nodes(d-1,e)} \\ {{{g.node(d-1,e)}}}',lambda:f'{g.nodes(d-1,e)} \\cup {{{g.node(d-1,e)}}}']
        if d>0 and REC: o+=[lambda:f'Path({g.node(d-1,e)}, {{}})']*2
        return g.pick(o)
    def msg(g,d,e):
        o=[lambda:f'[type |-> "ask", from |-> {g.node(0,e)}, val |-> {g.num(max(d-1,0),e)}]',lambda:f'[type |-> "ack", from |-> {g.node(0,e)}]']+g.names(e,'m')*3
        return g.pick(o)
    def msgs(g,d,e):
        o=[lambda:'msgs',lambda:'msgs']
        if d>0:
            def fl(): v=g.v(); return f'{{{v} \\in msgs : {v}.type = {g.c(chr(34)+"ask"+chr(34),chr(34)+"ack"+chr(34))} /\\ {g.bool(d-1,e+[(v,"m")])}}}'
            o+=[fl,fl,lambda:f'msgs \\cup {{{g.msg(d-1,e)}}}',lambda:f'msgs \\ {{{g.msg(d-1,e)}}}']
        return g.pick(o)
    def bool(g,d,e):
        n=lambda:g.node(0,e)
        o=[lambda:f'st[{n()}] = {g.c(chr(34)+"idle"+chr(34),chr(34)+"wait"+chr(34),"None")}',lambda:f'leader {g.c("=","#")} {g.c("None",n())}',lambda:f'on[{n()}][{g.c(0,1)}]',lambda:f'{n()} = {n()}',lambda:f'{g.num(0,e)} \\in votes[{n()}]']+g.names(e,'b')
        o+=[(lambda m=m:f'{m}.type = "ask"') for m,k in e if k=='m']+[(lambda m=m:f'{m}.from = {n()}') for m,k in e if k=='m']+[(lambda m=m:f'{m}.type = "ask" /\\ {m}.val = {g.num(0,e)}') for m,k in e if k=='m']
        if d>0:
            P=lambda:g.bool(d-1,e)
            def q(k,dom,t):
                v=g.v(); return f'{k} {v} \\in {dom} : {g.bool(d-1,e+[(v,t)])}'
            def quorum(): 
                v,w=g.v(),g.v(); return f'\\E {v} \\in Quorum : \\A {w} \\in {v} : {g.bool(d-1,e+[(v,"N"),(w,"n")])}'
            def inner():
                v,w=g.v(),g.v(); return f'\\A {v} \\in Node : \\E {w} \\in msgs : {w}.from = {v} /\\ {g.bool(d-1,e+[(v,"n"),(w,"m")])}'
            o+=[lambda:f'{P()} /\\ {P()}',lambda:f'{P()} \\/ {P()}',lambda:f'~{P()}',lambda:f'{P()} => {P()}',lambda:q(g.c('\\A','\\E'),g.nodes(d-1,e),'n'),lambda:q(g.c('\\A','\\E'),g.msgs(d-1,e),'m'),lambda:q(g.c('\\A','\\E'),g.nums(d-1,e),'i'),lambda:q('\\E','SUBSET Node','N'),
                quorum,inner,lambda:f'{g.msg(d-1,e)} \\in {g.msgs(d-1,e)}',lambda:f'{g.num(d-1,e)} {g.c("<","<=","=","#",">")} {g.num(d-1,e)}',lambda:f'{g.nodes(d-1,e)} \\in Quorum',lambda:f'{g.nodes(d-1,e)} {g.c("=","\\subseteq")} {g.nodes(d-1,e)}',lambda:f'{g.nums(d-1,e)} \\subseteq {g.nums(d-1,e)}',
                lambda:f'votes = [votes EXCEPT ![{n()}] = {g.nums(d-1,e)}]',lambda:f'<<{n()}, {g.num(d-1,e)}>> = pr[{n()}]',lambda:f'pr[{n()}] \\in Node \\X (0..{g.c(1,2)})',lambda:f'{g.node(d-1,e)} {g.c("\\in","\\notin")} {g.nodes(d-1,e)}',lambda:f'msgs \\subseteq Message',lambda:f'on \\in [Node -> [0..1 -> BOOLEAN]]',
                *([lambda:(lambda v,X:f'\\{g.c("E","A")} {v} \\in Node : IF {v} = {X} THEN {g.c("TRUE","FALSE")} ELSE [zq \\in {{{X}}} |-> {g.c("TRUE","FALSE")}][{v}]')(g.v(),n()),lambda:(lambda v,X:f'[{v} \\in Node |-> IF {v} = {X} THEN 1 ELSE "s"] {g.c("=","#")} [{v} \\in Node |-> {g.c(1,2)}]')(g.v(),n()),lambda:f'[zf1 \\in Node |-> <<zf1 = {n()}, "s">>] {g.c("\\in","\\notin")} {{[zf2 \\in Node |-> <<{g.c("TRUE","FALSE")}, {g.c("1",chr(34)+"s"+chr(34))}>>]}}'] if SYM and g.risky else []),
                lambda:f'CASE {P()} -> {P()} [] OTHER -> {P()}',lambda:f'IF {P()} THEN {P()} ELSE {P()}']
            if g.risky: o+=[lambda:f'leader = {g.c("1",chr(34)+"x"+chr(34),"None","{}")}',lambda:f'st[{n()}] = {g.num(0,e)}',lambda:f'CASE {P()} -> {P()} [] {P()} -> {P()}',lambda:f'[type |-> 1] \\in msgs',lambda:f'st[leader] = "idle"']
        return g.pick(o)
    def act(g,d):
        un=['msgs','votes','st','bal','on','leader','pr']; g.r.shuffle(un); k=g.r.randint(1,3); ch=un[:k]; p=g.v(); e=[(p,'n')]; pre=f'\\E {p} \\in Node : '; parts=[]
        k2=g.r.random()
        if k2<.3: m=g.v(); pre+=f'\\E {m} \\in msgs : '; e.append((m,'m'))
        elif k2<.4: q=g.v(); pre+=f'\\E {q} \\in Quorum : '; e.append((q,'N'))
        elif k2<.5: q=g.v(); pre+=f'\\E {q} \\in 0..1 : '; e.append((q,'i'))
        for _ in range(g.c(0,1,1,2)): parts.append(g.bool(d,e))
        w=[]
        for v in ch:
            n=lambda:g.node(g.c(0,0,1),e)
            w.append({'msgs':lambda:f"msgs' = {g.c('msgs \\cup {'+g.msg(1,e)+'}','msgs \\cup {'+g.msg(1,e)+'}',g.msgs(d,e),'{'+g.msg(1,e)+', '+g.msg(1,e)+'}')}",
              'votes':lambda:g.c(f"votes' = [votes EXCEPT ![{n()}] = @ \\cup {g.nums(1,e)}]",f"votes' = [votes EXCEPT ![{n()}] = {g.nums(d,e)}, ![{n()}] = @ \\ {{0}}]",(lambda v:f"votes' = [{v} \\in Node |-> {g.nums(1,e+[(v,'n')])}]")(g.v())),
              'st':lambda:g.c(f"st' = [st EXCEPT ![{n()}] = {g.c(chr(34)+'idle'+chr(34),chr(34)+'wait'+chr(34),'None','st['+n()+']')}]",(lambda v:f"st' = [{v} \\in Node |-> IF {g.bool(1,e+[(v,'n')])} THEN \"wait\" ELSE st[{v}]]")(g.v())),
              'bal':lambda:g.c(f"bal' = [bal EXCEPT ![{n()}] = {g.num(d,e)}]",f"bal' = [bal EXCEPT ![{n()}] = (@ + 1) % 3]",(lambda v:f"\\E {v} \\in {g.nums(1,e)} : bal' = [bal EXCEPT ![{n()}] = {v}]")(g.v()),f"bal' \\in {{bal, [bal EXCEPT ![{n()}] = 0]}}"),
              'on':lambda:f"on' = [on EXCEPT ![{n()}][{g.c(0,1)}] = {g.c('~@',g.bool(1,e))}]",
              'leader':lambda:g.c(f"leader' = {g.c('None',g.node(d,e))}",f"leader' \\in {g.nodes(1,e)}",f"leader' \\in {g.nodes(0,e)} \\cup {{None}}"),
              'pr':lambda:g.c(f"pr' = [pr EXCEPT ![{n()}] = <<{n()}, {g.num(1,e)}>>]",f"pr' = [pr EXCEPT ![{n()}][2] = {g.num(1,e)}]")}[v]())
        parts+=w
        if len(un)>k: parts.append('UNCHANGED <<'+', '.join(un[k:])+'>>')
        if g.r.random()<.3: parts.insert(g.r.randint(0,len(parts)),g.bool(1,e))
        if g.r.random()<.15: parts.append(f"{g.c('leader','msgs','bal')}' {g.c('=','#')} {g.c('leader','msgs','bal')}" if g.risky else f"bal'[{p}] >= 0")
        return pre+'('+' /\\ '.join(parts)+')'
def spec(seed):
    g=G(seed); acts=[g.act(2) for _ in range(g.r.randint(2,4))]; W=lambda d:'\\A w0 \\in Node : '+g.bool(d,[('w0','n')]) if SYM else g.bool(d,[]); inv=W(3); con='('+W(1)+')'
    t='---- MODULE Spec ----\nEXTENDS Integers, FiniteSets, Sequences, TLC\nCONSTANTS n1, n2, n3, None\nVARIABLES msgs, votes, st, bal, on, leader, pr\nNode == {n1, n2, n3}\nSym == Permutations(Node)\nQuorum == {q \\in SUBSET Node : Cardinality(q) >= 2}\nMax(a, b) == IF a > b THEN a ELSE b\nMessage == [type : {"ask"}, from : Node, val : 0..2] \\cup [type : {"ack"}, from : Node]\n'
    t+=DEF
    t+='Init == msgs \\in {{}, {[type |-> "ask", from |-> n2, val |-> 1], [type |-> "ack", from |-> n1]}} /\\ votes = [n \\in Node |-> {}] /\\ st = [n \\in Node |-> "idle"] /\\ bal = [n \\in Node |-> 0] /\\ on = [n \\in Node |-> [i \\in 0..1 |-> FALSE]] /\\ leader \\in {None, n2} /\\ pr = [n \\in Node |-> <<n, 0>>]\n'
    t+=''.join(f'A{i} == {a}\n' for i,a in enumerate(acts))+'Next == '+' \\/ '.join(f'A{i}' for i in range(len(acts)))
    t+=f'\nInv == ({inv}) \\/ ({g.bool(1,[])})\nCon == Cardinality(msgs) <= 2 /\\ ({con} \\/ '+('\\A n \\in Node : bal[n]' if SYM else 'bal[n1]')+' <= 1)\n====\n'
    return t,'CONSTANTS n1 = n1 n2 = n2 n3 = n3 None = None\nINIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT Con\n'+('SYMMETRY Sym\n' if SYM else '')+'CHECK_DEADLOCK '+('TRUE' if seed%2 else 'FALSE')+'\n'
tfuzz.spec=spec
def one(s,tlc):
    try: return tfuzz.one(s,tlc)
    except Exception as x: return s,'TIMEOUT',type(x).__name__
if __name__=='__main__':
    a,n=int(sys.argv[1]),int(sys.argv[2]); tlc=len(sys.argv)>3
    if n==0: print(*spec(a),sep='\n'); sys.exit()
    cnt=collections.Counter(); why=collections.Counter(); sizes=[]
    with ThreadPoolExecutor(3) as ex:
        for seed,k,i in ex.map(lambda s:one(s,tlc),range(a,a+n)):
            cnt[k]+=1
            if k in('BAD','WRONG','WORKERS'): print(k,seed,i[:500],flush=True)
            if k=='declined': why[i[:70]]+=1
            if k in('same','tlc-only'): sizes.append(int(re.search(r"\('(\d+)', '(\d+)'",i)[2]))
    print(dict(cnt),'distinct states median',sorted(sizes)[len(sizes)//2] if sizes else 0,'max',max(sizes or [0])); [print(v,k) for k,v in why.most_common(14)]
