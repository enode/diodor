"""conv.py SEED COUNT: sets that TLC does not list, and equal listed ones, stored, chosen and passed around."""
import random,sys,os,subprocess,tempfile,re,collections
from concurrent.futures import ThreadPoolExecutor
B=os.environ['DB']; JAR=os.environ['DJ']; JAVA=os.environ['DV']
SETS=['([d : {0}, aa : {0}] \\cup [d : {1}, aa : {0}])','[d : {0, 1}, aa : {0}]','{[d |-> 0, aa |-> 0], [d |-> 1, aa |-> 0]}','([d : {0, 1}, aa : {0}] \\cap [d : {0, 1}, aa : {0}])','{}','[f : {}]','[f : {1}]','[f : {1, 2}]','{[f |-> 1]}','{[f |-> 1], [f |-> 2]}','({} \\X {1})','({1} \\X {1, 2})','{<<1, 1>>}','{<<1, 2>>, <<1, 1>>}','[{} -> {1}]','[{1} -> {1}]','[1..2 -> {1}]','SUBSET {}','SUBSET {1}','{{}}','{{}, {1}}','{1}','{1, 2}','1..2','({} \\cup [f : {}])','([f : {1}] \\ {[f |-> 1]})','{r \\in [f : {1, 2}] : r.f = 1}','{r \\in [f : {1}] : FALSE}','UNION {{}, [f : {}]}','UNION {[f : {1}]}']
ITEMS=['[d |-> "s", bb |-> 0]','[d |-> 0, aa |-> "s"]','[d |-> 2, aa |-> 0]','1','2','<<>>','<<1, 1>>','[f |-> 1]','[f |-> 2]','[g |-> 1]','{}','{1}','"s"','TRUE','<<1>>']
def spec(seed):
    r=random.Random(seed); c=r.choice; n=[0]
    sym=r.random()<.3
    kind=c([[s for s in SETS if k in s] for k in ('d ','f :','\\X','->','SUBSET')]+[SETS]); kind=kind+['{}'] if kind is not SETS else SETS
    S=lambda:c(kind) if r.random()<.8 else c(SETS)
    def cond(): return c(['x = 1','v = 1','v = x','x < 2','y = 1']+(['p = First','First = q','p = q'] if sym else []))
    def val(d):
        o=[S,S,S]
        if d>0: o+=[lambda:f'(IF {cond()} THEN {val(d-1)} ELSE {val(d-1)})',lambda:f'(CASE {cond()} -> {val(d-1)} [] OTHER -> {val(d-1)})',lambda:f'(LET w == {val(d-1)} IN w)',lambda:f'G({val(d-1)})',lambda:f'(CHOOSE z \\in DOMAIN [k \\in {{{val(d-1)}}} |-> {c(["1","x","y"])}] : TRUE)' if r.random()<.5 else S(),lambda:f'({val(d-1)} {c(["\\cup","\\cap","\\"])} {val(d-1)})' if r.random()<.4 else S(),lambda:'s',lambda:f'(CHOOSE z \\in {{{val(d-1)}}} : TRUE)' if r.random()<.4 else 's']
        return c(o)()
    W=c([('%s','%s'),('<<1, %s>>','%s[2]'),('[a |-> 1, b |-> %s]','%s.b'),('<<1, <<%s>>>>','%s[2][1]'),('[i0 \\in 1..2 |-> %s]','%s[x]')])
    w,g=W[0]%val(1),W[1]
    stored=c([True,False])
    item=c(ITEMS) if r.random()<.8 else '(IF x = 1 THEN %s ELSE %s)'%(c(ITEMS),c(ITEMS))
    op=c(['\\in','\\notin','\\notin'])
    tests=[f'{item} {op} {val(2)}',f'T({val(2)})',f'U({w if not stored else "t"})',f'{{{item}}} \\subseteq {val(1)}',f'\\A q0 \\in {{{item}}} : q0 {op} {val(1)}',f'{val(1)} = {val(1)}',f'Cardinality({val(1)}) < 9']
    inv=c([tests[2]]*2+tests); inv=inv+(' \\/ '+c(tests) if r.random()<.2 else '')
    guard=c(['','','x = 1 => ','y # 1 \\/ '])
    t='---- MODULE Spec ----\nEXTENDS Integers, FiniteSets, Sequences, TLC\n'+('CONSTANTS P, a1, a2\nSym == Permutations(P)\nFirst == CHOOSE p0 \\in P : TRUE\n' if sym else '')+'VARIABLES x, y, s, t'+(', p, q' if sym else '')+'\n'
    pv='v == x\n'
    t+=pv+f'G(z) == z\nT(z) == {item} {op} z\nU(z) == x \\in 1..2 /\\ {item} {op} {g%"z"}\n'
    t+=f'Init == x \\in 1..2 /\\ y = 1 /\\ s = {S()} /\\ t = {W[0]%S()}'+(' /\\ p \\in P /\\ q \\in P' if sym else '')+'\n'
    nx=[f'x\' = 3 - x /\\ UNCHANGED <<y, s, t{", p, q" if sym else ""}>>',f'y = 1 /\\ y\' = 2 /\\ s\' = {val(1)} /\\ UNCHANGED <<x, t{", p, q" if sym else ""}>>',f'y = 1 /\\ y\' = 3 /\\ t\' = {w} /\\ UNCHANGED <<x, s{", p, q" if sym else ""}>>']
    t+='Next == '+' \\/ '.join(f'({n})' for n in nx)+f'\nInv == {guard}({inv})\nTot == Inv \\in BOOLEAN\n====\n'
    return t,('CONSTANTS a1 = a1 a2 = a2 P = {a1, a2}\nSYMMETRY Sym\n' if sym else '')+'INIT Init\nNEXT Next\nINVARIANT Tot\nCHECK_DEADLOCK FALSE\n'
def run(c,d,env={}):
    p=subprocess.run(c,cwd=d,capture_output=True,text=True,timeout=60,env={**os.environ,**env}); o=p.stdout+p.stderr
    m=re.findall(r'(\d+) states generated, (\d+) distinct',o); e=[l for l in o.splitlines() if 'rror:' in l]
    return p.returncode,(m[-1] if m and p.returncode==0 else None),(e or [''])[0][:120]
def one(seed):
    t,c=spec(seed)
    with tempfile.TemporaryDirectory() as d:
        open(d+'/Spec.tla','w').write(t); open(d+'/Spec.cfg','w').write(c)
        try: y=run([B,'-workers','1','Spec.tla'],d,{'DIODOR_TYPED':'only'})
        except subprocess.TimeoutExpired: return seed,'TIMEOUT',''
        if 'typed engine' in y[2] : return seed,'declined',y[2]
        if y[0]!=0: return seed,'parse' if y[0]==150 else 'other',y[2]
        k=run([JAVA,'-XX:+UseSerialGC','-Xmx500m','-cp',JAR,'tlc2.TLC','-workers','1','-metadir',d+'/m','Spec'],d)
        if k[:2]==y[:2]: return seed,'same',''
        o=run([B,'-workers','1','Spec.tla'],d,{'DIODOR_TYPED':'off'})
        return seed,'WRONG' if o[:2]==k[:2] or o[0]!=0 else 'both-differ',f'typed {y} tlc {k} off {o}'
if __name__=='__main__':
    a,n=int(sys.argv[1]),int(sys.argv[2])
    if n==0: print(*spec(a),sep='\n'); sys.exit()
    cnt=collections.Counter(); why=collections.Counter()
    with ThreadPoolExecutor(int(os.environ.get('J','4'))) as ex:
        for s,k,i in ex.map(one,range(a,a+n)):
            cnt[k]+=1
            if k in('WRONG','TIMEOUT'): print(k,s,i,flush=True)
            if k in('declined','parse','other'): why[k+' '+i[-90:]]+=1
    print(dict(cnt)); [print('  ',v,k) for k,v in why.most_common(7)]
