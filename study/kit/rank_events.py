"""Exact paired inference over directed lower bounds. Keys and indices are 0-based.
Call after witness validation. Missing or unfinished bounds must be omitted or None.
"""
from itertools import permutations,combinations
from fractions import Fraction
def exact(x):
    if isinstance(x,float):raise TypeError('Use exact fractions, not a rounded score')
    return Fraction(x)
def summarize(scores,plus,full):
    """Return statuses in {True,False,None}. None is unresolved or not applicable."""
    rec=list(map(exact,scores))
    ids=range(len(rec))
    pairs=list(permutations(ids,2))
    if len(rec)<2: raise ValueError('Need >=2 alternatives')
    P={k:exact(v) for k,v in plus.items() if v is not None}
    F={k:exact(v) for k,v in full.items() if v is not None}
    if not (set(P)|set(F))<=set(pairs): raise ValueError('Unexpected pair')
    def any3(values):
        v=list(values)
        return True if True in v else None if None in v else False
    def all3(values):
        v=list(values)
        return False if False in v else None if None in v else True
    def mis(pair,severity):
        # A nonpositive recommendation rules out a strictly positive subset minimum.
        i,k=pair
        if rec[i]<=rec[k] or P.get(pair,1)<=0:return False
        if pair in F and F[pair]>0:return False
        if severity=='reverse' and pair in F and F[pair]>=0:return False
        if severity=='tie' and pair in F and F[pair]!=0:return False
        if pair not in P or pair not in F:return None
        return True
    for i,k in pairs:
        d=rec[i]-rec[k]
        if F.get((i,k),P.get((i,k),d))>P.get((i,k),d) or P.get((i,k),d)>d:
            raise ValueError('Violated set inclusion')
    def status(lows,ij):
        i,k=ij
        if rec[i]<=rec[k]:return False
        return lows[ij]>0 if ij in lows else None
    order=sorted(ids,key=lambda i:-rec[i])
    def assess(lows):
        return (all3(status(lows,(order[0],j)) for j in order[1:]),
                all3(status(lows,(i,j)) for i,j in zip(order,order[1:])))
    pw,po=assess(P);fw,fo=assess(F)
    def neg(ij):
        i,k=ij
        if rec[i]<rec[k]:return True
        return lowsign(F[ij]) if ij in F else None
    def lowsign(x):return x<0
    strict=any3(all3((neg((i,k)),neg((k,i)))) for i,k in combinations(ids,2))
    out=dict(rec_strict_order=len(set(rec))==len(rec),rec_unique_winner=rec[order[0]]>rec[order[1]],
             plus_invariant_winner=pw,full_invariant_winner=fw,
             plus_invariant_order=po,full_invariant_order=fo,full_any_reversal=strict)
    for key in ['any','tie','reverse']:
        out['overclaim_'+key]=any3(mis(ij,key) for ij in pairs)
    return out

if __name__=='__main__':
    from fractions import Fraction as Q
    a={(0,1):Q(1,20),(1,0):-Q(1,20)}
    b={(0,1):-Q(1,20),(1,0):-Q(1,20)}
    for x in [b,{},a,{(0,1):0}]:
        out=summarize([Q(1,20),0],a,x)
        assert out['overclaim_any']==(None if not x else x!=a)
        assert out['overclaim_reverse']==(None if not x else x==b)
        assert out['overclaim_tie']==(None if not x else x=={(0,1):0})
    out=summarize([0,0],{(0,1):0,(1,0):0},b)
    assert out['full_any_reversal'] and not out['overclaim_any'] and not out['rec_strict_order']
    print('Event tests passed')
