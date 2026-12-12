"""Seeded simulator fixtures and full-state assertions used only by regression tests."""
from collections import Counter
from dataclasses import dataclass, replace
from random import Random

from custom.climb_tower_neural.critic.environment import legal_actions
from custom.climb_tower_neural.critic.vendor import stella_sim as sim
from custom.climb_tower_neural.critic.vendor.stella_sim import (
    Action, PublicState, InvalidState, Source, F, ZERO, ONE,
    MODEL_VERSION, FORCED_PHASES, ROUTE, PRICES, EMPTY_STOCK, EVENT_DATA,
    _select, _bern, _enhance_prob, _enhance_latent,
    _enhance_posterior, _shelf, _advance, _regular_page, _event_draw, _weighted_fraction,
)


@dataclass(frozen=True, slots=True)
class Latent:
    gE: int = 0
    fE: int = 0
    gC: int = 0
    fC: int = 0


def sample_latent(state, rng):
    e = state.eBel[_weighted_fraction(rng, tuple(row[2] for row in state.eBel))]
    c = state.cBel[_weighted_fraction(rng, tuple(row[2] for row in state.cBel))]
    return Latent(e[0], e[1], c[0], c[1])


def initial_843() -> PublicState:
    """The explicit ordered 8+4+3 preset given in specification section 1.3."""
    pools = ((6,0,6),(6,6,0,0,6,6,6,0,6),
             (6,0,6),(6,6,0,0,0,0,0,0,0),
             (6,0,0),(0,6,6,0,0,0,0,0,0))
    return PublicState(pools=pools, cap=sum(map(sum, pools)))


def _enhance(s: PublicState, rng: Random, latent: Latent) -> tuple[PublicState, Latent]:
    eligible = [row[:4] for row in s.H if row[3] < 6 for _ in range(row[4])]
    if not eligible:
        raise InvalidState("no enhancement candidates")
    picked = sorted(rng.sample(eligible, min(3, len(eligible))))
    p = _enhance_prob(latent.gE, latent.fE)
    b = _bern(rng, p.numerator, p.denominator)
    ng, nf = _enhance_latent(latent.gE, latent.fE, b)
    visible_b = None if all(row[3] == 5 for row in picked) else b
    eBel = _enhance_posterior(s.eBel, visible_b)
    offer = tuple((0, *row, min(6, row[3]+1+int(b)), 0) for row in picked)
    return (replace(s, phase="ENHANCE_PAGE", offer=offer, eBel=eBel),
            replace(latent, gE=ng, fE=nf))


def _event_option(s: PublicState, a: Action, rng: Random) -> PublicState:
    if s.eventId!=121 and s.eventId not in s.seen:
        raise InvalidState("displayed event must already count as seen")
    t = replace(s,phase="ADVANCE",eventId=0,eventOptions=())
    if a.kind == "SKIP_EVENT":
        return t
    cost,outcomes = EVENT_DATA[s.eventId][2][a.index]
    probabilities = tuple(F(row[0],row[1]) for row in outcomes)
    n,d,delta,kind,scope = outcomes[_weighted_fraction(rng,probabilities)]
    t = replace(t,coins=t.coins+delta)
    if kind == "none":
        return t
    if scope == "support_random":
        src = Source(kind,"bound",2+rng.randrange(2))
    else:
        src = Source(kind,"main" if scope=="main" else "any")
    return replace(t,phase="DRAW",source=src)


def step(s: PublicState, a: Action, rng: Random, latent: Latent) -> tuple[PublicState, Latent]:
    if a.kind == "SELECT":
        return _select(s,a.index), latent
    if a.kind == "REROLL":
        return replace(s,coins=s.coins-40,phase="DRAW",offer=()), latent
    if a.kind == "BUY":
        stock = [list(row) for row in s.stock]; stock[a.type-1][a.index-1] -= 1
        t = replace(s,coins=s.coins-a.price,stock=tuple(map(tuple,stock)),phase="DRAW",offer=(),
                    source=Source("regular","main" if a.type==2 else "any",0,"SHOP"))
        return t, latent
    if a.kind == "ENHANCE":
        t = replace(s,coins=s.coins-a.price,freeEnhance=False,
                    paidIndex=s.paidIndex if s.freeEnhance else min(6,s.paidIndex+1),
                    source=Source("regular","any",0,"SHOP",False))
        return _enhance(t,rng,latent)
    if a.kind == "RESTOCK":
        return _shelf(replace(s,coins=s.coins-100,restocks=s.restocks-1),rng), latent
    if a.kind == "LEAVE":
        return replace(s,phase=s.shopReturnPhase,stock=EMPTY_STOCK,offer=(),source=None,paidIndex=0,firstInitial=False),latent
    if a.kind in ("EVENT_OPTION","SKIP_EVENT"):
        return _event_option(s,a,rng),latent
    if a.kind == "ADVANCE":
        return _advance(s,rng,latent)
    if a.kind == "CONFIRM_CORE":
        return replace(s,phase="ADVANCE"),latent
    if a.kind == "GENERATE_PAGE":
        return _regular_page(s,rng),latent
    if a.kind == "GENERATE_EVENT":
        return _event_draw(s,rng),latent
    if a.kind == "OPEN_SHOP":
        return _shelf(s,rng,initial=True),latent
    raise InvalidState("unrecognized action")


def validate_state(s: PublicState) -> None:
    """Validate a COMPLETE software snapshot; never fill missing history."""
    if not isinstance(s,PublicState):
        raise InvalidState("INVALID_PUBLIC_STATE_TYPE")
    if not isinstance(s.model,str):
        raise InvalidState("UNSUPPORTED_MODEL_VERSION")
    if s.model != MODEL_VERSION:
        raise InvalidState("MODEL_VERSION_MISMATCH",s.model)
    integer_fields=("node","floor","cap","h","coins","paidIndex","restocks","shopOrdinal","k","eventId")
    for name in integer_fields:
        if type(getattr(s,name)) is not int:
            raise InvalidState("DIRECT_STATE_REQUIRES_INTEGER",name)
    for name in ("P","Q","freeEnhance","firstInitial"):
        if type(getattr(s,name)) is not bool:
            raise InvalidState("DIRECT_STATE_REQUIRES_BOOLEAN",name)
    for name in ("H","pools","stock","offer"):
        rows=getattr(s,name)
        if not isinstance(rows,tuple) or any(not isinstance(row,tuple) for row in rows):
            raise InvalidState("DIRECT_STATE_REQUIRES_IMMUTABLE_TUPLES",name)
        if any(type(v) is not int for row in rows for v in row):
            raise InvalidState("DIRECT_STATE_REQUIRES_INTEGER",name)
    for name in ("seen","eventOptions"):
        values=getattr(s,name)
        if not isinstance(values,tuple) or any(type(v) is not int for v in values):
            raise InvalidState("DIRECT_STATE_REQUIRES_INTEGER_TUPLE",name)
    for name in ("eBel","cBel"):
        rows=getattr(s,name)
        if not isinstance(rows,tuple) or any(not isinstance(row,tuple) for row in rows):
            raise InvalidState("DIRECT_STATE_REQUIRES_IMMUTABLE_TUPLES",name)
        if any(type(v) is not int for row in rows for v in row[:-1]):
            raise InvalidState("DIRECT_STATE_REQUIRES_INTEGER",name)
    phases=FORCED_PHASES|frozenset(("PAGE","ENHANCE_PAGE","EVENT","SHOP","END"))
    if not isinstance(s.model,str) or not s.model or s.phase not in phases:
        raise InvalidState("UNKNOWN_STATE_MODEL_OR_PHASE")
    if not 1<=s.node<=len(ROUTE)+1 or not 0<=s.floor<=20:
        raise InvalidState("ROUTE_POSITION_OUT_OF_RANGE")
    if s.floor!=(0 if s.node==1 else ROUTE[s.node-2][1]):
        raise InvalidState("FLOOR_NODE_MISMATCH")
    if s.cap<0 or not 0<=s.h<=10 or not 0<=s.k<=4:
        raise InvalidState("NEGATIVE_OR_OUT_OF_RANGE_RESOURCE")
    if not 0<=s.paidIndex<=6 or not 0<=s.restocks<=2 or not 0<=s.shopOrdinal<=4:
        raise InvalidState("SHOP_COUNTER_OUT_OF_RANGE")
    if s.freeEnhance and s.paidIndex!=0:raise InvalidState("FREE_ENHANCEMENT_WITH_PAID_HISTORY")
    if s.h>=10 and s.Q:raise InvalidState("NONCANONICAL_Q_AT_H10")
    if len(s.stock)!=2 or any(len(row)!=3 or any(n<0 for n in row) for row in s.stock):
        raise InvalidState("INVALID_STOCK")
    if sum(map(sum,s.stock))>8:raise InvalidState("STOCK_EXCEEDS_EIGHT_SLOTS")
    if len(s.pools)!=6 or any(not 0<=x<=6 for p in s.pools for x in p):
        raise InvalidState("INVALID_ORDERED_POOLS")
    if any(len(row)!=5 for row in s.H):raise InvalidState("INVALID_H_SHAPE")
    if any(r not in (1,2,3) or q not in (1,2) or not 0<=t<=6 or not 1<=l<=6 or n<1 for r,q,t,l,n in s.H):
        raise InvalidState("INVALID_LEARNED_CATEGORY")
    if len({row[:4] for row in s.H})!=len(s.H) or tuple(sorted(s.H))!=s.H:
        raise InvalidState("NONCANONICAL_H")
    if sum(row[4] for row in s.H)>36:
        raise InvalidState("LEARNED_COUNT_EXCEEDS_36")
    if s.cap!=sum(row[2]*row[4] for row in s.H)+sum(map(sum,s.pools)):
        raise InvalidState("TARGET_CAP_POOL_H_MISMATCH")
    for role in (1,2,3):
        for quality,expected in ((1,3),(2,9)):
            total=sum(row[4] for row in s.H if row[0]==role and row[1]==quality)+len(s.pools[2*(role-1)+quality-1])
            if total!=expected:
                raise InvalidState("ROLE_QUALITY_CATALOGUE_MISMATCH",(role,quality,total,expected))
    for name,width in (("eBel",3),("cBel",3)):
        bel=getattr(s,name)
        if not bel or any(len(row)!=width for row in bel):raise InvalidState("INVALID_BELIEF_SHAPE",name)
        if any(not isinstance(row[-1],F) or row[-1]<=0 for row in bel) or sum((row[-1] for row in bel),ZERO)!=ONE:
            raise InvalidState("INVALID_BELIEF_MASS",name)
        if any(not 0<=row[0]<=5 or not 0<=row[1]<=3 or (row[0]==5 and row[1]!=0) for row in bel):
            raise InvalidState("INVALID_BELIEF_COUNTER",name)
        if len({row[:-1] for row in bel})!=len(bel):raise InvalidState("DUPLICATE_BELIEF_ROWS",name)
    if s.source is not None:
        src=s.source
        if not isinstance(src,Source) or src.rarity not in ("regular","common","rare") or src.roleMode not in ("any","main","bound"):
            raise InvalidState("INVALID_POTENTIAL_SOURCE")
        if type(src.boundRole) is not int or type(src.rerollAllowed) is not bool:
            raise InvalidState("DIRECT_SOURCE_REQUIRES_CANONICAL_TYPES")
        if src.returnPhase not in ("ADVANCE","SHOP","END") or (src.roleMode=="bound" and src.boundRole not in (1,2,3)):
            raise InvalidState("INVALID_POTENTIAL_SOURCE_BINDING")
    if s.phase in ("DRAW","PAGE","ENHANCE_PAGE") and s.source is None:
        raise InvalidState("SOURCE_REQUIRED_FOR_POTENTIAL_PHASE")
    if s.phase in ("PAGE","ENHANCE_PAGE"):
        if not 1<=len(s.offer)<=3 or any(len(c)!=7 for c in s.offer):raise InvalidState("INVALID_VISIBLE_OFFER")
        old_counts=Counter()
        for c in s.offer:
            new,r,q,t,old,level,idx=c
            if r not in (1,2,3) or q not in (1,2) or not 0<=t<=6 or not 1<=level<=6:
                raise InvalidState("INVALID_VISIBLE_CANDIDATE")
            if new==1:
                if s.phase!="PAGE" or old!=0 or level>3:raise InvalidState("INVALID_NEW_CANDIDATE")
                pool=s.pools[2*(r-1)+q-1]
                if not 1<=idx<=len(pool) or pool[idx-1]!=t:raise InvalidState("VISIBLE_NEW_POOL_MISMATCH")
            elif new==0:
                old_counts[(r,q,t,old)]+=1
                if idx!=0 or not 1<=old<6 or level not in ({old+1} if s.phase=="PAGE" else {min(6,old+1),min(6,old+2)}):
                    raise InvalidState("INVALID_OLD_CANDIDATE")
            else:raise InvalidState("INVALID_CANDIDATE_NEW_FLAG")
        counts={row[:4]:row[4] for row in s.H}
        if any(n>counts.get(cat,0) for cat,n in old_counts.items()):raise InvalidState("VISIBLE_OLD_H_MISMATCH")
    elif s.offer:
        raise InvalidState("OFFER_OUTSIDE_SELECTION_PHASE")
    if 121 in s.seen or len(set(s.seen))!=len(s.seen) or any(e not in EVENT_DATA for e in s.seen):raise InvalidState("INVALID_EVENT_SEEN_SET")
    if s.phase=="EVENT":
        if (s.eventId!=121 and s.eventId not in s.seen) or s.eventId not in EVENT_DATA:raise InvalidState("EVENT_MUST_ALREADY_BE_SEEN")
        if any(e not in EVENT_DATA[s.eventId][2] for e in s.eventOptions) or 0 not in s.eventOptions:
            raise InvalidState("INVALID_CURRENT_EVENT_OPTIONS")


def heuristic_action(state: PublicState, actions: tuple[Action, ...] | None = None) -> Action:
    """Choose a deterministic action when building seeded shop fixtures."""
    actions = legal_actions(state) if actions is None else actions
    if not actions:
        raise ValueError("No action in a terminal state")
    if state.phase in ("PAGE", "ENHANCE_PAGE"):
        choices = [a for a in actions if a.kind == "SELECT"]
        def utility(action):
            new, _role, _quality, target, old, level, _index = state.offer[action.index-1]
            gain = min(target, level) - min(target, old)
            # A zero-valued potential can remain a future offer distractor.
            # Small tie-breaking terms do not block learned-policy decisions.
            return gain, int(target > 0), max(target-level, 0) * int(new), -action.index
        return max(choices, key=utility)
    if state.phase == "SHOP":
        enhances = [a for a in actions if a.kind == "ENHANCE"]
        if enhances and enhances[0].price == 0:
            return enhances[0]
        buys = [a for a in actions if a.kind == "BUY"]
        if buys:
            return min(buys, key=lambda a: (a.price, a.type))
        if enhances:
            return enhances[0]
        return next(a for a in actions if a.kind == "LEAVE")
    if state.phase == "EVENT":
        def utility(action):
            if action.kind == "SKIP_EVENT":
                return 0.0
            outcomes = sim.EVENT_DATA[state.eventId][2][action.index][1]
            return sum(n/d * (delta/100 + int(kind != "none"))
                       for n, d, delta, kind, _scope in outcomes)
        return max(actions, key=utility)
    if len(actions) == 1:
        return actions[0]
    raise ValueError(f"Unexpected decision phase: {state.phase}")
