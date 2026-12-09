"""Exact 0/1 knapsack batch solver.

Reads the single file in /input, writes one optimal value per case to
/output/<id>.out.  Every case is solved exactly by the cheapest of:

* all-fit sum (every usable item fits),
* a capacity DP whose whole row is packed into one Python integer
  (one fixed-width bit field per capacity, maxima taken field-wise with
  carry-free integer arithmetic, so each item costs ~10 big-int ops),
* the same packed DP run over values (the complement problem: the
  heaviest set of items to leave out whose value is at most u),
* meet in the middle over two halves for n <= 30.
"""
import os


def cap_dp(ws, vs, W, UB):
    # f[c] = best value with weight <= c, for c = 0..W, one bit field per c.
    # Every field and every candidate f[c-w] + v (c <= W) is the value of
    # a feasible set, so it is <= UB < 2**F.
    F = UB.bit_length()
    S = F + 1                   # one guard bit above each field
    L = W + 1
    ones = ((1 << (S * L)) - 1) // ((1 << S) - 1)
    H = ones << F               # all guard bits
    A = 0
    for w, v in zip(ws, vs):
        # field c of d: 2**F + f[c-w] + v - f[c]   (c >= w)
        #               2**F - f[c]                (c <  w)
        # its guard bit survives exactly where taking the item is >= .
        d = ((A + v * ones) << (w * S)) + H - A
        g = d & H
        A += d & (g - (g >> F))
    return A >> (W * S)


def val_dp(ws, vs, W, V, T):
    # Complement: g[u] = largest total weight of a set whose value <= u.
    # Keeping the rest gives value >= V - u at weight T - g[u]; the answer
    # is V - (smallest u with g[u] >= T - W).
    F = T.bit_length()
    S = F + 1
    # Greedy by value density gives a feasible value lb, so the answer is
    # >= lb and only u <= U = V - lb has to be represented.
    r = [v / w for w, v in zip(ws, vs)]
    room = W
    lb = 0
    for i in sorted(range(len(ws)), key=r.__getitem__, reverse=True):
        w = ws[i]
        if w <= room:
            room -= w
            lb += vs[i]
    U = V - lb
    if U <= 0:
        return V
    L = U + 1
    ones = ((1 << (S * L)) - 1) // ((1 << S) - 1)
    H = ones << F
    A = 0
    for w, v in zip(ws, vs):
        d = ((A + w * ones) << (v * S)) + H - A
        g = d & H
        A += d & (g - (g >> F))
    need = T - W
    FM = (1 << F) - 1
    lo, hi = 0, U                # g[U] >= need (complement of the greedy set)
    while lo < hi:
        mid = (lo + hi) >> 1
        if (A >> (mid * S)) & FM >= need:
            hi = mid
        else:
            lo = mid + 1
    return V - lo


def _sorted_sums(keys, limit, mask):
    # Subset keys (weight << s | value) below limit, ascending, pruned to
    # the value front: a partial subset that is no lighter and no more
    # valuable than another stays so under every extension, so dropping it
    # loses nothing (subset states only; no item is ever discarded).
    L = [0]
    prune = True
    for k in keys:
        L += [y for x in L if (y := x + k) < limit]
        L.sort()                # two ascending runs: one merge
        if prune:
            n0 = len(L)
            m = -1
            L = [x for x in L if (y := x & mask) > m and (m := y) >= 0]
            prune = n0 < 512 or len(L) * 8 < n0 * 7   # stop once it stops paying
    if not prune:
        m = -1
        L = [x for x in L if (y := x & mask) > m and (m := y) >= 0]
    return L


def mitm(ws, vs, W, V):
    SH = V.bit_length()
    FL = 1 << SH                # flag bit: marks a query key
    mask = FL - 1
    S1 = SH + 1
    h = len(ws) >> 1
    # Second half: key = weight << S1 | value (sums never carry between the
    # parts and never reach the flag bit, as every value sum is < FL).
    keys = [(w << S1) | v for w, v in zip(ws[h:], vs[h:])]
    # along the front value rises with weight
    FB = _sorted_sums(keys, (W + 1) << S1, mask)
    # First half, built directly as queries: key = room << S1 | FL | value
    # where room = W - weight.  Each item adds value - (weight << S1).
    # room >= 0  <=>  key >= FL.  Front order here is descending key.
    L = [(W << S1) | FL]
    prune = True
    for w, v in zip(ws[:h], vs[:h]):
        k = v - (w << S1)
        L += [y for x in L if (y := x + k) >= FL]
        L.sort()                # two ascending runs: one merge
        if prune:
            n0 = len(L)
            m = -1
            L = [x for x in reversed(L) if (y := x & mask) > m and (m := y) >= 0]
            L.reverse()
            prune = n0 < 512 or len(L) * 8 < n0 * 7
    if prune:
        M = L
    else:
        m = -1
        M = [x for x in reversed(L) if (y := x & mask) > m and (m := y) >= 0]
    # A query sorts after every FB key of weight <= room (exact fill
    # included) and before every heavier one, so after one merge the last
    # FB key seen before a query is its best partner.
    M += FB
    M.sort()
    cur = 0
    return max([(x & mask) + cur for x in M
                if x & FL or (cur := x & mask) < 0])


def solve_case(wt, vt, W):
    # wt, vt: the case's weight and value tokens, in input order
    if W <= 0 or not wt:
        return 0
    # A weight token of D characters is below 10**D, so if N such weights
    # fit even at that bound, every item fits: no weight needs parsing.
    if len(wt) * 10 ** max(map(len, wt)) <= W:
        return sum(map(int, vt))
    ws = list(map(int, wt))
    if max(ws) > W:
        # unusable items (weight > W) never fit; their values are not parsed
        vs = [int(t) for w, t in zip(ws, vt) if w <= W]
        if not vs:
            return 0
        ws = [w for w in ws if w <= W]
    else:
        vs = list(map(int, vt))
    if 0 in vs:
        # an item worth 0 never changes the optimum
        it = [(w, v) for w, v in zip(ws, vs) if v]
        if not it:
            return 0
        ws = [p[0] for p in it]
        vs = [p[1] for p in it]
    T = sum(ws)
    V = sum(vs)
    if T <= W:
        return V
    n = len(ws)
    # Estimated costs in microseconds (calibrated locally): packed DP cost
    # grows with items x row bits, meet in the middle with 2**(n/2).
    cap = n * (0.6 + (W + 1) * (V.bit_length() + 1) * 0.00038)
    val = n * (0.6 + (V + 1) * (T.bit_length() + 1) * 0.00038)
    mm = (1 << ((n + 1) >> 1)) * 1.2 if n <= 30 else float('inf')
    if mm < cap and mm < val:
        return mitm(ws, vs, W, V)
    if cap <= val:
        # a feasible set holds at most W // min weight items
        ub = (W // min(ws)) * max(vs)
        return cap_dp(ws, vs, W, ub if ub < V else V)
    return val_dp(ws, vs, W, V, T)


def main():
    names = sorted(os.listdir('/input'))      # the rules promise exactly one
    names = [f for f in names if f.endswith('.in')] or names
    name = names[0]
    with open('/input/' + name, 'rb') as fh:
        A = fh.read().split()
    out = []
    if A:
        t = int(A[0])
        p = 1
        for _ in range(t):
            N = int(A[p])
            W = int(A[p + 1])
            p += 2
            e = p + 2 * N
            out.append(solve_case(A[p:e:2], A[p + 1:e:2], W))
            p = e
    base = name[:-3] if name.endswith('.in') else name
    os.makedirs('/output', exist_ok=True)
    with open('/output/' + base + '.out', 'w') as fh:
        fh.write('\n'.join(map(str, out)) + '\n')


if __name__ == '__main__':
    main()
