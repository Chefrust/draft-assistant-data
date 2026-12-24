"""Practice playoff best ball contests: fields of drafted teams scored over the simulated brackets.
Tells the player list how good a score has to be to help a normal team in each round."""
import numpy as np
from numba import njit, prange

SITES = {
    # Roster rules checked Dec 24, 2026. DraftKings: dknetwork.draftkings.com "NFL Playoff Best Ball 101".
    # Underdog: underdognetwork.com "NFL Playoffs Best Ball Strategy For Underdog Fantasy".
    'underdog': dict(rounds=10, te_slot=0, cap=(3, 4, 7, 3), need=(1, 1, 2, 0), group=(6, 6, 5), final=500),
    'draftkings': dict(rounds=12, te_slot=1, cap=(3, 4, 7, 3), need=(1, 1, 2, 1), group=(6, 6, 6), final=1000),
}
SEATS = 6
# How much of a player's day moves with his team's passing game, by position (QB, RB, WR, TE)
LOAD = np.array([.75, .1, .4, .4])


@njit(cache=True)
def lineup(sc, pos, n, te_slot):
    """Best starting lineup: QB, RB, two WR (or TE where the site shares the slot), TE slot, FLEX."""
    q = 0.0; r = np.zeros(2); w = np.zeros(4); t = np.zeros(2)
    for i in range(n):
        x = sc[i]
        if x <= 0: continue
        p = pos[i]
        if p == 0: q = max(q, x)
        elif p == 1:
            if x > r[0]: r[1] = r[0]; r[0] = x
            elif x > r[1]: r[1] = x
        elif p == 2 or te_slot == 0:
            for j in range(3):
                if x > w[j]:
                    for k in range(2, j, -1): w[k] = w[k - 1]
                    w[j] = x; break
        else:
            if x > t[0]: t[1] = t[0]; t[0] = x
            elif x > t[1]: t[1] = x
    if te_slot: return q + r[0] + w[0] + w[1] + t[0] + max(r[1], w[2], t[1])
    return q + r[0] + w[0] + w[1] + max(r[1], w[2])


@njit(cache=True)
def _pod(rank, pos, team, rounds, cap, need, noise, stack, mate, seat, hero_rank, hero_stack, hero_mate, roster):
    """One six-team snake draft. Everyone follows a list with human noise; [seat] follows the hero's."""
    n = len(rank); left = np.ones(n, np.bool_); have = np.zeros((6, 4), np.int64)
    for p in range(6 * rounds):
        rd = p // 6; s = p % 6 if rd % 2 == 0 else 5 - p % 6
        hero = s == seat
        rk = hero_rank if hero else rank; st = hero_stack if hero else stack; mt = hero_mate if hero else mate
        short = 0
        for q in range(4): short += max(0, need[q] - have[s, q])
        best = -1; low = 1e18; spread = 1.0 + .1 * p
        for i in range(n):
            if not left[i] or rk[i] > p + 40: continue
            q = pos[i]
            if have[s, q] >= cap[q]: continue
            if short >= rounds - rd and have[s, q] >= need[q]: continue
            c = rk[i] + (0.0 if hero else np.random.normal(0, spread))
            if st > 0 or mt > 0:
                k = 0; link = False
                for j in range(rd):
                    o = roster[s, j]
                    if team[o] == team[i]:
                        k += 1
                        if (pos[o] == 0) != (q == 0): link = True
                if link: c -= st
                if k: c -= mt
            if c < low: low = c; best = i
        if best < 0:
            for i in range(n):
                if left[i]: best = i; break
        roster[s, rd] = best; left[best] = False; have[s, pos[best]] += 1


@njit(parallel=True, cache=True)
def draft(pods, rank, pos, team, rounds, cap, need, noise, stack, mate, seat, hero_rank, hero_stack, hero_mate, seed):
    out = np.zeros((pods, 6, rounds), np.int64)
    for p in prange(pods):
        np.random.seed(seed + p)
        _pod(rank, pos, team, rounds, cap, need, noise, stack, mate, p % 6 if seat else -1, hero_rank, hero_stack, hero_mate, out[p])
    return out


def scores(n, mean, avail, pos, team, alive, level, quant, rng):
    """n practice postseasons: points for each player in each round, 0 when his team or he is out."""
    s = alive[rng.integers(0, len(alive), n)]
    out = np.zeros((n, 4, len(pos)), np.float32); load = LOAD[pos]
    for k in range(4):
        z = load * rng.standard_normal((n, 32))[:, team] + np.sqrt(1 - load ** 2) * rng.standard_normal((n, len(pos)))
        from scipy.special import ndtr
        u = ndtr(z) * (quant.shape[1] - 1); i = np.minimum(u.astype(int), quant.shape[1] - 2); f = u - i
        row = level[:, k]
        ratio = quant[row, i] * (1 - f) + quant[row, i + 1] * f
        live = ((s[:, k][:, None] >> team.astype(np.uint32)) & 1).astype(bool)
        out[:, k] = np.where(live & (rng.random((n, len(pos))) < avail[:, k]), ratio * mean[:, k], 0)
    return out


@njit(parallel=True, cache=True)
def points(ros, sc, pos, te_slot):
    """Lineup score of each team in each postseason and round."""
    T, m = ros.shape; S = sc.shape[0]; out = np.zeros((T, S, 4), np.float32)
    for t in prange(T):
        x = np.zeros(m); p = np.zeros(m, np.int64)
        for i in range(m): p[i] = pos[ros[t, i]]
        for s in range(S):
            for k in range(4):
                for i in range(m): x[i] = sc[s, k, ros[t, i]]
                out[t, s, k] = lineup(x, p, m, te_slot)
    return out


@njit(parallel=True, cache=True)
def bars(ros, sc, pos, te_slot):
    """What a new player at each position has to beat to add points to a team, by round."""
    T, m = ros.shape; S = sc.shape[0]; out = np.zeros((4, 4, T, S), np.float32)
    for t in prange(T):
        x = np.zeros(m); p = np.zeros(m, np.int64)
        for i in range(m): p[i] = pos[ros[t, i]]
        for s in range(S):
            for k in range(4):
                # A roster has m spots, so the newcomer takes the place of the last pick.
                for i in range(m): x[i] = sc[s, k, ros[t, i]]
                x[m - 1] = 0; base = lineup(x, p, m, te_slot); keep = p[m - 1]; x[m - 1] = 1e4
                for q in range(4):
                    p[m - 1] = q; out[q, k, t, s] = base - (lineup(x, p, m, te_slot) - 1e4)
                p[m - 1] = keep
    return out


def equity(hero, field, site):
    """Chance each hero team reaches the final and wins it, against a field that thins as it really does."""
    T, S, _ = hero.shape
    reach, win = np.zeros(T), np.zeros(T)
    for s in range(S):
        w = np.ones(len(field)); h = np.ones(T)
        for k in range(4):
            o = np.argsort(field[:, s, k]); v = field[o, s, k]; c = np.r_[0, np.cumsum(w[o])] / w.sum()
            below = lambda x: (c[np.searchsorted(v, x, 'left')] + c[np.searchsorted(v, x, 'right')]) / 2
            size = site['group'][k] if k < 3 else site['final']
            if k == 3: reach += h; win += h * below(hero[:, s, k]) ** (size - 1)
            else: h = h * below(hero[:, s, k]) ** (size - 1); w = w * below(field[:, s, k]) ** (size - 1)
    return reach / S, win / S
