"""Plays the rest of the NFL season out many times: remaining regular-season games, seeding by the
NFL's own tiebreakers, then the bracket through the Super Bowl.

Team strength is points scored and allowed, read from Vegas lines (spread and total), recent weeks
counting most. A game with a line uses that line. Finished games, playoffs included, use the result.
Run it on its own to check it against every season since 2002:  python pipeline/bracket.py"""
import os
import numpy as np, pandas as pd
from numba import njit, prange

DIVS = [['BUF', 'MIA', 'NE', 'NYJ'], ['BAL', 'CIN', 'CLE', 'PIT'], ['HOU', 'IND', 'JAX', 'TEN'], ['DEN', 'KC', 'LAC', 'LV'],
        ['DAL', 'NYG', 'PHI', 'WAS'], ['CHI', 'DET', 'GB', 'MIN'], ['ATL', 'CAR', 'NO', 'TB'], ['ARI', 'LA', 'SEA', 'SF']]
TEAMS = [t for d in DIVS for t in d]            # team i is in division i // 4 and conference i // 16
IDX = {t: i for i, t in enumerate(TEAMS)}
MOVED = {'OAK': 'LV', 'SD': 'LAC', 'STL': 'LA', 'LAR': 'LA', 'JAC': 'JAX', 'WSH': 'WAS'}
ROUNDS = ['WC', 'DIV', 'CON', 'SB']
SIMS = int(os.environ.get('SIMS', '500000'))    # Garrett asked for hundreds of thousands
HALF_LIFE = 6.0     # weeks. How fast old lines fade
RIDGE = 0.5         # pull toward an average team, in games
MARGIN_SD = 12.7    # how far final margins land from the line
STRENGTH_SD = 2.0   # how far a team's real strength may sit from its rating, held for a whole run


def load(path):
    g = pd.read_csv(path)
    for c in ('home_team', 'away_team'): g[c] = g[c].replace(MOVED)
    return g


def ratings(g, season, through=None):
    """Points each team scores (off) and allows (dfn) against an average team, plus the home edge.
    [through] hides every line and result after that week, for checking against past seasons."""
    x = g[(g.season == season) & g.spread_line.notna() & g.total_line.notna()]
    if through is not None: x = x[x.week <= through]
    now = x.week.max()
    h, a = x.home_team.map(IDX).values, x.away_team.map(IDX).values
    n = len(x); neutral = (x.location == 'Neutral').values
    w = np.tile(.5 ** ((now - x.week.values) / HALF_LIFE), 2)
    A = np.zeros((2 * n, 66)); r = np.arange(n)
    A[r, h] = 1; A[r, 32 + a] = 1; A[r, 64] = 1; A[r, 65] = np.where(neutral, 0, .5)
    A[n + r, a] = 1; A[n + r, 32 + h] = 1; A[n + r, 64] = 1; A[n + r, 65] = np.where(neutral, 0, -.5)
    y = np.r_[x.total_line / 2 + x.spread_line / 2, x.total_line / 2 - x.spread_line / 2]
    P = np.eye(66) * RIDGE; P[64, 64] = 0; P[65, 65] = 1
    prior = np.zeros(66); prior[65] = 1.8
    b = np.linalg.solve(A.T @ (A * w[:, None]) + P, A.T @ (w * y) + P @ prior)
    return dict(off=b[:32], dfn=b[32:64], base=b[64], hfa=b[65])


@njit(cache=True)
def _pct(w, l, t):
    n = w + l + t
    return 0.5 if n == 0 else (w + .5 * t) / n


@njit(cache=True)
def _vs(pts, cnt, a, mask):
    """Win rate of a against every team in mask, and how many games that was."""
    p = 0.0; n = 0
    for o in range(32):
        if mask[o] and cnt[a, o]: p += pts[a, o]; n += cnt[a, o]
    return (p / n if n else 0.5), n


@njit(cache=True)
def _best(club, n, division, pts, cnt, win, sov, sos, net, rnd):
    """The top team of a tied group. Any step that splits the group sends the leaders back to step one."""
    c = club[:n].copy(); mask = np.zeros(32, np.bool_); val = np.zeros(n)
    while n > 1:
        left = n
        for step in range(8):
            for i in range(n): val[i] = 0
            if step == 0:            # head to head
                mask[:] = False
                for i in range(n): mask[c[i]] = True
                if division or n == 2:
                    for i in range(n): val[i], _ = _vs(pts, cnt, c[i], mask)
                else:                # three or more wild card teams: only a sweep counts
                    for i in range(n):
                        beat = True; lost = True
                        for j in range(n):
                            if i == j: continue
                            k = cnt[c[i], c[j]]
                            if k == 0 or pts[c[i], c[j]] < k: beat = False
                            if k == 0 or pts[c[i], c[j]] > 0: lost = False
                        val[i] = 1 if beat else (-1 if lost else 0)
            elif step == 1:          # division record, division ties only
                if not division: continue
                for i in range(n):
                    mask[:] = False; d = c[i] // 4
                    mask[4 * d:4 * d + 4] = True
                    val[i], _ = _vs(pts, cnt, c[i], mask)
            elif (step == 2 and division) or (step == 3 and not division):   # common games
                for o in range(32):
                    mask[o] = True
                    for i in range(n):
                        if cnt[c[i], o] == 0: mask[o] = False
                enough = True
                for i in range(n):
                    val[i], k = _vs(pts, cnt, c[i], mask)
                    if k < (1 if division else 4): enough = False
                if not enough: continue
            elif step in (2, 3):     # conference record
                for i in range(n):
                    mask[:] = False; f = c[i] // 16
                    mask[16 * f:16 * f + 16] = True
                    val[i], _ = _vs(pts, cnt, c[i], mask)
            elif step == 4:
                for i in range(n): val[i] = sov[c[i]]
            elif step == 5:
                for i in range(n): val[i] = sos[c[i]]
            elif step == 6:          # stands in for the league's points rankings
                for i in range(n): val[i] = net[c[i]]
            else:
                for i in range(n): val[i] = rnd[c[i]]
            top = val[0]
            for i in range(n): top = max(top, val[i])
            m = 0
            for i in range(n):
                if val[i] > top - 1e-9: c[m] = c[i]; m += 1
            if m < n:
                n = m; break
        if n == left: break
    return c[0]


@njit(cache=True)
def seeds(home, away, margin, rnd, slots):
    """Seeds for both conferences, best first, from every regular-season margin."""
    pts = np.zeros((32, 32)); cnt = np.zeros((32, 32), np.int64); net = np.zeros(32)
    for g in range(len(home)):
        h, a, m = home[g], away[g], margin[g]
        p = 1.0 if m > 0 else (0.5 if m == 0 else 0.0)
        pts[h, a] += p; pts[a, h] += 1 - p; cnt[h, a] += 1; cnt[a, h] += 1
        net[h] += m; net[a] -= m
    win = np.zeros(32)
    for t in range(32): win[t] = pts[t].sum() / max(1, cnt[t].sum())
    sov = np.zeros(32); sos = np.zeros(32)
    for t in range(32):
        v = 0.0; vn = 0.0; s = 0.0; sn = 0.0
        for o in range(32):
            if cnt[t, o]:
                games = cnt[o].sum(); op = pts[o].sum()
                s += op * cnt[t, o]; sn += games * cnt[t, o]
                v += op * np.floor(pts[t, o]); vn += games * np.floor(pts[t, o])
        sov[t] = v / vn if vn else 0; sos[t] = s / sn if sn else 0
    out = np.full((2, 7), -1); club = np.zeros(16, np.int64)
    for f in range(2):
        order = np.zeros((4, 4), np.int64)       # each division, first to last
        for d in range(4):
            used = np.zeros(32, np.bool_)
            for place in range(4):
                top = -1.0
                for t in range(16 * f + 4 * d, 16 * f + 4 * d + 4):
                    if not used[t]: top = max(top, win[t])
                n = 0
                for t in range(16 * f + 4 * d, 16 * f + 4 * d + 4):
                    if not used[t] and win[t] > top - 1e-9: club[n] = t; n += 1
                t = _best(club, n, True, pts, cnt, win, sov, sos, net, rnd)
                order[d, place] = t; used[t] = True
        nxt = np.zeros(4, np.int64)
        for s in range(slots):
            # Division winners take seeds 1 to 4. After that, each division offers its best team left.
            top = -1.0
            for d in range(4):
                if nxt[d] < 4 and (s >= 4 or nxt[d] == 0): top = max(top, win[order[d, nxt[d]]])
            n = 0
            for d in range(4):
                if nxt[d] < 4 and (s >= 4 or nxt[d] == 0) and win[order[d, nxt[d]]] > top - 1e-9:
                    club[n] = order[d, nxt[d]]; n += 1
            t = _best(club, n, False, pts, cnt, win, sov, sos, net, rnd)
            out[f, s] = t; nxt[(t % 16) // 4] += 1
    return out


@njit(cache=True)
def _game(h, a, r, neutral, power, hfa, line, known, sd):
    """Winner of one playoff game. [known] is 1 or -1 for a finished one, [line] its Vegas spread."""
    if known[r, h, a] != 0: return h if known[r, h, a] > 0 else a
    if known[r, a, h] != 0: return a if known[r, a, h] > 0 else h
    if not np.isnan(line[r, h, a]): mu = line[r, h, a]
    elif neutral and not np.isnan(line[r, a, h]): mu = -line[r, a, h]
    else: mu = power[h] - power[a] + (0.0 if neutral else hfa)
    return h if mu + np.random.normal(0, sd) > 0 else a


@njit(parallel=True, cache=True)
def _run(sims, home, away, done, mu, strength, hfa, line, known, slots, sd, ssd, seed):
    chunks = 64
    meet = np.zeros((chunks, 4, 32, 32), np.int32)     # round, home, away
    champ = np.zeros((chunks, 32), np.int32)
    seeded = np.zeros((chunks, 32, 7), np.int32)
    alive = np.zeros((sims, 4), np.uint32)             # teams playing each round, one bit a team
    per = sims // chunks
    for c in prange(chunks):
        np.random.seed(seed + c)
        m = np.zeros(len(home)); power = np.zeros(32); rnd = np.zeros(32)
        for s in range(c * per, (c + 1) * per):
            for t in range(32):
                power[t] = strength[t] + np.random.normal(0, ssd); rnd[t] = np.random.random()
            for g in range(len(home)):
                if np.isnan(done[g]):
                    x = mu[g] + (power[home[g]] - strength[home[g]]) - (power[away[g]] - strength[away[g]]) + np.random.normal(0, sd)
                    m[g] = np.round(x) if abs(x) >= .5 else (0 if abs(x) < .04 else np.sign(x))
                else: m[g] = done[g]
            sd_ = seeds(home, away, m, rnd, slots)
            final = np.zeros(2, np.int64)
            for f in range(2):
                q = sd_[f]
                for i in range(slots): seeded[c, q[i], i] += 1
                live = np.zeros(4, np.int64); byes = 8 - slots
                for i in range(byes): live[i] = i
                k = byes
                for i in range(byes, 4):
                    j = slots - 1 - (i - byes)
                    meet[c, 0, q[i], q[j]] += 1
                    alive[s, 0] |= (np.uint32(1) << np.uint32(q[i])) | (np.uint32(1) << np.uint32(q[j]))
                    w = _game(q[i], q[j], 0, False, power, hfa, line, known, sd)
                    live[k] = i if w == q[i] else j; k += 1
                live.sort()
                for r in (1, 2):
                    n = 4 if r == 1 else 2
                    nxt = np.zeros(4, np.int64)
                    for i in range(n // 2):
                        a, b = q[live[i]], q[live[n - 1 - i]]
                        meet[c, r, a, b] += 1
                        alive[s, r] |= (np.uint32(1) << np.uint32(a)) | (np.uint32(1) << np.uint32(b))
                        w = _game(a, b, r, False, power, hfa, line, known, sd)
                        nxt[i] = live[i] if w == a else live[n - 1 - i]
                    if n == 4:
                        live[0] = min(nxt[0], nxt[1]); live[1] = max(nxt[0], nxt[1])
                    else: final[f] = q[nxt[0]]
            a, b = final[0], final[1]
            meet[c, 3, a, b] += 1
            alive[s, 3] |= (np.uint32(1) << np.uint32(a)) | (np.uint32(1) << np.uint32(b))
            champ[c, _game(a, b, 3, True, power, hfa, line, known, sd)] += 1
    return meet, champ, seeded, alive


def simulate(g, season, sims=SIMS, through=None, rate=None, seed=1):
    """[through] pretends the season stopped after that week."""
    rate = rate or ratings(g, season, through)
    strength = rate['off'] - rate['dfn']
    x = g[(g.season == season) & (g.game_type == 'REG')]
    home, away = x.home_team.map(IDX).values, x.away_team.map(IDX).values
    done = x.result.values.astype(float).copy(); vegas = x.spread_line.values.astype(float).copy()
    if through is not None: done[x.week.values > through] = np.nan; vegas[x.week.values > through] = np.nan
    mu = np.where(np.isnan(vegas), strength[home] - strength[away] + np.where(x.location == 'Neutral', 0, rate['hfa']), vegas)
    line = np.full((4, 32, 32), np.nan); known = np.zeros((4, 32, 32), np.int8)
    if through is None or through >= x.week.max():
        for r in g[(g.season == season) & g.game_type.isin(ROUNDS)].itertuples():
            k = ROUNDS.index(r.game_type); h, a = IDX[r.home_team], IDX[r.away_team]
            if through is not None and r.week > through: continue
            if pd.notna(r.spread_line): line[k, h, a] = r.spread_line
            if pd.notna(r.result) and r.result != 0: known[k, h, a] = 1 if r.result > 0 else -1
    sims = -(-sims // 64) * 64
    meet, champ, seeded, alive = _run(sims, home, away, done, mu, strength, rate['hfa'], line, known, 7 if season >= 2020 else 6, MARGIN_SD, STRENGTH_SD, seed)
    meet = meet.sum(0) / sims
    plays = meet.sum(1) + meet.sum(2)                     # round x team: chance of playing that round
    return dict(sims=sims, meet=meet, plays=plays, champ=champ.sum(0) / sims, seeded=seeded.sum(0) / sims, alive=alive, rate=rate)


def _check(g):
    """Seeding must rebuild every real bracket, then the chances are scored on what happened."""
    wrong = []
    for y in range(2002, 2026):
        x = g[(g.season == y) & (g.game_type == 'REG') & g.result.notna()]
        s = seeds(x.home_team.map(IDX).values, x.away_team.map(IDX).values, x.result.values.astype(float), np.random.rand(32), 7 if y >= 2020 else 6)
        n = 7 if y >= 2020 else 6
        mine = {(TEAMS[s[f, i]], TEAMS[s[f, n - 1 - (i - (8 - n))]]) for f in range(2) for i in range(8 - n, 4)}
        real = set(g[(g.season == y) & (g.game_type == 'WC')][['home_team', 'away_team']].itertuples(index=False, name=None))
        if mine != real: wrong.append((y, sorted(mine - real), sorted(real - mine)))
    print('brackets rebuilt', 24 - len(wrong), 'of 24', wrong)
    rows = []
    for y in range(2006, 2026):
        last = g[(g.season == y) & (g.game_type == 'REG')].week.max()
        for back in (3, 0):
            s = simulate(g, y, 64000, through=last - back)
            for k, r in enumerate(ROUNDS):
                p = g[(g.season == y) & (g.game_type == r)]
                real = set(p.home_team) | set(p.away_team)
                rows += [dict(back=back, stage=r, p=s['plays'][k, i], hit=t in real) for i, t in enumerate(TEAMS)]
            f = g[(g.season == y) & (g.game_type == 'SB')].iloc[0]; w = f.home_team if f.result > 0 else f.away_team
            rows += [dict(back=back, stage='WIN', p=s['champ'][i], hit=t == w) for i, t in enumerate(TEAMS)]
    r = pd.DataFrame(rows)
    r['ll'] = -np.log(np.where(r.hit, r.p.clip(1e-4), (1 - r.p).clip(1e-4)))
    return r


if __name__ == '__main__':
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = _check(load(f'{ROOT}/work/data/games.csv'))
    print(r.groupby(['back', 'stage']).ll.sum().unstack().round(1).to_string())
    r['band'] = pd.cut(r.p, [-1, .02, .05, .1, .2, .3, .5, .7, .9, 1])
    print(r.groupby(['back', 'band'], observed=True).agg(said=('p', 'mean'), happened=('hit', 'mean'), n=('hit', 'size')).round(3).to_string())
