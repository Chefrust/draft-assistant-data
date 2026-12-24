"""Playoff best ball lists for Underdog (half PPR) and DraftKings (full PPR), rebuilt with the
projections. Plays the bracket out hundreds of thousands of times, projects every player round by
round, and values the points he should add to a normal roster in the rounds his team is still in.

Sleeper leagues each have their own teams, lineup, scoring and game, so the phone does that last step itself:
playoff_sleeper.csv has the points by round, and playoff_runs.csv a sample of the brackets and how scores spread.

Writes playoff_underdog.csv, playoff_draftkings.csv, playoff_sleeper.csv, playoff_runs.csv, playoff_teams.csv
and playoff_updated.txt."""
import datetime, os, sys
import numpy as np, pandas as pd
import bracket, contest, playoff_players as pp
from bracket import IDX, ROUNDS, TEAMS

ROOT = pp.ROOT; WORK = pp.WORK
season = int(os.environ.get('SEASON', '2026'))
MODEL = .6          # weight on the weekly model; the rest is the player's own long-run average.
                    # Best mix over the 2019-2025 playoffs: 0.575 match with real scores, model alone 0.565, average alone 0.559.
# How often a player took part in a playoff game his team played, by his status at the time (2019-2025).
PLAYS = {'active': .94, 'inactive': .88, 'out': .88, 'ir': .30, 'ir_return': .70}
PLAYS_NOW = {'active': [.97, .95, .93, .93], 'inactive': [.6, .83, .9, .9], 'out': [.05, .58, .9, .9], 'ir': [0, .04, .15, .3], 'ir_return': [.3, .7, .7, .7]}
# Every round counts the same. In practice contests on Dec 24, 2026, weighting later rounds more cut the chance of
# reaching the final by more than half, and picking only by title odds did worst of all.
ROUND_WEIGHT = np.ones(4)
QS = np.linspace(0, 1, 101)


def spread_of_results(pw):
    """How real scores spread around a projection, by position and projection level, on seasons the model didn't see."""
    pw = pw[(pw.games >= 1)].assign(pos_i=lambda d: d.position.map({p: i for i, p in enumerate(pp.POS)}))
    pred = pd.Series(np.nan, index=pw.index); fold = pw.season % 3
    for k in range(3): pred[fold == k] = pp.reg().fit(pw.loc[fold != k, pp.F], pw.ppr[fold != k]).predict(pw.loc[fold == k, pp.F])
    edges, quant = [], []
    for p in pp.POS:
        m = (pw.position == p) & (pred > 2) & ((p != 'QB') | (pw.att >= 10)); a, b = pred[m], pw.ppr[m].clip(lower=0)
        cut = np.quantile(a, [.35, .65, .85]); edges.append(cut); lv = np.searchsorted(cut, a)
        for i in range(4):
            q = np.quantile(b[lv == i] / a[lv == i], QS); quant.append(q / np.trapezoid(q, QS))
    return np.array(edges), np.array(quant)


def bonus(mean_yd, line, sd_share):
    """Chance of a DraftKings yardage bonus (3 points) from a yardage projection."""
    from scipy.stats import gamma
    k = 1 / sd_share ** 2; m = np.maximum(mean_yd, 1e-3)
    return 3 * gamma.sf(line, k, scale=m / k)


def build():
    g = bracket.load(f'{pp.DATA}/games.csv'); x = g[g.season == season]
    reg = x[x.game_type == 'REG']; played = x[x.result.notna()]
    if played.empty: return None
    last = int(reg.week.max()); through = int(played.week.max())
    # Mid-week, only fully finished weeks count for usage, but every finished result counts in the bracket.
    whole = reg.groupby('week').result.apply(lambda r: r.notna().all()); whole = int(whole[whole].index.max())
    if whole < last: through = whole
    over = whole == last
    if over: through = last           # playoff usage isn't in the tables; the regular season stands
    sim = bracket.simulate(g, season)
    teams = [t for i, t in enumerate(TEAMS) if sim['plays'].max(0)[i] > .001]
    f, st, _ = pp.rows(season, through, teams, '_now', over, latest=True)
    feat = pd.read_parquet(f'{WORK}/features.parquet'); models = pp.train(feat)
    proj, team = pp.rounds(f, models, sim, g, season)
    now = feat[feat.season == season].copy()
    if over: now = now[now.week < last]
    d = f[['pid', 'full_name', 'position', 'team', 'state', 'starter', 'l_ppr', 'l_rec', 'l_rec_yd', 'l_rush_yd', 'l_pass_yd', 'l_pass_td']].fillna({'l_ppr': 0, 'l_rec': 0, 'l_rec_yd': 0, 'l_rush_yd': 0, 'l_pass_yd': 0, 'l_pass_td': 0}).reset_index(drop=True)
    back = d.position.eq('QB') & ~d.starter.fillna(False).astype(bool)
    stat = {s: np.stack([MODEL * proj[k][s] + (1 - MODEL) * np.where(back, 0, d[f'l_{s}']) for k in range(4)], 1) for s in pp.STATS}
    # Injured reserve players keep their own season average, on the chance they return.
    ir = st[st.state.isin(['ir', 'ir_return']) & st.team.isin(teams)][['pid', 'full_name', 'position', 'team', 'state']]
    avg = now.groupby('pid')[list(pp.STATS)].mean(); ir = ir.join(avg, on='pid', how='inner').reset_index(drop=True)
    d = pd.concat([d, ir[['pid', 'full_name', 'position', 'team', 'state']]], ignore_index=True)
    stat = {s: np.r_[v, np.repeat(ir[s].values[:, None], 4, 1)] for s, v in stat.items()}
    table = {s: (PLAYS_NOW[s] if over else [PLAYS[s]] * 4) for s in PLAYS}
    avail = np.array([table[s] for s in d.state], float)
    return dict(d=d, stat=stat, avail=avail, sim=sim, team=team, feat=feat, now=now, through=through, over=over, games=g, models=models)


def value(site, b, edges, quant, weight=ROUND_WEIGHT):
    """Points a player should add to a normal roster over the whole playoffs."""
    d, stat = b['d'], b['stat']; S = contest.SITES[site]
    mean = stat['ppr'] - (.5 * stat['rec'] if site == 'underdog' else 0)
    if site == 'draftkings':
        qb = d.position.eq('QB').values[:, None]
        mean = mean + bonus(stat['rec_yd'], 100, .75) + bonus(stat['rush_yd'], 100, .7) + np.where(qb, bonus(stat['pass_yd'], 300, .32), 0)
    mean = np.maximum(mean, 0)
    pos = d.position.map({p: i for i, p in enumerate(pp.POS)}).values; tm = d.team.map(IDX).values
    level = pos[:, None] * 4 + np.stack([[np.searchsorted(edges[p], stat['ppr'][i, k]) for k in range(4)] for i, p in enumerate(pos)])
    play = b['sim']['plays'][:, tm].T * b['avail']
    rng = np.random.default_rng(7); sc = contest.scores(400, mean, b['avail'], pos, tm, b['sim']['alive'], level, quant, rng)
    v = (play * np.maximum(mean - np.array([13, 7, 8, 6])[pos][:, None], 0)).sum(1) + 1e-3 * (play * mean).sum(1)
    mids = (QS[1:] + QS[:-1]) / 2; ratio = np.stack([np.interp(mids, QS, q) for q in quant])
    for turn in range(4):
        rank = np.argsort(np.argsort(-v)).astype(float)
        ros = contest.draft(200, rank, pos, tm, S['rounds'], np.array(S['cap']), np.array(S['need']), 1., 2., 1., False, rank, 0., 0., 100 + turn).reshape(-1, S['rounds'])
        bar = contest.bars(ros, sc, pos, S['te_slot'])
        new = np.zeros(len(d)); part = np.zeros((len(d), 4))
        for q in range(4):
            for k in range(4):
                cut = np.quantile(bar[q, k], mids); i = np.where(pos == q)[0]
                add = np.maximum(ratio[level[i, k]] * mean[i, k][:, None], 0)
                part[i, k] = play[i, k] * np.array([np.maximum(a[:, None] - cut[None, :], 0).mean() for a in add])
        new = part @ weight + 1e-3 * (play * mean).sum(1)
        v = new if turn == 0 else (v + new) / 2
    return dict(v=v, part=part, mean=mean, play=play, pos=pos, team=tm, level=level, ros=ros)


def factors(site, b, r):
    """The regular best ball factors that public data covers, -1 to +1 and fresh for the playoffs.
    Scheme, offensive line, run fit and rookie ZAP come from the rankings pack on the phone."""
    d, feat = b['d'], b['feat']; pos, tm, play = r['pos'], r['team'], r['play']
    out = pd.DataFrame(index=d.index); w = play / np.maximum(play.sum(1, keepdims=True), 1e-9)
    pct = lambda v: ((pd.Series(v).groupby(d.position.values).rank(pct=True) - .5) * 2).fillna(0).values
    h = feat[(feat.season > season - 3) & ~feat.zero.astype(bool)].copy()
    h['pts'] = h.ppr - (.5 * h.rec if site == 'underdog' else 0)
    for name, cut in (('ceiling', .8), ('floor', .5)):
        h['hit'] = (h.pts >= h.position.map(h[h.pts > 0].groupby('position').pts.quantile(cut))).astype(float)
        h['w'] = h.season - season + 3
        g = h.assign(a=h.hit * h.w).groupby('pid')[['a', 'w']].sum().reindex(d.pid).fillna(0)
        base = d.position.map(h.groupby('position').hit.mean()).values
        out[name] = pct((g.a.values + 48 * base) / (g.w.values + 48))
    at = lambda key: np.stack([(b['team'][k][key] if key != 'soft' else np.stack([b['team'][k]['soft'][p] for p in pp.POS], 1)[np.arange(32)[:, None], np.arange(4)]) for k in range(4)], 0)
    out['vegas'] = pct((w * at('implied')[:, tm].T).sum(1))
    out['dome'] = pct((w * at('indoor')[:, tm].T).sum(1))
    out['schedule'] = pct((w * at('soft')[:, tm, pos].T).sum(1))
    # Touchdowns above what his targets and carries near the goal line usually bring
    use = ['tgt', 'rz_tgt', 'ez_tgt', 'car', 'rz_car', 'gl_car']
    x = feat[feat.position != 'QB']; coef = np.linalg.lstsq(x[use].fillna(0).values, (x.rec_td + x.rush_td).fillna(0).values, rcond=None)[0]
    n = b['now']; n = n.assign(over=n.rec_td + n.rush_td - n[use].fillna(0).values @ coef).groupby('pid').over.sum()
    out['td_regression'] = np.where(pos == 0, 0, np.clip(-d.pid.map(n).fillna(0) / 6, -1, 1))
    ro = pd.read_parquet(f'{pp.DATA}/roster_weekly_{season}.parquet', columns=['gsis_id', 'birth_date', 'rookie_year', 'week']).sort_values('week').drop_duplicates('gsis_id', keep='last').set_index('gsis_id')
    age = (pd.Timestamp(f'{season}-09-01') - pd.to_datetime(d.pid.map(ro.birth_date), errors='coerce')).dt.days / 365.25
    out['age'] = np.where((pos != 0) & (d.full_name != 'Derrick Henry') & (age >= np.where(pos == 1, 28, 30)), -1., 0)
    year = season - d.pid.map(ro.rookie_year).astype(float) + 1
    out['breakout'] = np.where((pos != 0) & year.isin([2, 3]), 1., 0)
    return out


def tiers(v, lines=16, top=100):
    """Tier numbers for a sorted list, split at its biggest drops."""
    drop = (v[:top - 1] - v[1:top]) / np.sqrt(np.maximum(v[:top - 1], .1)); cut = []
    for i in np.argsort(-drop):
        if len(cut) < lines and all(abs(i - j) >= 2 for j in cut): cut.append(i)
    return 1 + np.searchsorted(np.sort(np.array(cut)), np.arange(len(v)), 'left')


def rough_plays(d, now):
    """Sacks taken and fumbles (lost or not) a game this season, each pulled toward his position's average by four games.
    Leagues can take points off for both, and the PPR points only count lost fumbles."""
    p = pd.read_parquet(f'{pp.DATA}/play_by_play_{season}.parquet', columns=['season_type', 'sack', 'passer_player_id', 'fumbled_1_player_id'])
    p = p[p.season_type == 'REG']; games = now.groupby('pid').size()
    out = {}
    for name, hit in (('sacks', p[p.sack == 1].passer_player_id.value_counts()), ('fumbles', p.fumbled_1_player_id.value_counts())):
        g = d.pid.map(games).fillna(0); n = np.minimum(d.pid.map(hit).fillna(0), 10 * g)
        # The average is over quarterbacks who play, so a backup with no games gets a normal starter's rate.
        used = g >= 4; usual = d.position.map((n[used].groupby(d.position[used]).sum() / g[used].groupby(d.position[used]).sum())).fillna(0)
        out[name] = (n + 4 * usual) / (g + 4)
    return pd.DataFrame(out)


def sleeper(b, edges, quant, runs=4000):
    """Full PPR points by round with catches and passing touchdowns beside them, so the phone can apply a league's
    own scoring. The order here is only a starting point: the phone ranks everyone for the league."""
    d, stat = b['d'], b['stat']; pos = d.position.map({p: i for i, p in enumerate(pp.POS)}).values; tm = d.team.map(IDX).values
    play = b['sim']['plays'][:, tm].T * b['avail']; mean = np.maximum(stat['ppr'], 0)
    r = dict(pos=pos, team=tm, play=play)
    t = pd.DataFrame(dict(k=d.full_name, player=d.full_name, pos=d.position, team=d.team, worth=(play * mean).sum(1), games=play.sum(1), status=d.state))
    for i, n in enumerate(('wc', 'div', 'conf', 'sb')):
        t[f'play_{n}'] = play[:, i]; t[f'pts_{n}'] = mean[:, i]; t[f'rec_{n}'] = stat['rec'][:, i]; t[f'ptd_{n}'] = stat['pass_td'][:, i]
        # Chance of the big yardage games some leagues pay a bonus for
        t[f'rec100_{n}'] = bonus(stat['rec_yd'][:, i], 100, .75) / 3; t[f'rush100_{n}'] = bonus(stat['rush_yd'][:, i], 100, .7) / 3
        t[f'pass300_{n}'] = np.where(pos == 0, bonus(stat['pass_yd'][:, i], 300, .32) / 3, 0)
    t = pd.concat([t, rough_plays(d, b['now']), factors('draftkings', b, r)], axis=1).sort_values('worth', ascending=False, kind='stable').drop_duplicates('player').reset_index(drop=True)
    t.insert(0, 'tier', tiers(t.worth.values)); t.insert(0, 'rank', t.index + 1)
    assert len(t) > 60 and t.worth.iloc[59] > 0, 'player list looks wrong'
    t.round(3).to_csv(f'{ROOT}/playoff_sleeper.csv', index=False)
    alive = b['sim']['alive']; pick = np.random.default_rng(11).choice(len(alive), runs, replace=False)
    lines = ['teams,' + ','.join(TEAMS)]
    for i, p in enumerate(pp.POS):
        lines.append(f'edge,{p},' + ','.join(f'{x:.3f}' for x in edges[i]))
        lines += [f'shape,{p},{k},' + ','.join(f'{x:.3f}' for x in quant[i * 4 + k]) for k in range(4)]
    # One bit a team, in the order above, for each round it plays in.
    lines += ['run,' + ','.join(str(int(x)) for x in alive[j]) for j in pick]
    open(f'{ROOT}/playoff_runs.csv', 'w').write('\n'.join(lines) + '\n')


def main():
    b = build()
    if b is None: print('no games played yet'); return
    edges, quant = spread_of_results(b['feat']); sim = b['sim']
    for site in contest.SITES:
        r = value(site, b, edges, quant); f = factors(site, b, r); d = b['d']
        t = pd.DataFrame(dict(k=d.full_name, player=d.full_name, pos=d.position, team=d.team, worth=r['v'], games=r['play'].sum(1), status=d.state))
        for i, n in enumerate(('wc', 'div', 'conf', 'sb')): t[f'play_{n}'] = r['play'][:, i]; t[f'pts_{n}'] = r['mean'][:, i]
        t = pd.concat([t, f], axis=1).sort_values('worth', ascending=False, kind='stable').drop_duplicates('player').reset_index(drop=True)
        t.insert(0, 'tier', tiers(t.worth.values)); t.insert(0, 'rank', t.index + 1)
        assert len(t) > 60 and t.worth.iloc[0] > t.worth.iloc[59] > 0, 'player list looks wrong'
        t.round(3).to_csv(f'{ROOT}/playoff_{site}.csv', index=False)
    sleeper(b, edges, quant)
    p = sim['plays']; make = sim['seeded'].sum(1)
    s = pd.DataFrame(dict(team=TEAMS, conf=['AFC' if i < 16 else 'NFC' for i in range(32)], make=make, seed=[int(sim['seeded'][i].argmax()) + 1 if make[i] > 0 else 0 for i in range(32)],
                          bye=sim['seeded'][:, 0], div=p[1], conf_game=p[2], sb=p[3], win=sim['champ'], strength=sim['rate']['off'] - sim['rate']['dfn']))
    s[s.make > .0005].sort_values('win', ascending=False).round(4).to_csv(f'{ROOT}/playoff_teams.csv', index=False)
    i, j = np.unravel_index(sim['meet'][3].argmax(), (32, 32))
    note = f"{datetime.datetime.now(datetime.UTC):%Y-%m-%d %H:%M} UTC  season {season}  {sim['sims']} brackets  through week {b['through']}  top matchup {TEAMS[i]}-{TEAMS[j]} {sim['meet'][3, i, j]:.3f}"
    open(f'{ROOT}/playoff_updated.txt', 'w').write(note + '\n'); print(note)


if __name__ == '__main__':
    main()
