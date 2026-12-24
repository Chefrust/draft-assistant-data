"""What each player should score in every playoff round, if his team is still in: the weekly model
(same inputs as projections.csv) with each round's likely opponents, Vegas-style team total and roof."""
import os, re, subprocess, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import bracket
from bracket import IDX, TEAMS

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
WORK = os.environ.get('WORK', f'{ROOT}/work'); DATA = os.environ.get('DATA', f'{ROOT}/work/data')
POS = ['QB', 'RB', 'WR', 'TE']
F = eval(re.search(r"F = (\[.*?\])", open(f'{HERE}/run.py').read(), re.S).group(1))
STATS = {'ppr': 'ppr', 'rec': 'rec', 'rec_yd': 'rec_yd', 'rush_yd': 'rush_yd', 'pass_yd': 'pass_yd', 'pass_td': 'pass_td'}
SUPER_BOWL_INDOOR = {2026: 1}    # Super Bowl LXI is at SoFi Stadium
reg = lambda: HistGradientBoostingRegressor(learning_rate=.05, max_iter=300, min_samples_leaf=100, l2_regularization=1.0, random_state=1)


def train(pw):
    """The weekly model from run.py, on finished games."""
    pw = pw[pw.games >= 1].assign(pos_i=lambda d: d.position.map({p: i for i, p in enumerate(POS)}))
    return {k: reg().fit(d[F], d[c].fillna(0)) for k, c in STATS.items() for d in [pw[pw.att >= 10] if k in ('pass_yd', 'pass_td') else pw]}


def status(season, through, latest=False):
    """Roster and injury report known after that week, or the newest there is: one row a player on an NFL team."""
    until = 99 if latest else through + 1
    r = pd.read_parquet(f'{DATA}/roster_weekly_{season}.parquet')
    r = r[r.position.isin(POS) & (r.week <= until) & r.gsis_id.notna()]
    # Each team's own latest week: teams on a bye aren't in the playoff weeks' files.
    r = r[r.week == r.groupby('team').week.transform('max')].sort_values('week').drop_duplicates('gsis_id', keep='last')
    j = pd.read_parquet(f'{DATA}/injuries_{season}.parquet'); j = j[j.week <= until]
    j = j[j.week == j.groupby('team').week.transform('max')].sort_values('week').drop_duplicates('gsis_id', keep='last').set_index('gsis_id').report_status
    r['report'] = r.gsis_id.map(j)
    r['state'] = np.select([r.status.eq('RES') & r.status_description_abbr.eq('R48'), r.status.eq('RES'), r.status.isin(['ACT', 'INA']) & r.report.isin(['Out', 'Doubtful']),
                            r.status.eq('INA'), r.status.eq('ACT')], ['ir_return', 'ir', 'out', 'inactive', 'active'], 'other')
    return r[r.state != 'other'].rename(columns={'gsis_id': 'pid'})


def rows(season, through, teams, tag, skip_last, latest=False):
    """Feature rows for a game after [through], built exactly like next week's projection rows."""
    pw = pd.read_parquet(f'{WORK}/player_games.parquet'); tg = pd.read_parquet(f'{WORK}/team_games.parquet')
    old = lambda d: (d.season < season) | ((d.season == season) & (d.week <= through))
    pw, tg = pw[old(pw)], tg[old(tg)]
    # The last week is full of rested starters, so their usage that day says little.
    if skip_last: pw, tg = (d[~((d.season == season) & (d.week == through))] for d in (pw, tg))
    wk = through + 1; st = status(season, through, latest)
    act = st[st.state.isin(['active', 'inactive', 'out']) & st.pid.isin(set(pw.pid)) & st.team.isin(teams)]
    # Any pairing will do here: the opponent's side is replaced round by round below.
    order = [t for t in TEAMS if t in teams]
    if len(order) % 2: order.append(next(t for t in TEAMS if t not in order))
    nt = pd.DataFrame([dict(game_id=f'{season}_{wk}_{i // 2}', season=season, week=wk, team=t, opp=order[i ^ 1], home=1 - i % 2, spread=0., total=45., implied=22.5,
                            indoor=0, wind=0., temp=60.) for i, t in enumerate(order)])
    nr = act[['team', 'pid', 'position', 'full_name', 'sleeper_id', 'pfr_id', 'state']].merge(nt, on='team')
    # Starting QB: whoever has thrown the most for this team over its last four games, if he can play.
    last = pw[(pw.season == season) & (pw.week > through - 4 - skip_last) & (pw.att > 0)].groupby(['team', 'pid']).att.sum()
    ever = pw.groupby('pid').att.sum()
    nr['starter'] = False
    for t, x in nr[(nr.position == 'QB')].groupby('team'):
        x = x[x.state != 'out'] if (x.state != 'out').any() else x
        nr.loc[max(x.index, key=lambda i: (last.get((t, nr.pid[i]), 0), ever.get(nr.pid[i], 0))), 'starter'] = True
    pd.concat([pw.assign(starter=False), nr.drop(columns='state')], ignore_index=True).to_parquet(f'{WORK}/_pw{tag}.parquet')
    pd.concat([tg, nt], ignore_index=True).to_parquet(f'{WORK}/_tg{tag}.parquet')
    out = f'{WORK}/_playoff{tag}.parquet'
    subprocess.run([sys.executable, f'{HERE}/features.py'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   env={**os.environ, 'WORK': WORK, 'PW': f'{WORK}/_pw{tag}.parquet', 'TG': f'{WORK}/_tg{tag}.parquet', 'OUT': out})
    f = pd.read_parquet(out); f = f[(f.season == season) & (f.week == wk)].copy()
    f['pos_i'] = f.position.map({p: i for i, p in enumerate(POS)}); f['state'] = f.pid.map(st.set_index('pid').state)
    return f, st, pw


def rounds(f, models, sim, games, season):
    """Each row's stats in every round, over the opponents his team could meet there."""
    D = ['d_QB', 'd_RB', 'd_WR', 'd_TE', 'd_pass_epa', 'd_rush_epa', 'd_pts']
    # f carries what each team's paired opponent has allowed; index it by that opponent
    dfn = f.drop_duplicates('opp').set_index('opp')[D].reindex(TEAMS); dfn = dfn.fillna(dfn.mean())
    roof = games[(games.season == season) & (games.game_type == 'REG') & games.roof.notna()].assign(i=lambda x: x.roof.isin(['dome', 'closed']).astype(float)).groupby('home_team').i.mean().reindex(TEAMS).fillna(0).values
    late = games[(games.game_type != 'REG') & (games.roof == 'outdoors') & (games.season >= 2018)]
    r = sim['rate']; t = f.team.map(IDX).values; out = {}
    total = np.array([[2 * r['base'] + r['off'][a] + r['dfn'][b] + r['off'][b] + r['dfn'][a] for b in range(32)] for a in range(32)])
    edge = np.array([[r['off'][a] + r['dfn'][b] - r['off'][b] - r['dfn'][a] for b in range(32)] for a in range(32)])
    team = {}
    for k in range(4):
        at, away = sim['meet'][k], sim['meet'][k].T          # team x opponent, at home and on the road
        both = at + away; n = both.sum(1, keepdims=True); usual = both.sum(0) / max(both.sum(), 1e-9)
        w = np.where(n > 0, both / np.maximum(n, 1e-12), usual)
        home = np.where(n[:, 0] > 0, at.sum(1) / np.maximum(n[:, 0], 1e-12), .5) if k < 3 else np.full(32, .5)
        hfa = r['hfa'] * (2 * home - 1) if k < 3 else np.zeros(32)
        spread = (w * edge).sum(1) + hfa; tot = (w * total).sum(1)
        inside = home * roof + (1 - home) * (w * roof).sum(1) if k < 3 else np.full(32, float(SUPER_BOWL_INDOOR.get(season, .5)))
        d = w @ dfn.values
        x = f.copy()
        x['spread'], x['total'], x['implied'] = spread[t], tot[t], (tot / 2 + spread / 2)[t]
        x['home'], x['indoor'] = home[t], np.round(inside)[t]
        x['wind'] = np.where(x.indoor == 1, 0, late.wind.mean()); x['temp'] = np.where(x.indoor == 1, 70, late.temp.mean())
        for i, c in enumerate(D): x[c] = d[t, i]
        x['d_pos'] = np.select([x.position == p for p in POS], [x[f'd_{p}'] for p in POS])
        out[k] = {s: np.clip(m.predict(x[F]), 0, None) for s, m in models.items()}
        for s in ('pass_yd', 'pass_td'): out[k][s] = np.where(f.position == 'QB', out[k][s], 0)
        for s in STATS: out[k][s] = np.where((f.position == 'QB') & ~f.starter.fillna(False).astype(bool), 0, out[k][s])
        team[k] = dict(implied=tot / 2 + spread / 2, indoor=inside, soft={p: d[:, i] for i, p in enumerate(POS)})
    return out, team
