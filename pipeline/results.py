"""Final scores and box-score stats for the current season, so the app can grade the bets it suggested.
Public nflverse data only. Writes results_games.csv and results_players.csv.

results_players.csv has a row for every skill player who took at least one snap, zeros included: sportsbooks void
a player bet only when the player took no snap, so "no row" has to mean "did not play". It also has one
"<Team name> D/ST" row per team and game, for defence and special-teams touchdown bets. That row is held back
until the game's box score and snap counts are both out: the app waits for it before it calls anyone a no-show."""
import io, urllib.request
import pandas as pd

NV = 'https://github.com/nflverse/nflverse-data/releases/download'
TEAMS = {'ARI': 'Arizona Cardinals', 'ATL': 'Atlanta Falcons', 'BAL': 'Baltimore Ravens', 'BUF': 'Buffalo Bills', 'CAR': 'Carolina Panthers',
         'CHI': 'Chicago Bears', 'CIN': 'Cincinnati Bengals', 'CLE': 'Cleveland Browns', 'DAL': 'Dallas Cowboys', 'DEN': 'Denver Broncos',
         'DET': 'Detroit Lions', 'GB': 'Green Bay Packers', 'HOU': 'Houston Texans', 'IND': 'Indianapolis Colts', 'JAX': 'Jacksonville Jaguars',
         'KC': 'Kansas City Chiefs', 'LV': 'Las Vegas Raiders', 'LAC': 'Los Angeles Chargers', 'LA': 'Los Angeles Rams', 'MIA': 'Miami Dolphins',
         'MIN': 'Minnesota Vikings', 'NE': 'New England Patriots', 'NO': 'New Orleans Saints', 'NYG': 'New York Giants', 'NYJ': 'New York Jets',
         'PHI': 'Philadelphia Eagles', 'PIT': 'Pittsburgh Steelers', 'SF': 'San Francisco 49ers', 'SEA': 'Seattle Seahawks',
         'TB': 'Tampa Bay Buccaneers', 'TEN': 'Tennessee Titans', 'WAS': 'Washington Commanders'}

def get(url):
    with urllib.request.urlopen(url, timeout=120) as r: return r.read()

g = pd.read_csv(io.BytesIO(get('https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv')))
season = int(g.season.max())
g = g[(g.season == season) & g.home_score.notna()]

s = pd.read_parquet(io.BytesIO(get(f'{NV}/stats_player/stats_player_week_{season}.parquet')))
s = s[s.season_type == 'REG'].fillna(0)
out = pd.DataFrame({'week': s.week, 'team': s.team, 'name': s.player_display_name,
    'pass_yds': s.passing_yards, 'pass_tds': s.passing_tds, 'ints': s.passing_interceptions, 'pass_att': s.attempts, 'pass_cmp': s.completions,
    'rush_yds': s.rushing_yards, 'rush_att': s.carries, 'rec': s.receptions, 'rec_yds': s.receiving_yards,
    'tds': s.rushing_tds + s.receiving_tds + s.special_teams_tds + s.fumble_recovery_tds + s.def_tds, 'fg_made': s.fg_made, 'fg_att': s.fg_att})

# Players on the field with nothing in the box score (a receiver never thrown to). Matched by id, not name.
snaps = pd.read_csv(io.BytesIO(get(f'{NV}/snap_counts/snap_counts_{season}.csv')))
snaps = snaps[(snaps.game_type == 'REG') & (snaps.offense_snaps + snaps.defense_snaps + snaps.st_snaps > 0)]
ids = pd.read_csv(io.BytesIO(get(f'{NV}/players/players.csv')), low_memory=False).dropna(subset=['pfr_id', 'gsis_id']).drop_duplicates('pfr_id')
snaps = snaps.merge(ids[['pfr_id', 'gsis_id', 'display_name']], left_on='pfr_player_id', right_on='pfr_id', how='left')
have = set(zip(s.week, s.player_id))
quiet = snaps[[(w, i) not in have for w, i in zip(snaps.week, snaps.gsis_id)]]
# Skill players, plus anyone else who lined up on offence. Other defenders stay out: nobody posts bets on them,
# and one could share a name with a runner or receiver who sat out.
quiet = quiet[quiet.position.isin(['QB', 'RB', 'FB', 'HB', 'WR', 'TE', 'K']) | ((quiet.offense_snaps > 0) & ~quiet.position.isin(['C', 'G', 'T', 'OL']))]
quiet = pd.DataFrame({'week': quiet.week, 'team': quiet.team, 'name': quiet.display_name.fillna(quiet.player)})
quiet = quiet[~pd.MultiIndex.from_frame(quiet).isin(pd.MultiIndex.from_frame(out[['week', 'team', 'name']]))]

# Defence and special-teams touchdowns. An offensive player falling on a teammate's fumble in the end zone is not one.
OFFENCE = ['QB', 'RB', 'FB', 'HB', 'WR', 'TE', 'C', 'G', 'T', 'OT', 'OL']
s['dst'] = s.def_tds + s.special_teams_tds + s.fumble_recovery_tds.where(~s.position.isin(OFFENCE), 0)
dst = s.groupby(['week', 'team'], as_index=False).dst.sum()
dst = dst[pd.MultiIndex.from_frame(dst[['week', 'team']]).isin(pd.MultiIndex.from_frame(snaps[['week', 'team']]))]
dst = pd.DataFrame({'week': dst.week, 'team': dst.team, 'name': dst.team.map(TEAMS) + ' D/ST', 'tds': dst.dst})
if dst.name.isna().any(): raise SystemExit('Unknown team: ' + ', '.join(dst.team[dst.name.isna()].unique()))

out = pd.concat([out, quiet, dst], ignore_index=True)
out = out.fillna({c: 0 for c in out.columns.drop(['team', 'name'])}).sort_values('week', kind='stable')
num = out.columns.drop(['team', 'name'])
out[num] = out[num].astype(int)
# Both files are written at the end, so a failed download never leaves new scores beside old box scores.
g[['season', 'week', 'gameday', 'away_team', 'home_team', 'away_score', 'home_score']].astype(
    {'away_score': int, 'home_score': int}).to_csv('results_games.csv', index=False)
out.to_csv('results_players.csv', index=False)
print(len(g), 'games,', len(out), 'player games,', len(quiet), 'of them with snaps but no stats, season', season)
