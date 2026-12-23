"""Final scores and box-score stats for the current season, so the app can grade the bets it suggested.
Public nflverse data only. Writes results_games.csv and results_players.csv."""
import io, urllib.request
import pandas as pd

def get(url):
    with urllib.request.urlopen(url, timeout=120) as r: return r.read()

g = pd.read_csv(io.BytesIO(get('https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv')))
season = int(g.season.max())
g = g[(g.season == season) & g.home_score.notna()]
g[['season', 'week', 'gameday', 'away_team', 'home_team', 'away_score', 'home_score']].astype(
    {'away_score': int, 'home_score': int}).to_csv('results_games.csv', index=False)

s = pd.read_parquet(io.BytesIO(get(f'https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{season}.parquet')))
s = s[s.season_type == 'REG'].fillna(0)
out = pd.DataFrame({'week': s.week, 'team': s.team, 'name': s.player_display_name,
    'pass_yds': s.passing_yards, 'pass_tds': s.passing_tds, 'ints': s.passing_interceptions, 'pass_att': s.attempts, 'pass_cmp': s.completions,
    'rush_yds': s.rushing_yards, 'rush_att': s.carries, 'rec': s.receptions, 'rec_yds': s.receiving_yards,
    'tds': s.rushing_tds + s.receiving_tds + s.special_teams_tds + s.fumble_recovery_tds, 'fg_made': s.fg_made, 'fg_att': s.fg_att})
num = out.columns.drop(['team', 'name'])
out[num] = out[num].astype(int)
out.to_csv('results_players.csv', index=False)
print(len(g), 'games,', len(out), 'player games, season', season)
