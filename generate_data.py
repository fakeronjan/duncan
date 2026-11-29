"""
generate_data.py - reads duncan_ratings_with_standings.csv and writes JSON for the DUNCAN web frontend.
Run after duncan.py. Outputs to docs/data/.

Mirrors the LOBO/ZIDANE site architecture, with NBA-specific tweaks:
  - East/West conference mapping (per team, including historical relocations)
  - Single-year season display (e.g. "2025" = 2024-25 season per basketball-reference)
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timezone
import re
from bisect import bisect_right

os.makedirs('docs/data/teams', exist_ok=True)
os.makedirs('docs/data/seasons', exist_ok=True)

print("Reading ratings...")
df = pd.read_csv('duncan_ratings_with_standings.csv')
df['date'] = pd.to_datetime(df['date']).dt.date

games = pd.read_csv('all_nba_games.csv')
games['date_game'] = pd.to_datetime(games['date_game']).dt.date

# Refuse to build from stale ratings. The ratings file isn't in git (it comes
# from the ratings engine, cached in Actions), so a run on a machine with an old
# copy would publish old ratings: on 2026-10-02 a local run cut 2026 off at July 8.
_last_game = pd.to_datetime(games.loc[games["home_pts"].notna(), "date_game"]).max()
_last_rating = pd.to_datetime(df["date"]).max()
if _last_game - _last_rating > pd.Timedelta(days=3):
    raise SystemExit(f"Ratings end {_last_rating.date()} but games run through {_last_game.date()}: "
                     f"the ratings file is stale. Run the ratings engine first.")


# ── NBA conference mapping (covers all team names since 1980) ────────────────
TEAM_CONFERENCE = {
    # Eastern Conference
    'Atlanta Hawks':        'East',
    'Boston Celtics':       'East',
    'Brooklyn Nets':        'East',
    'Buffalo Braves':       'East',
    'Charlotte Bobcats':    'East',
    'Charlotte Hornets':    'East',
    'Chicago Bulls':        'East',
    'Cleveland Cavaliers':  'East',
    'Detroit Pistons':      'East',
    'Indiana Pacers':       'East',
    'Miami Heat':           'East',
    'Milwaukee Bucks':      'East',
    'New Jersey Nets':      'East',
    'New York Knicks':      'East',
    'New York Nets':        'East',
    'Orlando Magic':        'East',
    'Philadelphia 76ers':   'East',
    'Toronto Raptors':      'East',
    'Washington Bullets':   'East',
    'Washington Wizards':   'East',

    # Western Conference
    'Dallas Mavericks':                  'West',
    'Denver Nuggets':                    'West',
    'Golden State Warriors':             'West',
    'Houston Rockets':                   'West',
    'Kansas City Kings':                 'West',
    'Los Angeles Clippers':              'West',
    'Los Angeles Lakers':                'West',
    'Memphis Grizzlies':                 'West',
    'Minnesota Timberwolves':            'West',
    'New Orleans Hornets':               'West',
    'New Orleans Jazz':                  'West',
    'New Orleans Pelicans':              'West',
    'New Orleans/Oklahoma City Hornets': 'West',
    'Oklahoma City Thunder':             'West',
    'Phoenix Suns':                      'West',
    'Portland Trail Blazers':            'West',
    'Sacramento Kings':                  'West',
    'San Antonio Spurs':                 'West',
    'San Diego Clippers':                'West',
    'Seattle SuperSonics':               'West',
    'Utah Jazz':                         'West',
    'Vancouver Grizzlies':               'West',
}


# Era-aware conference history. Teams listed here switched conferences during
# our coverage window (1977+). The 1980-81 realignment moved Bulls/Bucks/Pacers
# to the East and Spurs/Rockets to the West; the 1978-79 reshuffle moved
# Pistons East and Rockets-Pistons swap completed earlier. Lookup is by season
# (basketball-reference end-year convention).
TEAM_CONFERENCE_HISTORY = {
    'Chicago Bulls':       [(1977, 1980, 'West'), (1981, 9999, 'East')],
    'Milwaukee Bucks':     [(1977, 1980, 'West'), (1981, 9999, 'East')],
    'Indiana Pacers':      [(1977, 1979, 'West'), (1980, 9999, 'East')],
    'Detroit Pistons':     [(1977, 1978, 'West'), (1979, 9999, 'East')],
    'Houston Rockets':     [(1977, 1980, 'East'), (1981, 9999, 'West')],
    'San Antonio Spurs':   [(1977, 1980, 'East'), (1981, 9999, 'West')],
    'New Orleans Jazz':    [(1977, 1979, 'East')],  # franchise relocated to Utah after 1979
}


def conference(team, season=None):
    if season is not None:
        history = TEAM_CONFERENCE_HISTORY.get(team)
        if history:
            s = int(season)
            for start, end, conf in history:
                if start <= s <= end:
                    return conf
    return TEAM_CONFERENCE.get(team, 'Other')


# ── Era-aware display names ─────────────────────────────────────────────────
# duncan.py uses canonical (current) franchise names internally so a team's
# rating is continuous across same-market rebrands. Historical UI views
# (GOAT, Champions, Standings, per-team Season cells) should show what the
# team was actually called at the time. Maps canonical → list of
# (start_season, end_season_inclusive, display_name) ranges. 9999 = ongoing.
# Seasons follow basketball-reference convention: season N = N-1 to N (i.e.
# season 2014 = the 2013-14 NBA season).
NBA_TEAM_DISPLAY_HISTORY = {
    'Washington Wizards':    [(1977, 1997, 'Washington Bullets'),
                              (1998, 9999, 'Washington Wizards')],
    'Charlotte Hornets':     [(1989, 2002, 'Charlotte Hornets'),
                              (2005, 2014, 'Charlotte Bobcats'),
                              (2015, 9999, 'Charlotte Hornets')],
    'New Orleans Pelicans':  [(2003, 2005, 'New Orleans Hornets'),
                              (2006, 2007, 'NO/OKC Hornets'),
                              (2008, 2013, 'New Orleans Hornets'),
                              (2014, 9999, 'New Orleans Pelicans')],
    'Brooklyn Nets':         [(1977, 1977, 'New York Nets'),
                              (1978, 2012, 'New Jersey Nets'),
                              (2013, 9999, 'Brooklyn Nets')],
}


def display_name(canonical, season):
    """Era-appropriate display name for the given canonical team and season."""
    history = NBA_TEAM_DISPLAY_HISTORY.get(canonical)
    if not history:
        return canonical
    s = int(season)
    for start, end, name in history:
        if start <= s <= end:
            return name
    return canonical


def current_display_name(canonical):
    """The team's most recent display name (used for dropdowns / current snapshot)."""
    history = NBA_TEAM_DISPLAY_HISTORY.get(canonical)
    if not history:
        return canonical
    return history[-1][2]


def historical_display_names(canonical):
    """Prior display names (most recent first), excluding the current name.
    Used to render '(formerly X / Y)' hints in the Team Summary dropdown."""
    history = NBA_TEAM_DISPLAY_HISTORY.get(canonical)
    if not history:
        return []
    current = history[-1][2]
    seen = {current}
    out = []
    for _, _, name in reversed(history[:-1]):
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


def clean(val):
    if pd.isna(val):
        return ''
    return str(val)


# duncan.py constructs last_match strings using the canonical franchise name
# (e.g. "W 117-116 vs. Charlotte Hornets" for a 2004-05 game when Charlotte
# was actually called the Bobcats). Rewrite the opponent portion with the
# era-appropriate display name so historical Team Summary / Standings views
# show the franchise's contemporary name. Format is "<W/L> <score> <vs.|@>
# <opponent>" - the opponent is the trailing portion (mirrors DILLON).
_LAST_MATCH_RE = re.compile(r'^([WLT])\s+(\d+\s*-\s*\d+)\s+(vs\.?(?:\s*\(N\))?|@)\s+(.+)$')

def era_aware_last_match(raw, season):
    if not raw:
        return raw
    m = _LAST_MATCH_RE.match(str(raw))
    if not m:
        return raw
    letter, score, venue, opponent = m.groups()
    return f"{letter} {score} {venue} {display_name(opponent.strip(), season)}"


def slug(name):
    return re.sub(r'[^\w]', '_', name).strip('_')


def _od_fields(r):
    """Return rating_o/rating_d/rank_o/rank_d safely from a row. Returns
    None for missing values so downstream consumers (UI / JSON) can
    render '-' rather than '0'."""
    return {
        'rating_o': round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
        'rating_d': round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
        'rank_o':   int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
        'rank_d':   int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
    }


def _played(result):
    """True iff this row represents an actual game played. Upstream now
    writes empty strings for non-game-days (was 'No Game' previously) -
    both must be treated as "didn't play" or the forward-fill of last_match
    breaks for any snapshot date a team didn't play on."""
    if result is None or pd.isna(result):
        return False
    s = str(result).strip()
    return s not in ('', 'No Game')


# is_game_day: any row where the team actually played that snapshot date
df['is_game_day'] = df['last_game_result'].apply(_played).astype(int)
# is_end_of_season: collapse season_flag (1=last regular, 2=last postseason) to one boolean
df['is_end_of_season'] = df['season_flag'].isin([1, 2]).astype(int)

# Per-(team, season) forward-filled last game. Keying by season prevents
# cross-season carry-forward - at the start of a new season, teams that
# haven't played yet correctly show empty rather than their previous-season
# Finals result.
_last_game_history = {}
for (team, season), tdf in df[df['is_game_day'] == 1].sort_values('date').groupby(['name', 'season']):
    _last_game_history[(team, int(season))] = (
        [str(d) for d in tdf['date'].tolist()],
        tdf['last_game_result'].tolist(),
        tdf['last_game_is_cup'].tolist() if 'last_game_is_cup' in tdf.columns else [0] * len(tdf),
    )


def last_game_as_of(team, snap_date_str, season):
    entry = _last_game_history.get((team, int(season)))
    if not entry:
        return ''
    dates, games_list, _ = entry
    idx = bisect_right(dates, snap_date_str) - 1
    return games_list[idx] if idx >= 0 else ''


def last_game_date_as_of(team, snap_date_str, season):
    entry = _last_game_history.get((team, int(season)))
    if not entry:
        return ''
    dates, _, _ = entry
    idx = bisect_right(dates, snap_date_str) - 1
    return dates[idx] if idx >= 0 else ''


def last_game_is_cup_as_of(team, snap_date_str, season):
    """1 iff the team's most recent game as of snap_date_str is the NBA Cup final."""
    entry = _last_game_history.get((team, int(season)))
    if not entry:
        return 0
    dates, _, cup_list = entry
    idx = bisect_right(dates, snap_date_str) - 1
    return int(cup_list[idx]) if idx >= 0 else 0


# Per-season last regular-season date - used to flag playoff vs regular-season entries
_rs_end_dates = (
    df[df['season_flag'] == 1]
    .groupby('season')['date']
    .max()
    .to_dict()
)


def is_playoff(season, date_val):
    rs_end = _rs_end_dates.get(season)
    if rs_end is None:
        return False
    return date_val > rs_end


# Regular-season-end record per (team, season)
_reg_record_lookup = {
    (row['name'], int(row['season'])): row['record']
    for _, row in df[df['season_flag'] == 1].iterrows()
}

# End-of-playoffs combined record per (team, season). Used to derive the
# eventual playoff portion via _parse_record subtraction below - so GOAT
# rows show the team's playoff record regardless of which snapshot the row
# itself comes from (RS-end snapshots wouldn't otherwise know it).
_full_record_lookup = {
    (row['name'], int(row['season'])): row['record']
    for _, row in df[df['season_flag'] == 2].iterrows()
}


def _parse_record(rec):
    if not rec or pd.isna(rec):
        return None
    m = re.match(r'(\d+)\s*-\s*(\d+)', str(rec))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def playoff_record(full_record, regular_record):
    f = _parse_record(full_record)
    r = _parse_record(regular_record)
    if not f or not r:
        return ''
    pw, pl = f[0] - r[0], f[1] - r[1]
    if pw < 0 or pl < 0:
        return ''
    return f"{pw}-{pl}"


# ── Title Odds (season + playoff Monte Carlo, playoff_sim.py) ────────────────
# Replaced the leave-one-season-out logistic model 2026-09-25 (ported from
# LOBO). Every snapshot simulates the rest of the regular season, seeds that
# era's format (division-winner rules, play-in), and plays the bracket;
# played games are fixed. Seasons are cached by fingerprint (see
# playoff_sim.compute_cached), so a daily run recomputes only what changed.
print("Computing title odds (season + playoff Monte Carlo)...")
import playoff_sim
from duncan import REGULAR_SEASON_GAMES

_DIV = pd.read_csv('nba_divisions.csv')
_DIV_BY = {(int(r.season), r.team): (r.conference, r.division) for r in _DIV.itertuples()}


def _conf_of(team, season):
    if (season, team) in _DIV_BY:
        return _DIV_BY[(season, team)][0]
    return conference(team, season)


def _div_of(team, season):
    # Divisions unchanged since the 2004-05 realignment: later seasons use 2015's.
    return _DIV_BY.get((min(season, 2015), team), (None, 'none'))[1]


_sim_games = games.copy()
if 'is_nba_cup_final' in _sim_games.columns:
    _sim_games = _sim_games[_sim_games['is_nba_cup_final'] != 1]  # not a standings game
_sim_games = _sim_games.rename(columns={'date_game': 'date', 'home_team_name': 'home',
                                        'visitor_team_name': 'away'})
if 'is_neutral' not in _sim_games.columns:
    _sim_games['is_neutral'] = 0
_sim_games = _sim_games[['season', 'date', 'home', 'away', 'home_pts', 'visitor_pts', 'is_neutral']].copy()
_sim_games['date'] = pd.to_datetime(_sim_games['date'])
# Current season's remaining schedule: basketball-reference's unplayed rows.
# Unplayed rows dated before the latest played game are stale postponements.
_loaded = pd.read_csv('loaded_nba_games.csv')
_cur_season = int(_sim_games['season'].max())
_sched = _loaded[(_loaded['season'] == _cur_season) & _loaded['home_pts'].isna()].copy()
if not _sched.empty:
    _sched['date'] = pd.to_datetime(_sched['date_game'], format='%a, %b %d, %Y')
    _last_played = _sim_games.loc[_sim_games['season'] == _cur_season, 'date'].max()
    _sched = _sched[_sched['date'] >= _last_played]
    from duncan import TEAM_ALIASES, neutral_flags
    _sim_games = pd.concat([_sim_games, pd.DataFrame({
        'season': _cur_season, 'date': _sched['date'],
        'home': _sched['home_team_name'].replace(TEAM_ALIASES),
        'away': _sched['visitor_team_name'].replace(TEAM_ALIASES),
        'home_pts': np.nan, 'visitor_pts': np.nan,
        'is_neutral': neutral_flags(_sched).to_numpy()})], ignore_index=True)
    _pi = _loaded[(_loaded['season'] == _cur_season) & (_loaded['game_remarks'] == 'Play-In Game')]
    _pi_keys = set(zip(pd.to_datetime(_pi['date_game'], format='%a, %b %d, %Y'),
                       _pi['home_team_name'].replace(TEAM_ALIASES),
                       _pi['visitor_team_name'].replace(TEAM_ALIASES)))
    _cur = _sim_games['season'] == _cur_season
    _cg = _sim_games[_cur]
    _kept, _dropped = playoff_sim.drop_surplus_series_rows(
        _cg, _cur_season, REGULAR_SEASON_GAMES.get(_cur_season, 82),
        pd.Series([k in _pi_keys for k in zip(_cg['date'], _cg['home'], _cg['away'])], index=_cg.index))
    for _i in _dropped:
        _r = _sim_games.loc[_i]
        print(f"  Dropped stale playoff row: {_r['date'].date()} {_r['away']} @ {_r['home']}")
    _sim_games = pd.concat([_sim_games[~_cur], _kept], ignore_index=True)

_sim_ratings = df[['season', 'date', 'name', 'rating']].copy()
_sim_ratings['date'] = pd.to_datetime(_sim_ratings['date'])
_sim_ratings['season'] = _sim_ratings['season'].astype(int)
_sim_rs_end = {int(k): pd.Timestamp(v) for k, v in _rs_end_dates.items()}
_playoff_odds, _brackets = playoff_sim.compute_cached(
    _sim_games, _sim_ratings, lambda s: REGULAR_SEASON_GAMES.get(s, 82), _conf_of, _div_of,
    _cur_season, _sim_rs_end)
_playoff_odds['date'] = _playoff_odds['date'].dt.date
_rid_by_date = df.drop_duplicates('date').set_index('date')['ranking_id'].to_dict()
_playoff_odds['ranking_id'] = _playoff_odds['date'].map(_rid_by_date)
# Only non-zero odds are cached: eliminated teams render '-'.
_title_odds_cache = {}  # (ranking_id, team) -> float
for rid, team, p in _playoff_odds[['ranking_id', 'team', 'champ']].itertuples(index=False):
    if p > 0 and not pd.isna(rid):
        _title_odds_cache[(int(rid), team)] = float(p)


# ── Playoff odds tab (docs/data/playoff_odds/) ──
# One file per season: a snapshot for every date from the end of the regular
# season on, with seeds, series so far, and the chance to get past each round
# (last = title odds). Same schema as LOBO's.
def _playoff_odds_json():
    rt = df.set_index(['date', 'name'])
    seasons_out = []
    for season in sorted(_brackets, reverse=True):
        names, short = playoff_sim.round_names(season)
        n_rounds = len(names)
        enter = playoff_sim.entry_rounds(season)
        po = _playoff_odds[_playoff_odds['season'] == season].set_index(['date', 'team'])
        sg = _sim_games[(_sim_games['season'] == season) & _sim_games['home_pts'].notna()]
        snaps = []
        for d, (seeds, matchups, n_sims) in sorted(_brackets[season].items()):
            d_date = d.date() if hasattr(d, 'date') else d
            series = {}
            for rnd, bo, ta, tb, wins, decided in matchups:
                for me, opp in ((ta, tb), (tb, ta)):
                    w = wins.count(me); l = len(wins) - w
                    series.setdefault(me, []).append({
                        'round': short[rnd - 1], 'opp': opp, 'w': w, 'l': l, 'best_of': bo,
                        'done': decided is not None, 'won': decided == me})
            teams = []
            for team, seed in seeds.items():
                if seed not in enter or (d_date, team) not in po.index:
                    continue
                pr = po.loc[(d_date, team)]
                adv = [float(pr[f'r{k}']) for k in range(2, n_rounds + 1)] + [float(pr['champ'])]
                r = rt.loc[(d_date, team)]
                ser = series.get(team, [])
                teams.append({
                    'team': team, 'seed': seed, 'enter': int(enter[seed]),
                    'rating': round(float(r['rating']), 2), 'rank': int(r['rank']),
                    'rating_o': round(float(r['rating_o']), 2), 'rank_o': int(r['rank_o']),
                    'rating_d': round(float(r['rating_d']), 2), 'rank_d': int(r['rank_d']),
                    'adv': [round(x, 4) for x in adv],
                    # Lost a matchup and nothing left to play (the 7-vs-8 play-in
                    # loser still has the game for the 8th seed).
                    'eliminated': any(x['done'] and not x['won'] for x in ser)
                                  and not any(not x['done'] for x in ser),
                    'series': ser,
                })
            day = sg[sg['date'] == pd.Timestamp(d_date)]
            played = [x for x in matchups if x[4]]
            if any(t['adv'][-1] >= 1.0 for t in teams):
                stage = 'Champion'
            elif not played:
                stage = 'Before playoffs'
            else:
                live = [x for x in matchups if x[5] is None]
                stage = names[min(x[0] for x in live) - 1] if live else names[max(x[0] for x in played) - 1]
            snaps.append({
                'date': str(d_date), 'stage': stage, 'n_sims': int(n_sims),
                'results': [{'home': x.home, 'away': x.away, 'hp': int(x.home_pts), 'vp': int(x.visitor_pts)}
                            for x in day.itertuples(index=False)] if played else [],
                'teams': teams,
            })
        seasons_out.append({'season': int(season), 'rounds': names, 'rounds_short': short,
                            'snapshots': snaps})
    return {'n_sims': playoff_sim.N_SIMS, 'current_season': int(_cur_season),
            'seasons': seasons_out}


# Per-snapshot rank (1 = highest odds among alive teams)
_title_odds_rank_cache = {}
_to_pairs_by_rid = {}
for (rid, team), odds in _title_odds_cache.items():
    if odds is None or odds <= 0:
        continue
    _to_pairs_by_rid.setdefault(rid, []).append((team, odds))
for rid, pairs in _to_pairs_by_rid.items():
    pairs.sort(key=lambda x: -x[1])
    rank_map = {}
    prev_odds = None
    prev_rank = 0
    for i, (team, odds) in enumerate(pairs, start=1):
        if odds != prev_odds:
            prev_rank = i
            prev_odds = odds
        rank_map[team] = prev_rank
    _title_odds_rank_cache[rid] = rank_map

print(f"  Title odds cached for {len(_title_odds_cache):,} (snapshot, team) pairs")

# Playoff odds (Standings / Team Summary "Playoff / Title Odds"): the share of
# sims reaching the first round proper. From 2020 the sim's 'playoffs' also
# counts play-in teams, so it's 'r2' (reaching the round after the play-in).
_po_odds_cache = {}
for rid, season_, team, p0, p2 in _playoff_odds[['ranking_id', 'season', 'team', 'playoffs', 'r2']].itertuples(index=False):
    p = p2 if int(season_) >= 2020 else p0
    if p > 0 and not pd.isna(rid):
        _po_odds_cache[(int(rid), team)] = float(p)
_po_odds_rank_cache = {}
for rid, pairs in pd.Series(_po_odds_cache).groupby(level=0):
    order = pairs.sort_values(ascending=False)
    rank_map, prev, prev_rank = {}, None, 0
    for i, ((_, team), v) in enumerate(order.items(), start=1):
        if v != prev:
            prev_rank, prev = i, v
        rank_map[team] = prev_rank
    _po_odds_rank_cache[rid] = rank_map

# Projected record (Standings' Proj Record bar), while the regular season is going.
_proj_cache = {}
if 'proj_mid' in _playoff_odds.columns:
    for rid, team, a, b, c, gms in _playoff_odds[['ranking_id', 'team', 'proj_lo', 'proj_mid', 'proj_hi',
                                                   'proj_games']].itertuples(index=False):
        if not pd.isna(b) and not pd.isna(rid):
            _proj_cache[(int(rid), team)] = {'proj': [int(a), int(b), int(c)], 'proj_games': int(gms)}


def _po_fields(ranking_id, team):
    rm = _po_odds_rank_cache.get(int(ranking_id))
    return {'playoff_odds': _po_odds_cache.get((int(ranking_id), team)),
            'playoff_odds_rank': rm.get(team) if rm else None}


def _proj(ranking_id, team):
    return _proj_cache.get((int(ranking_id), team), {})


def _title_odds_val(ranking_id, team):
    return _title_odds_cache.get((int(ranking_id), team))


def _title_odds_rk(ranking_id, team):
    rm = _title_odds_rank_cache.get(int(ranking_id))
    return rm.get(team) if rm else None


# ── 1. Current standings ─────────────────────────────────────────────────────
print("Writing current_standings.json...")
latest_id = int(df['ranking_id'].max())
latest = df[df['ranking_id'] == latest_id].sort_values('rank').copy()
latest_date = str(latest['date'].iloc[0])

standings_data = {
    'updated': latest_date,
    'teams': [
        {
            'rank':            int(r['rank']),
            'team':            r['name'],
            'display_name':    display_name(r['name'], r['season']),
            'conference':      conference(r['name'], r['season']),
            'rating':          round(float(r['rating']), 3),
            **_od_fields(r),
            'title_odds':      _title_odds_val(r['ranking_id'], r['name']),
            'title_odds_rank': _title_odds_rk(r['ranking_id'], r['name']),
            **_po_fields(r['ranking_id'], r['name']),
            **_proj(r['ranking_id'], r['name']),
            'record':          clean(r['record']),
            'last_match':      era_aware_last_match(clean(r['last_game_result']) if _played(r['last_game_result']) else last_game_as_of(r['name'], str(r['date']), r['season']), r['season']),
            'last_match_is_cup': int(r['last_game_is_cup']) if _played(r['last_game_result']) else last_game_is_cup_as_of(r['name'], str(r['date']), r['season']),
            'finals_status':   int(r['finals_status']) if not pd.isna(r['finals_status']) else 0,
            'cup_status':      int(r['cup_status']) if 'cup_status' in r and not pd.isna(r['cup_status']) else 0,
        }
        for _, r in latest.iterrows()
    ],
}
with open('docs/data/current_standings.json', 'w') as f:
    json.dump(standings_data, f, separators=(',', ':'))

# ── 2. GOAT tables (end-of-RS + end-of-playoffs) ─────────────────────────────
# Two lists, matching the SAKIC/GRIFFEY fleet pattern:
#   goat_rs.json - top 50 single-season ratings at end of regular season, all teams.
#   goat_ps.json - top 50 single-season ratings at end of playoffs, Finals participants only.
# Both gated to fully-complete seasons (a season is "complete" once a
# season_flag == 2 row exists for that season - i.e. the Finals have ended).
print("Writing goat_rs.json + goat_ps.json...")

# Short / disrupted seasons - flagged on GOAT/Standings/Champions/TeamSummary
# rows so the UI can tag them inline. Small samples bias ratings; the tag
# adds context without altering the model. Categories drive UI color:
#   'cancelled' (red)  - season or major portion never played
#   'labor'     (amber) - strike or lockout shortened a played season
#   'covid'     (yellow) - COVID-related disruption
SHORT_SEASONS = {
    1999: {
        'tag': 'lockout 50g',
        'category': 'labor',
        'note': "The 1998-99 season was shortened to 50 games by a lockout that ran from July 1998 to January 1999.",
    },
    2012: {
        'tag': 'lockout 66g',
        'category': 'labor',
        'note': "The 2011-12 season was shortened to 66 games by a lockout that ran from July 2011 to December 2011.",
    },
    2020: {
        'tag': 'COVID bubble',
        'category': 'covid',
        'note': "The 2019-20 regular season was halted in March 2020 with ~65-70 games played per team; the season resumed in a single-site bubble in Orlando in July 2020.",
    },
    2021: {
        'tag': 'COVID 72g',
        'category': 'covid',
        'note': "The 2020-21 season was shortened to 72 games and started two months late (Dec 22) due to ongoing COVID disruption.",
    },
}

completed_seasons = set(df.loc[df['season_flag'] == 2, 'season'].astype(int).unique())


def build_goat(flag, require_finalist, sort_col='rating'):
    rows = df[(df['season_flag'] == flag) &
              (df['season'].astype(int).isin(completed_seasons))].copy()
    if require_finalist:
        # Champions only - the PS GOAT is a greatest-CHAMPIONS list; dominant
        # non-winning seasons live on the RS GOAT. Length rounds down to the
        # nearest 10 (capped at 50) so it grows cleanly as titles accrue.
        rows = rows[rows['finals_status'].fillna(0) == 2]
        n = min(50, (len(rows) // 10) * 10)
    else:
        n = 50
    # Drop any rows missing the sort column (older snapshots that pre-date
    # the O/D port wouldn't have rating_o/rating_d populated).
    rows = rows[rows[sort_col].notna()]
    rows = rows.sort_values(sort_col, ascending=False).head(n).reset_index(drop=True)
    out = []
    for i, (_, r) in enumerate(rows.iterrows()):
        s = int(r['season'])
        reg = _reg_record_lookup.get((r['name'], s), '')
        full = _full_record_lookup.get((r['name'], s), '')
        out.append({
            'rank':             i + 1,
            'team':             r['name'],
            'display_name':     display_name(r['name'], r['season']),
            'conference':       conference(r['name'], r['season']),
            'season':           s,
            'short_season':          s in SHORT_SEASONS,
            'short_season_tag':      SHORT_SEASONS.get(s, {}).get('tag', '')      if s in SHORT_SEASONS else '',
            'short_season_category': SHORT_SEASONS.get(s, {}).get('category', '') if s in SHORT_SEASONS else '',
            'short_season_note':     SHORT_SEASONS.get(s, {}).get('note', '')     if s in SHORT_SEASONS else '',
            'rating':           round(float(r['rating']), 3),
            **_od_fields(r),
            'record':           clean(full or r['record']),
            'regular_record':   reg,
            'playoff_record':   playoff_record(full, reg) if full else '',
            'finals_status':    int(r['finals_status']) if not pd.isna(r['finals_status']) else 0,
            'cup_status':       int(r['cup_status']) if 'cup_status' in r and not pd.isna(r['cup_status']) else 0,
        })
    return out


# Six GOAT files: {Rating, Offense, Defense} × {RS-end, PS-end}. The
# PS-end variants are restricted to Finals participants so the list shows
# actual championship contenders, not playoff flameouts. Mirrors DILLON.
goat_files = [
    ('goat_rs.json',   1, False, 'rating'),
    ('goat_ps.json',   2, True,  'rating'),
    ('goat_rs_o.json', 1, False, 'rating_o'),
    ('goat_rs_d.json', 1, False, 'rating_d'),
    ('goat_ps_o.json', 2, True,  'rating_o'),
    ('goat_ps_d.json', 2, True,  'rating_d'),
]
for fname, flag, require_finalist, sort_col in goat_files:
    payload = build_goat(flag=flag, require_finalist=require_finalist, sort_col=sort_col)
    with open(f'docs/data/{fname}', 'w') as f:
        json.dump(payload, f, separators=(',', ':'))

# ── 3. Per-team JSON files ───────────────────────────────────────────────────
print("Writing per-team JSON files...")
team_data = df[(df['is_game_day'] == 1) | (df['is_end_of_season'] == 1)].copy()
team_data = team_data.sort_values(['name', 'season', 'date'])

all_teams = sorted(df['name'].unique())
teams_index = []

for team in all_teams:
    tdf = team_data[team_data['name'] == team]
    if len(tdf) == 0:
        continue

    team_slug = slug(team)
    teams_index.append({
        'name': team,
        'display_name': current_display_name(team),
        'historical_names': historical_display_names(team),
        'conference': conference(team),
        'slug': team_slug,
    })

    seasons = {}
    for season, sdf in tdf.groupby('season'):
        rs_end = _rs_end_dates.get(season)
        final_reg = _reg_record_lookup.get((team, int(season)))
        entries = []
        for _, r in sdf.sort_values('date').iterrows():
            in_postseason = (rs_end is not None) and (r['date'] > rs_end) and (final_reg is not None)
            if in_postseason:
                reg = final_reg
                po  = playoff_record(r['record'], final_reg)
            else:
                reg = clean(r['record'])
                po  = ''
            entries.append({
                'date':              str(r['date']),
                'display_name':      display_name(team, season),
                'conference':        conference(team, season),
                'rating':            round(float(r['rating']), 3),
                'rank':              int(r['rank']),
                **_od_fields(r),
                'title_odds':        _title_odds_val(r['ranking_id'], team),
                'title_odds_rank':   _title_odds_rk(r['ranking_id'], team),
                **_po_fields(r['ranking_id'], team),
                **_proj(r['ranking_id'], team),
                'record':            clean(r['record']),
                'regular_record':    reg,
                'playoff_record':    po,
                'last_match':        era_aware_last_match(clean(r['last_game_result']) if _played(r['last_game_result']) else last_game_as_of(team, str(r['date']), season), season),
                'last_match_is_cup': int(r['last_game_is_cup']) if _played(r['last_game_result']) else last_game_is_cup_as_of(team, str(r['date']), season),
                'is_end_of_season':  int(r['is_end_of_season']),
                'season_flag':       int(r['season_flag']),
                'is_playoff':        int(is_playoff(season, r['date'])),
                'finals_status':     int(r['finals_status']) if not pd.isna(r['finals_status']) else 0,
                'cup_status':        int(r['cup_status']) if 'cup_status' in r and not pd.isna(r['cup_status']) else 0,
            })
        seasons[int(season)] = entries

    with open(f'docs/data/teams/{team_slug}.json', 'w') as f:
        json.dump({'team': team, 'conference': conference(team), 'seasons': seasons},
                  f, separators=(',', ':'))

teams_index.sort(key=lambda x: x['name'])
with open('docs/data/teams_index.json', 'w') as f:
    json.dump(teams_index, f, separators=(',', ':'))

# ── 4. Season standings files ─────────────────────────────────────────────────
print("Writing season standings files...")
all_seasons = sorted(df['season'].unique())

for season in all_seasons:
    sdf = df[df['season'] == season]
    snapshots = []
    for ranking_id, rdf in sdf.groupby('ranking_id'):
        rdf = rdf.sort_values('rank')
        snap_date = str(rdf['date'].iloc[0])
        flag = int(rdf['season_flag'].iloc[0])
        label = None
        if flag == 1:
            label = 'End of regular season'
        elif flag == 2:
            label = 'End of playoffs'

        snap_date_obj = rdf['date'].iloc[0]
        rs_end = _rs_end_dates.get(season)
        in_postseason = (rs_end is not None) and (snap_date_obj > rs_end)

        teams_snap = []
        for _, r in rdf.iterrows():
            if in_postseason:
                reg = _reg_record_lookup.get((r['name'], int(season)), r['record'])
                po  = playoff_record(r['record'], reg)
            else:
                reg = clean(r['record'])
                po  = ''
            played_today = _played(r['last_game_result'])
            teams_snap.append({
                'rank':            int(r['rank']),
                'team':            r['name'],
                'display_name':    display_name(r['name'], season),
                'conference':      conference(r['name'], season),
                'rating':          round(float(r['rating']), 3),
                **_od_fields(r),
                'title_odds':      _title_odds_val(r['ranking_id'], r['name']),
                'title_odds_rank': _title_odds_rk(r['ranking_id'], r['name']),
                **_po_fields(r['ranking_id'], r['name']),
                **_proj(r['ranking_id'], r['name']),
                'record':          clean(r['record']),
                'regular_record':  reg,
                'playoff_record':  po,
                'last_match':      era_aware_last_match(clean(r['last_game_result']) if played_today else last_game_as_of(r['name'], snap_date, season), season),
                'last_match_is_cup': int(r['last_game_is_cup']) if played_today else last_game_is_cup_as_of(r['name'], snap_date, season),
                'last_match_date': snap_date if played_today else last_game_date_as_of(r['name'], snap_date, season),
                'finals_status':   int(r['finals_status']) if not pd.isna(r['finals_status']) else 0,
            'cup_status':      int(r['cup_status']) if 'cup_status' in r and not pd.isna(r['cup_status']) else 0,
            })
        snapshots.append({'date': snap_date, 'label': label, 'teams': teams_snap})

    snapshots.sort(key=lambda x: x['date'])
    with open(f'docs/data/seasons/{int(season)}.json', 'w') as f:
        json.dump({'season': int(season), 'snapshots': snapshots}, f, separators=(',', ':'))

seasons_meta = {
    'seasons':    [int(s) for s in reversed(all_seasons)],
    'first_date': str(games['date_game'].min()),  # actual first game (not first rated date)
    'last_date':  str(games['date_game'].max()),
    'generated_at': datetime.now(timezone.utc).isoformat(),
    # Fleet-wide disrupted-season lookup - SPA references this to render
    # tags + footnotes consistently across Standings / Team Summary / Champions / GOAT.
    'disrupted_seasons': {
        str(year): {'tag': info['tag'], 'category': info['category'], 'note': info['note']}
        for year, info in SHORT_SEASONS.items()
    },
}
with open('docs/data/seasons_index.json', 'w') as f:
    json.dump(seasons_meta, f, separators=(',', ':'))

# ── 5. Champions table ────────────────────────────────────────────────────────
print("Writing champions.json...")

# Pre-Finals snapshot per season: the ranking_id of the last rating snapshot
# STRICTLY BEFORE the Finals series begins, for each season. Used in the
# Lists sub-view to evaluate matchup quality / closeness / upsets without
# the circularity of letting the Finals result colour the "going-in" rating.
# Mirrors DILLON's week-103 pre-SB snapshot pattern.
def _build_pre_finals_lookup():
    out = {}
    for season in df['season'].unique():
        season_df = df[df['season'] == season]
        champ_names = season_df[season_df['champ'] == 1]['name'].unique()
        ru_names    = season_df[season_df['runnerup'] == 1]['name'].unique()
        if len(champ_names) == 0 or len(ru_names) == 0:
            continue
        champ, ru = champ_names[0], ru_names[0]
        rs_end = _rs_end_dates.get(season)
        season_games = games[games['season'] == season]
        if rs_end is not None:
            season_games = season_games[season_games['date_game'] > rs_end]
        # Finals = playoff games where these two specific teams meet
        finals = season_games[
            ((season_games['home_team_name'] == champ) & (season_games['visitor_team_name'] == ru)) |
            ((season_games['home_team_name'] == ru) & (season_games['visitor_team_name'] == champ))
        ]
        if finals.empty:
            continue
        finals_g1_date = finals['date_game'].min()
        # Latest ranking_id with date strictly before Finals Game 1.
        pre = season_df[season_df['date'] < finals_g1_date]
        if pre.empty:
            continue
        pre_id = int(pre['ranking_id'].max())
        snap = season_df[season_df['ranking_id'] == pre_id]
        for _, r in snap.iterrows():
            out[(r['name'], int(season))] = {
                'rating': round(float(r['rating']), 3),
                'rank':   int(r['rank']),
                'record': clean(r['record']),
                **_od_fields(r),
            }
    return out

_pre_finals_lookup = _build_pre_finals_lookup()
print(f"  pre-Finals snapshots computed for {len(set(s for (_, s) in _pre_finals_lookup))} seasons")

# End-of-regular-season rating per (team, season): the snapshot flagged
# season_flag == 1 (the same one labeled "End of regular season"). The champion
# entry's own `rating` is the end-of-playoffs (flag == 2) rating, so pairing the
# two gives the Lists sub-view its "biggest playoff leap" ranking (PO - RS).
_rs_rating_lookup = {
    (r['name'], int(r['season'])): round(float(r['rating']), 3)
    for _, r in df[df['season_flag'] == 1].iterrows()
}

# End-of-regular-season title odds per (team, season): the model's championship
# probability for that team at the End-of-regular-season snapshot (flag == 1),
# i.e. how likely the eventual champion looked the day the playoffs began. Powers
# the Champions "Biggest favorites" / "Longest shots" lists. title_odds_rank is
# the team's rank in those league-wide (sum-to-100%) odds at that snapshot. Odds
# are produced for every season (the model trains on 2004+ and is applied to all),
# so this covers the full champions list, not just the modern era.
_rs_title_odds_lookup = {}
_rs_title_odds_rank_lookup = {}
for _, r in df[df['season_flag'] == 1].iterrows():
    key = (r['name'], int(r['season']))
    _rs_title_odds_lookup[key]      = _title_odds_val(r['ranking_id'], r['name'])
    _rs_title_odds_rank_lookup[key] = _title_odds_rk(r['ranking_id'], r['name'])

def pre_finals_fields(name, season, reg_record):
    """Return the pre-Finals rating/rank/playoff_record block, or empty if missing."""
    p = _pre_finals_lookup.get((name, int(season)))
    if p is None:
        return {}
    return {
        'rating_pre':         p['rating'],
        'rank_pre':           p['rank'],
        'rating_o_pre':       p.get('rating_o'),
        'rating_d_pre':       p.get('rating_d'),
        'rank_o_pre':         p.get('rank_o'),
        'rank_d_pre':         p.get('rank_d'),
        'playoff_record_pre': playoff_record(p['record'], reg_record),
    }


champions = []
for season in sorted(df['season'].unique(), reverse=True):
    sdf = df[(df['season'] == season) & (df['season_flag'] == 2)]
    if sdf.empty:
        continue
    champ_row = sdf[sdf['champ'] == 1]
    ru_row = sdf[sdf['runnerup'] == 1]
    if champ_row.empty or ru_row.empty:
        continue

    cr = champ_row.iloc[0]
    rr = ru_row.iloc[0]

    season_games = games[games['season'] == season]
    final_score = ''
    series_score = ''
    if not season_games.empty:
        last_game = season_games.sort_values('date_game').iloc[-1]
        if last_game['home_team_name'] == cr['name']:
            final_score = f"{int(last_game['home_pts'])}-{int(last_game['visitor_pts'])}"
        elif last_game['visitor_team_name'] == cr['name']:
            final_score = f"{int(last_game['visitor_pts'])}-{int(last_game['home_pts'])}"

        # Series: count champion vs runner-up wins in the postseason
        rs_end = _rs_end_dates.get(season)
        playoff_games = season_games[season_games['date_game'] > rs_end] if rs_end is not None else season_games
        finals = playoff_games[
            ((playoff_games['home_team_name'] == cr['name']) & (playoff_games['visitor_team_name'] == rr['name'])) |
            ((playoff_games['home_team_name'] == rr['name']) & (playoff_games['visitor_team_name'] == cr['name']))
        ]
        cw, rw = 0, 0
        for _, g in finals.iterrows():
            home_won = g['home_pts'] > g['visitor_pts']
            champ_was_home = g['home_team_name'] == cr['name']
            if home_won == champ_was_home:
                cw += 1
            else:
                rw += 1
        if cw + rw > 0:
            series_score = f"{cw}-{rw}"

    champ_reg = _reg_record_lookup.get((cr['name'], int(season)), '')
    ru_reg    = _reg_record_lookup.get((rr['name'], int(season)), '')

    champions.append({
        'season':       int(season),
        'series':       series_score,
        'final_score':  final_score,
        'champion': {
            'team':           cr['name'],
            'display_name':   display_name(cr['name'], season),
            'conference':     conference(cr['name'], season),
            'rating':         round(float(cr['rating']), 3),
            'rating_rs':      _rs_rating_lookup.get((cr['name'], int(season))),
            'rs_title_odds':      _rs_title_odds_lookup.get((cr['name'], int(season))),
            'rs_title_odds_rank': _rs_title_odds_rank_lookup.get((cr['name'], int(season))),
            'rank':           int(cr['rank']),
            **_od_fields(cr),
            'record':         clean(cr['record']),
            'regular_record': champ_reg,
            'playoff_record': playoff_record(cr['record'], champ_reg),
            'cup_status':     int(cr['cup_status']) if 'cup_status' in cr and not pd.isna(cr['cup_status']) else 0,
            **pre_finals_fields(cr['name'], season, champ_reg),
        },
        'runner_up': {
            'team':           rr['name'],
            'display_name':   display_name(rr['name'], season),
            'conference':     conference(rr['name'], season),
            'rating':         round(float(rr['rating']), 3),
            'rank':           int(rr['rank']),
            **_od_fields(rr),
            'record':         clean(rr['record']),
            'regular_record': ru_reg,
            'playoff_record': playoff_record(rr['record'], ru_reg),
            'cup_status':     int(rr['cup_status']) if 'cup_status' in rr and not pd.isna(rr['cup_status']) else 0,
            **pre_finals_fields(rr['name'], season, ru_reg),
        },
    })

# Pre-1977 NBA Finals counts (1947-1976), keyed by team name as it appears in our data.
# Franchises that no longer exist or relocated under different names (e.g. Minneapolis
# Lakers, Syracuse Nationals, St. Louis Hawks, Fort Wayne Pistons) are NOT carried over -
# matches the city-name-separate philosophy used elsewhere in the site.
# The 1977-1979 champions (Blazers, Bullets, Sonics) are now tracked by the live ratings
# era and excluded here.
PRE_1977_CHAMPIONSHIPS = {
    'Boston Celtics':         13,  # 1957, 1959-66, 1968, 1969, 1974, 1976
    'Los Angeles Lakers':      1,  # 1972
    'Philadelphia 76ers':      1,  # 1967
    'New York Knicks':         2,  # 1970, 1973
    'Milwaukee Bucks':         1,  # 1971
    'Golden State Warriors':   1,  # 1975
}

PRE_1977_RUNNER_UPS = {
    'New York Knicks':         4,  # 1951, 1952, 1953, 1972
    'Boston Celtics':          1,  # 1958
    'Los Angeles Lakers':      8,  # 1962, 1963, 1965, 1966, 1968, 1969, 1970, 1973
    'Milwaukee Bucks':         1,  # 1974
    'Washington Wizards':      1,  # 1975 (as Bullets)
    'Phoenix Suns':            1,  # 1976
}

# Running counts: walk chronologically (oldest first), seeded with pre-1977 totals
_champ_count = dict(PRE_1977_CHAMPIONSHIPS)
_ru_count    = dict(PRE_1977_RUNNER_UPS)
for entry in reversed(champions):
    ct = entry['champion']['team']
    rt = entry['runner_up']['team']
    _champ_count[ct] = _champ_count.get(ct, 0) + 1
    _ru_count[rt]    = _ru_count.get(rt, 0) + 1
    entry['champion']['title_count']      = _champ_count[ct]
    entry['runner_up']['runner_up_count'] = _ru_count[rt]

with open('docs/data/champions.json', 'w') as f:
    json.dump({'NBA': champions}, f, separators=(',', ':'))

# Split per season so the page loads only the season it shows.
print("Writing playoff_odds/...")
os.makedirs('docs/data/playoff_odds', exist_ok=True)
_po = _playoff_odds_json()
for _s in _po['seasons']:
    with open(f"docs/data/playoff_odds/{_s['season']}.json", 'w') as f:
        json.dump(_s, f, separators=(',', ':'))
with open('docs/data/playoff_odds/index.json', 'w') as f:
    json.dump({'n_sims': _po['n_sims'], 'current_season': _po['current_season'],
               'seasons': [_s['season'] for _s in _po['seasons']]}, f, separators=(',', ':'))

# ── Daily Matchups tab (docs/data/daily_matchups/) ───────────────────────────
# Every game of a day from the ratings going into it: win probability, line,
# O/U, and each team's playoff and title odds with a win and with a loss.
# 1977 on; finished seasons are cached (daily_matchups.py). The live season
# previews only its next game day, including opening night before any game
# of the season has been played (last season's final ratings).
import daily_matchups
from duncan import TEAM_ALIASES as _ALIASES, neutral_flags as _neutral_flags

print("Writing daily_matchups/...")
_dm_games = _sim_games
_unplayed = _loaded[_loaded['home_pts'].isna()]
_dm_live = int(_unplayed['season'].max()) if len(_unplayed) else None
if _dm_live is not None and _dm_live < _cur_season:
    _dm_live = None                          # leftover postponements from an old season
if _dm_live is not None and _dm_live > _cur_season:
    # A new season's schedule is out but nothing has been played yet: the
    # title-odds sim skips it, so add its schedule here.
    _new = _unplayed[_unplayed['season'] == _dm_live].copy()
    _new['date'] = pd.to_datetime(_new['date_game'], format='%a, %b %d, %Y')
    _dm_games = pd.concat([_dm_games, pd.DataFrame({
        'season': _dm_live, 'date': _new['date'],
        'home': _new['home_team_name'].replace(_ALIASES), 'away': _new['visitor_team_name'].replace(_ALIASES),
        'home_pts': np.nan, 'visitor_pts': np.nan,
        'is_neutral': _neutral_flags(_new).to_numpy()})], ignore_index=True)
_dm_cup = games[games.get('is_nba_cup_final', 0) == 1].rename(
    columns={'date_game': 'date', 'home_team_name': 'home', 'visitor_team_name': 'away'})
_dm_cup = _dm_cup[['season', 'date', 'home', 'away', 'home_pts', 'visitor_pts']].copy()
_dm_cup['date'] = pd.to_datetime(_dm_cup['date'])
_ld = _loaded.assign(_d=pd.to_datetime(_loaded['date_game'], format='%a, %b %d, %Y'))
_dm_start = {(d, _ALIASES.get(h, h), _ALIASES.get(a, a)): t
             for d, h, a, t in _ld[['_d', 'home_team_name', 'visitor_team_name', 'game_start_time']].itertuples(index=False)
             if isinstance(t, str)}
_dm_ratings = df[['season', 'date', 'name', 'rating', 'rank', 'rating_o', 'rating_d']].copy()
_dm_ratings['date'] = pd.to_datetime(_dm_ratings['date'])
_dm_ratings['season'] = _dm_ratings['season'].astype(int)
_dm_seasons = sorted(int(s) for s in _dm_games['season'].unique() if s >= 1977)
# Scores as decimals whether or not unplayed games are appended: the matchups cache
# fingerprints each season by its games' CSV text, and an all-played history reads "2,8"
# where one with unplayed rows reads "2.0,8.0", which rebuilt every season once the
# schedule emptied (GRIFFEY after the 2026 World Series).
_dm_games = _dm_games.astype({c: "float64" for c in ("home_pts", "visitor_pts", "overtimes") if c in _dm_games.columns})
_dm_all = daily_matchups.build_cached(
    _dm_seasons, _dm_games, _dm_ratings, lambda s: REGULAR_SEASON_GAMES.get(s, 82), _conf_of, _div_of,
    _sim_rs_end, _dm_cup, _dm_start)
daily_matchups.add_juice(_dm_all, {s for s in _dm_seasons if s != _dm_live})

# ── Rivalries tab (docs/data/rivalries/) ────────────────────────────────────
# Every franchise pair's series, ratings and meetings (rivalries.py); built
# from the canonical names above, before the era display names are added.
import rivalries
print("Writing rivalries/...")
rivalries.build(_dm_all, display_name)
# Era names for display (Bullets, not Wizards, in 1985); 'home'/'away' stay
# canonical so team links resolve. Only written where the two differ.
for _s, _days in _dm_all.items():
    for _day in _days:
        for _g in _day['games']:
            for _side in ('home', 'away'):
                _dn = display_name(_g[_side], _s)
                if _dn != _g[_side]:
                    _g[_side + '_display'] = _dn
os.makedirs('docs/data/daily_matchups', exist_ok=True)
for _s, _days in _dm_all.items():
    with open(f'docs/data/daily_matchups/{_s}.json', 'w') as f:
        json.dump({'season': _s, 'days': _days}, f, separators=(',', ':'))
with open('docs/data/daily_matchups/index.json', 'w') as f:
    json.dump({'seasons': sorted(_dm_all, reverse=True), 'live_season': _dm_live}, f, separators=(',', ':'))

print(f"Done. {len(teams_index)} teams, {len(standings_data['teams'])} in current standings.")
print(f"Wrote {len(all_seasons)} season files. Standings date: {latest_date}")

# Hygiene: flag any rated team missing from TEAM_CONFERENCE. Without this,
# expansion teams (or future renames) silently fall through to 'Other' and
# disappear from the conference filter pillbox.
_unknown = sorted({t for t in df['name'].unique() if t not in TEAM_CONFERENCE})
if _unknown:
    print()
    print('⚠️  WARNING: teams in rated data missing from TEAM_CONFERENCE:')
    for t in _unknown:
        print(f'    - {t!r}')
    print('    These teams will display as "Other" until added.')
    print()
