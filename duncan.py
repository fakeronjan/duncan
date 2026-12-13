# =========================================================
# DUNCAN NBA POWER RATINGS
# =========================================================

from bs4 import BeautifulSoup
import requests
import pandas as pd
import numpy as np

import cup_finals
from datetime import datetime, date

# =========================================================
# CONFIGURATION
# =========================================================

MIN_SEASON = 1977             # First post-merger season (1976-77). Captures Blazers/Bullets/Sonics championship era.

# Season-aware rolling window: window (game-days) = WINDOW_MULTIPLIER * games-per-team-per-season.
# At 1.5, an 82-game NBA season gets a 123-day window (was fixed 100 pre-port).
# Lockout/COVID seasons get proportionally smaller windows automatically.
WINDOW_MULTIPLIER = 1.5

HOME_COURT_ADJUSTMENT = 2.0   # raw-point home advantage, subtracted from home margin pre-transform

# Margin transform: cap at p~92 of NBA margins. Linear (raw-points-as-rating)
# for the bulk of games; clipped above to keep blowouts from dominating.
MARGIN_TRANSFORM = "cap"
MARGIN_CAP = 25

# WLS: weights affect observation influence, not margin magnitude.
WEIGHTING_MODE = "wls"

# Re-process the most recent N ranking_ids (game-days) on every run so late-
# arriving NBA data is absorbed. Without this a mid-day cron caches that
# day's snapshot and never re-ranks it even when more games for the same
# day finish hours later.
RECOMPUTE_TAIL_DAYS = 7

# Regular season game count per season (drives both window sizing and playoff-start
# threshold). NBA is normally 82 games; lockouts/COVID exceptions noted inline.
REGULAR_SEASON_GAMES = {
    **{y: 82 for y in range(1977, 1999)},
    1999: 50,  # lockout
    **{y: 82 for y in range(2000, 2012)},
    2012: 66,  # lockout
    **{y: 82 for y in range(2013, 2020)},
    2020: 72,  # COVID
    2021: 72,  # post-COVID
    **{y: 82 for y in range(2022, 2030)},
}

# Emirates NBA Cup championship games. The NBA does NOT count this game in
# the regular-season W-L record for either participant - both finalists
# play 82 RS games on top of this one. The data still includes the game
# (it's a real on-court signal for ratings) but standings exclude it.
# The final's date comes from ESPN, which labels the game (cup_finals.py, kept in cup_finals.json);
# filled in at the start of each run.
NBA_CUP_FINAL_DATES = set()

# Same-market rebrand consolidation. Maps historical team names to current
# canonical names so a single franchise's history reads as one team across
# rebrands. RELOCATIONS are deliberately kept separate ("move the team =
# lose the history" policy): Baltimore Colts → Indianapolis, Kansas City
# Kings → Sacramento, Seattle SuperSonics → OKC, San Diego Clippers → LA,
# Vancouver Grizzlies → Memphis, etc. all remain distinct from their
# post-move franchises.
#
# Nets note: New York Nets → New Jersey Nets → Brooklyn Nets never left the
# New York metro area, so they're a rebrand, not a relocation (merged
# 2026-10-21; previously kept as three franchises).
#
# Charlotte note: the original Charlotte Hornets (1989-2002) relocated to
# New Orleans in 2002. The modern Charlotte Hornets (2014+) are the
# rebranded Bobcats franchise, which the NBA officially credits with the
# 1989-2002 Hornets history. Our source data already merges those two
# eras under "Charlotte Hornets" (same LA-Rams-style quirk we accepted
# earlier) - we just consolidate Bobcats on top of that.
TEAM_ALIASES = {
    'Washington Bullets':                'Washington Wizards',
    'Charlotte Bobcats':                  'Charlotte Hornets',
    'New Orleans Hornets':                'New Orleans Pelicans',
    'New Orleans/Oklahoma City Hornets':  'New Orleans Pelicans',
    'New York Nets':                      'Brooklyn Nets',
    'New Jersey Nets':                    'Brooklyn Nets',
}

# =========================================================
# SCRAPING
# =========================================================

MONTHS = [
    'october', 'november', 'december', 'january', 'february',
    'march', 'april', 'may', 'june', 'july', 'august', 'september'
]


def scrape_table(url, year):
    """Scrape a single basketball-reference schedule page into a DataFrame."""
    r = requests.get(url)
    if r.status_code == 404:
        return pd.DataFrame()
    if r.status_code == 403 or 'Just a moment' in r.text:
        # Same company/Cloudflare setup as pro-football-reference, which
        # started serving a bot challenge instead of real pages in Aug 2026 -
        # the cron kept running green for weeks before anyone noticed because
        # a blocked request just silently parsed into an empty table. Fail
        # loud instead so a GH Actions failure email catches it immediately.
        raise RuntimeError(
            f"basketball-reference blocked the scraper (status {r.status_code}) "
            f"fetching {url}"
        )

    html = BeautifulSoup(r.text, "lxml")
    columns = [i['data-stat'] for i in html.select('#schedule > thead > tr > th')]
    data = {k: [] for k in columns}

    for row in html.select('#schedule > tbody > tr'):
        for entry in row:
            if 'Playoffs' in entry:
                break
            data[entry['data-stat']].append(entry.get_text())

    df = pd.DataFrame(data)
    df['season'] = year
    return df


def scrape_games(min_season, max_season, existing_df):
    """
    Scrape any seasons not already fully captured in existing_df.
    Returns a combined DataFrame of all games (old + new), saved to loaded_nba_games.csv.
    """
    max_season_completed = max(existing_df['season']) - 1  # latest season may be partial
    min_season_completed = min(existing_df['season'])

    print(f"Already have complete data for seasons {min_season_completed}–{max_season_completed}")
    print(f"Checking for new data through season {max_season}")

    new_frames = []
    for year in range(min_season, max_season + 1):
        if min_season_completed <= year <= max_season_completed:
            continue
        for month in MONTHS:
            url = f'https://www.basketball-reference.com/leagues/NBA_{year}_games-{month}.html'
            df = scrape_table(url, year)
            new_frames.append(df)
        print(f"{year} - scraped!")

    combined = pd.concat([existing_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    combined.sort_values('season', inplace=True)
    # Dedup by game-identity (date + teams), preferring the row with a
    # completed-game score over the scheduled-placeholder row. Each cron run
    # re-scrapes the in-progress season; basketball-reference returns a
    # placeholder row (NaN pts) for upcoming games and the same row gets
    # filled in when the game completes. The plain drop_duplicates(keep=first)
    # didn't catch this because the placeholder and completed rows DIFFER on
    # pts / attendance / box_score_text. Without this guard the title-odds
    # walker double-counts wins (saw 2-0 Finals read as 4-0 sweep, 2026-06-06).
    combined['_sort_pts'] = pd.to_numeric(combined['home_pts'], errors='coerce')
    combined = combined.sort_values('_sort_pts', na_position='first', kind='mergesort')
    combined = combined.drop_duplicates(
        subset=['date_game', 'home_team_name', 'visitor_team_name'], keep='last'
    ).drop(columns='_sort_pts')
    # Full key, stable: sorting by season alone with the default (unstable)
    # sort reshuffled every season's rows each run, rewriting the whole file
    # daily (2026-10-15).
    combined['_d'] = pd.to_datetime(combined['date_game'], format='%a, %b %d, %Y', errors='coerce')
    combined = combined.sort_values(['season', '_d', 'home_team_name', 'visitor_team_name'],
                                    kind='stable').drop(columns='_d').reset_index(drop=True)
    combined.to_csv('loaded_nba_games.csv', index=False)
    return combined


# =========================================================
# GAME DATA PREPARATION
# =========================================================

# Neutral sites, matched against basketball-reference's game remarks ("at
# London, England") and arena names: games abroad, Las Vegas (the Jazz's
# 1984-85 games there, the NBA Cup knockouts) and other out-of-market one-offs.
# In-market secondary homes (Celtics in Hartford, Clippers in Anaheim, Sonics
# in Tacoma, Spurs in Austin) stay home games.
NEUTRAL_SITES = ('London', 'Mexico City', 'Paris', 'Tokyo', 'Saitama', 'Yokohama',
                 'The O2 Arena', 'AccorHotels Arena', 'Uber Arena', 'Las Vegas',
                 'T-Mobile Arena', 'Charlotte, NC', 'St. Louis, MO', 'Freedom Hall')
NEUTRAL_SITE_TEAMS = {('at New Orleans, LA', 'Atlanta Hawks'),
                      ('Louisiana Superdome', 'Washington Bullets'),
                      ('Market Square Arena', 'San Diego Clippers')}
BUBBLE_START = pd.Timestamp('2020-07-30')   # 2020 restart in Orlando


def neutral_flags(raw_df):
    """1 for a neutral-site game. raw_df: loaded_nba_games.csv rows."""
    site = (raw_df.get('game_remarks', pd.Series('', index=raw_df.index)).fillna('').astype(str) + ' | ' +
            raw_df.get('arena_name', pd.Series('', index=raw_df.index)).fillna('').astype(str))
    neu = site.apply(lambda x: any(k in x for k in NEUTRAL_SITES))
    for key, team in NEUTRAL_SITE_TEAMS:
        neu |= site.str.contains(key, regex=False) & (raw_df['home_team_name'] == team)
    date = pd.to_datetime(raw_df['date_game'], format='%a, %b %d, %Y')
    neu |= (raw_df['season'] == 2020) & (date >= BUBBLE_START)
    if 'neutral_site' in raw_df:   # an NBA Cup final added from ESPN (add_cup_finals), with ESPN's flag
        neu |= raw_df['neutral_site'].astype('boolean').fillna(False).astype(bool)
    return neu.astype(int)


def add_cup_finals(raw_df, cups):
    """NBA Cup finals basketball-reference doesn't list yet (it adds each some time after the game): ESPN's
    (cup_finals.py), as a game row in the scrape's format at ESPN's site and neutral flag. Not added once
    the scrape has the game."""
    dates = pd.to_datetime(raw_df['date_game'], format='%a, %b %d, %Y')
    rows = []
    for y, g in cups.items():
        if not g:
            continue
        season = int(y) + 1   # seasons are the Finals' year
        here = raw_df['season'] == season
        known = set(raw_df.loc[here, 'home_team_name']) | set(raw_df.loc[here, 'visitor_team_name'])
        h, a = cup_finals.canon(g['home'], known), cup_finals.canon(g['away'], known)
        d = pd.Timestamp(g['date'])
        if ((dates == d) & raw_df['home_team_name'].isin([h, a]) & raw_df['visitor_team_name'].isin([h, a])).any():
            continue
        rows.append({'date_game': d.strftime('%a, %b ') + str(d.day) + d.strftime(', %Y'), 'visitor_team_name': a,
                     'visitor_pts': g['away_pts'], 'home_team_name': h, 'home_pts': g['home_pts'], 'game_remarks': 'NBA Cup',
                     'season': season, 'arena_name': g.get('venue', ''), 'neutral_site': bool(g.get('neutral', True))})
        print(f"  NBA Cup final {g['date']} added from ESPN ({a} at {h}, {g.get('venue', '')})")
    return pd.concat([raw_df, pd.DataFrame(rows)], ignore_index=True) if rows else raw_df


def prepare_game_data(raw_df):
    """
    Clean and enrich the raw games DataFrame with margins, win flags,
    adjusted scores, date IDs, and result strings.
    """
    df = raw_df[['season', 'date_game', 'visitor_team_name', 'visitor_pts', 'home_team_name', 'home_pts']].copy()
    df['is_neutral'] = neutral_flags(raw_df)

    df['visitor_pts'] = pd.to_numeric(df['visitor_pts'])
    df['home_pts'] = pd.to_numeric(df['home_pts'])

    # Apply same-market rebrand consolidation before any team-keyed work
    # (margins, result strings, downstream merges). Old names show up
    # rendered as the franchise's current name everywhere internally;
    # generate_data.py re-applies an era-appropriate display label per row.
    df['visitor_team_name'] = df['visitor_team_name'].replace(TEAM_ALIASES)
    df['home_team_name']    = df['home_team_name'].replace(TEAM_ALIASES)

    # Margin of victory (raw points). HCA and the margin transform are
    # applied inside the solver, not here, so downstream consumers see
    # the unmodified game record.
    df['visitor_margin'] = df['visitor_pts'] - df['home_pts']
    df['home_margin'] = -df['visitor_margin']

    # Win flags
    df['visitor_win'] = np.where(df['visitor_margin'] > 0, 1, 0)
    df['home_win'] = 1 - df['visitor_win']

    # Drop incomplete rows before date parsing
    df = df.dropna()

    # Date parsing and sorting
    df['date_game'] = pd.to_datetime(df['date_game'], format='%a, %b %d, %Y')
    # Teams break same-day ties (stable): date alone left same-day order, and
    # so unique_game_id, different every run (2026-10-15).
    df.sort_values(['date_game', 'home_team_name', 'visitor_team_name'], kind='stable', inplace=True)
    df.drop_duplicates(keep="first", inplace=True)

    # Date and game IDs
    df['grouped_date_id'] = df.groupby(['date_game']).ngroup() + 1
    df['unique_game_id'] = df.groupby(df.columns.tolist(), sort=False).ngroup() + 1

    # Result strings
    df['home_pts'] = df['home_pts'].astype(int)
    df['visitor_pts'] = df['visitor_pts'].astype(int)
    df['home_wl'] = np.where(df['home_win'] == 1, "W", "L")
    df['visitor_wl'] = np.where(df['visitor_win'] == 1, "W", "L")
    df['home_result'] = (
        df['home_wl'] + " " + df['home_pts'].map(str) + "-" + df['visitor_pts'].map(str)
        + " vs. " + df['visitor_team_name']
    )
    df['visitor_result'] = (
        df['visitor_wl'] + " " + df['visitor_pts'].map(str) + "-" + df['home_pts'].map(str)
        + " @ " + df['home_team_name']
    )

    # Flag NBA Cup championship games (excluded from regular-season W-L counts).
    df['is_nba_cup_final'] = df['date_game'].astype(str).isin(NBA_CUP_FINAL_DATES).astype(int)

    df.to_csv('all_nba_games.csv', index=False)
    print("CSV of NBA games is ready!")
    return df


# =========================================================
# FAKERONJAN WLS RATINGS - homebrew weighted least squares solver
# =========================================================

def _apply_margin_transform(margin, transform, cap):
    """Sign-preserving transform applied to (raw_margin - hca)."""
    m = np.asarray(margin, dtype=float)
    if transform == "raw":
        return m
    if transform == "sqrt":
        return np.sign(m) * np.sqrt(np.abs(m))
    if transform == "cap":
        return np.clip(m, -cap, cap)
    if transform == "log":
        return np.sign(m) * np.log1p(np.abs(m))
    if transform == "tanh":
        return cap * np.tanh(m / cap)
    raise ValueError(f"Unknown MARGIN_TRANSFORM: {transform}")


def _neutral_mask(df):
    if 'is_neutral' not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df['is_neutral'].fillna(0).to_numpy().astype(bool)


# Mock games (2026-12, the fleet's shortened-season damping): every team-rating solve adds
# RIDGE_LAM mock games per team against an average opponent at a 0 margin, so a team keeps about
# E / (E + RIDGE_LAM) of its rating, E = its recency-weighted games in the window. RIDGE_LAM is 20% of a
# median team's full regular season of evidence in this window (E_full = 32.01 weighted games): a full season
# barely moves, a short one (or the first weeks of a season) is pulled toward average in proportion.
RIDGE_LAM = 6.402


def _with_mock_games(X, y, w, n_cols):
    """Append RIDGE_LAM-weighted rows pulling the first n_cols columns (team ratings) toward 0."""
    R = np.zeros((n_cols, X.shape[1]))
    R[np.arange(n_cols), np.arange(n_cols)] = 1.0
    return np.vstack([X, R]), np.concatenate([y, np.zeros(n_cols)]), np.concatenate([w, np.full(n_cols, RIDGE_LAM)])


def _solve_wls_od(window_df, hca, weighting_mode, hca_off_share=0.5):
    """
    Solve for team OFFENSIVE + DEFENSIVE WLS ratings.

    Each game contributes 2 rows:
      home_O - visitor_D = home_pts - mu - hca * off_share
      visitor_O - home_D = visitor_pts - mu + hca * def_share

    Where mu = league mean points / team / game across the window, so O and D
    are centered on zero. hca_off_share allocates the home-court advantage
    between offense (h_off) and defense (h_def). 0.5 = 50/50 split.

    Parameter vector layout: [O_1..O_n, D_1..D_n]. Two zero-sum constraint
    rows pin both vectors. A team's net contribution to point margin is
    rating_team = O_team + D_team; the home-vs-visitor margin then satisfies
    margin = (home_rating - visitor_rating) + HCA, matching the single-rating
    solver's interpretation.

    No half-equation cap on first pass (the single-rating solver's MARGIN_CAP
    operates on net margin, which has no clean per-side analog). The
    calibration step downstream re-anchors O + D = Rating exactly, so the
    main-rating MARGIN_CAP effectively carries through.
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    home_pts    = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    weights     = window_df["date_weight"].to_numpy(dtype=float)
    home_names    = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    hca_g = np.where(_neutral_mask(window_df), 0.0, hca)   # neutral site: no home edge

    mu = (home_pts.sum() + visitor_pts.sum()) / (2 * n_games)
    h_off_share = float(hca_off_share)
    h_def_share = 1.0 - h_off_share

    # 2 rows per game + 2 zero-sum constraint rows
    X = np.zeros((2 * n_games + 2, 2 * n_teams))
    y = np.zeros(2 * n_games + 2)
    w = np.zeros(2 * n_games + 2)

    for i in range(n_games):
        h_idx = team_idx[home_names[i]]
        v_idx = team_idx[visitor_names[i]]
        # home_O - visitor_D = home_pts - mu - hca*h_off_share
        X[2*i,     h_idx]            = 1.0
        X[2*i,     n_teams + v_idx]  = -1.0
        y_home = home_pts[i] - mu - hca_g[i] * h_off_share
        # visitor_O - home_D = visitor_pts - mu + hca*h_def_share
        X[2*i + 1, v_idx]            = 1.0
        X[2*i + 1, n_teams + h_idx]  = -1.0
        y_vis  = visitor_pts[i] - mu + hca_g[i] * h_def_share

        if weighting_mode == "wls":
            y[2*i]     = y_home
            y[2*i + 1] = y_vis
            w[2*i]     = weights[i]
            w[2*i + 1] = weights[i]
        elif weighting_mode == "margin_scale":
            y[2*i]     = y_home * weights[i]
            y[2*i + 1] = y_vis  * weights[i]
            w[2*i]     = 1.0
            w[2*i + 1] = 1.0
        else:
            raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # Zero-sum on O
    X[-2, :n_teams] = 1.0
    y[-2] = 0.0
    w[-2] = 1.0e8
    # Zero-sum on D
    X[-1, n_teams:] = 1.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, 2 * n_teams)

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    sol, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({
        "name":     teams,
        "rating_o": sol[:n_teams],
        "rating_d": sol[n_teams:],
    })
    return out


def _solve_wls(window_df, hca, weighting_mode, margin_transform, margin_cap):
    """
    Solve for team fakeronjan WLS ratings on a single rolling window.

    Builds X (n_games × n_teams) with +1 for home, -1 for visitor, y from
    the transformed HCA-adjusted home margin, and W from the recency
    weights. Solves min sum_i w_i * (X_i r - y_i)^2 with a zero-sum
    constraint enforced as an extra high-weight row.

    WLS via row-scaling: multiplying both X and y by sqrt(w_i) turns the
    weighted problem into an ordinary lstsq.
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    X = np.zeros((n_games + 1, n_teams))
    y = np.zeros(n_games + 1)
    w = np.zeros(n_games + 1)

    home_pts = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    weights = window_df["date_weight"].to_numpy(dtype=float)
    home_names = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    raw_margin = home_pts - visitor_pts - np.where(_neutral_mask(window_df), 0.0, hca)
    transformed = _apply_margin_transform(raw_margin, margin_transform, margin_cap)

    for i in range(n_games):
        X[i, team_idx[home_names[i]]] = 1.0
        X[i, team_idx[visitor_names[i]]] = -1.0

    if weighting_mode == "wls":
        y[:n_games] = transformed
        w[:n_games] = weights
    elif weighting_mode == "margin_scale":
        y[:n_games] = transformed * weights
        w[:n_games] = 1.0
    else:
        raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # Zero-sum constraint via high-weight extra row.
    X[-1, :] = 1.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, n_teams)

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    r, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({"name": teams, "rating": r})
    out["rank"] = out["rating"].rank(ascending=False, method="min").astype(int)
    return out


def _window_for_season(season):
    """Fixed rolling window across all seasons (82 * WINDOW_MULTIPLIER).

    Why fixed not variable: short seasons (1999/2012 lockouts, 2020 bubble, 2021
    COVID) used to get a proportionally shrunk window, which inflated tiny-sample
    ratings for whoever ran hot in those years. A constant 123-game-day window
    pulls extra lookback from the prior season for short years and keeps full
    seasons unchanged.
    """
    return int(round(82 * WINDOW_MULTIPLIER))


# Smallest window across any season - floor for the loop's starting ranking_id.
# Using the max here would silently drop any season whose total game-days are
# shorter than the modern window (would bite the 1999 / 2012 lockouts if
# WINDOW_MULTIPLIER ever moved up). Each ranking_id is then gated by its OWN
# season's window_size inside the loop.
_MIN_WINDOW = min(_window_for_season(s) for s in REGULAR_SEASON_GAMES)


def compute_ratings(master_df, existing_ratings_df):
    """
    Compute daily fakeronjan WLS power ratings using a season-aware rolling window
    (WINDOW_MULTIPLIER × games-per-team-this-season). Skips dates already
    present in existing_ratings_df. Re-processes the most recent
    RECOMPUTE_TAIL_DAYS ranking_ids each run to absorb late-arriving data.
    """
    max_date_id = max(master_df['grouped_date_id'])
    min_date_id = _MIN_WINDOW
    all_ids = sorted(existing_ratings_df['ranking_id'].unique())
    if len(all_ids) > RECOMPUTE_TAIL_DAYS:
        tail_threshold = all_ids[-RECOMPUTE_TAIL_DAYS]
        n_dropped = int((existing_ratings_df['ranking_id'] >= tail_threshold).sum())
        existing_ratings_df = existing_ratings_df[existing_ratings_df['ranking_id'] < tail_threshold].copy()
        print(f"  Re-processing tail {RECOMPUTE_TAIL_DAYS} game-days "
              f"({n_dropped:,} rows dropped from ratings cache for late-arriving-data refresh)")
    max_ranked = int(max(existing_ratings_df['ranking_id'])) if len(existing_ratings_df) else -1
    min_ranked = int(min(existing_ratings_df['ranking_id'])) if len(existing_ratings_df) else -1

    print("Running DUNCAN ratings for new data...")
    new_frames = []

    # Determine each ranking_id's season once up front so window sizing is fast.
    rid_to_season = (
        master_df.sort_values('grouped_date_id')
                 .drop_duplicates('grouped_date_id', keep='last')
                 .set_index('grouped_date_id')['season']
                 .to_dict()
    )

    for i in range(min_date_id, max_date_id + 1):
        if min_ranked <= i <= max_ranked:
            continue

        season_for_window = rid_to_season.get(i)
        if season_for_window is None:
            prior_ids = [k for k in rid_to_season if k < i]
            season_for_window = rid_to_season[max(prior_ids)] if prior_ids else MIN_SEASON
        window_size = _window_for_season(season_for_window)

        # Don't publish until this season's window can be filled. Each season's
        # window is sized to its game count, so the earliest publishable game-day
        # is the one where the lookback reaches a full window of games.
        if i < window_size:
            continue

        window = master_df[
            (master_df['grouped_date_id'] >= i - (window_size - 1)) &
            (master_df['grouped_date_id'] <= i)
        ].copy()

        window['date_weight'] = (window['grouped_date_id'] - i + window_size) / window_size

        current_date = window['date_game'].max()
        season = window['season'].max()
        print(current_date)

        ranked = _solve_wls(
            window,
            hca=HOME_COURT_ADJUSTMENT,
            weighting_mode=WEIGHTING_MODE,
            margin_transform=MARGIN_TRANSFORM,
            margin_cap=MARGIN_CAP,
        )
        ranked_od = _solve_wls_od(
            window,
            hca=HOME_COURT_ADJUSTMENT,
            weighting_mode=WEIGHTING_MODE,
        )
        ranked = ranked.merge(ranked_od, on='name', how='left')
        # Calibrate so O + D = Rating exactly. Shift each team's (O_raw, D_raw)
        # by the same per-team delta. Shape of the split (O - D, the offensive
        # vs defensive lean) is preserved; only the absolute level is anchored
        # to the main rating. This means the single-rating solver's MARGIN_CAP
        # - which handles garbage-time blowouts in the main fit - carries
        # through to O/D too, without needing a separate half-equation cap.
        #
        # delta = (Rating - O_raw - D_raw) / 2  per team
        # O = O_raw + delta;  D = D_raw + delta
        # => O + D = O_raw + D_raw + 2*delta = Rating
        # => O - D = O_raw - D_raw (split preserved)
        # Zero-sum stays intact because sum(delta) = 0 (all three vectors
        # are zero-sum across the league).
        delta = (ranked['rating'] - ranked['rating_o'] - ranked['rating_d']) / 2.0
        ranked['rating_o'] = ranked['rating_o'] + delta
        ranked['rating_d'] = ranked['rating_d'] + delta
        ranked['rank_o'] = ranked['rating_o'].rank(ascending=False, method='min').astype(int)
        ranked['rank_d'] = ranked['rating_d'].rank(ascending=False, method='min').astype(int)
        ranked['ranking_date'] = current_date
        ranked['ranking_id'] = i
        ranked['season'] = season
        new_frames.append(ranked)

    ratings_df = pd.concat([existing_ratings_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    ratings_df.sort_values(['ranking_id', 'name'], inplace=True)
    ratings_df.drop_duplicates(keep="first", inplace=True)
    ratings_df['ranking_date'] = pd.to_datetime(ratings_df['ranking_date']).dt.date

    ratings_df.to_csv('duncan_ratings.csv', index=False)
    print("CSV of power rankings is ready!")
    return ratings_df


# =========================================================
# STANDINGS
# =========================================================

def _make_pivot(df, value_col, index_col, new_value_name, aggfunc=np.sum):
    """Helper: pivot, fillna, reset index, and standardize column names."""
    pivot = pd.pivot_table(df, values=value_col, index=[index_col], aggfunc=aggfunc)
    return (
        pivot.fillna(0)
             .reset_index()
             .rename(columns={value_col: new_value_name, index_col: 'name'})
    )


def compute_standings(master_df, existing_standings_df):
    """
    Compute cumulative season standings for each day in master_df.
    Skips dates already present in existing_standings_df.
    """
    # NBA Cup championship games don't count in regular-season W-L by NBA rule -
    # exclude them from the games counted for standings (still in the rating data).
    cols_needed = ['season', 'date_game', 'grouped_date_id', 'visitor_team_name', 'visitor_win', 'home_team_name', 'home_win']
    if 'is_nba_cup_final' in master_df.columns:
        game_df = master_df[master_df['is_nba_cup_final'] != 1][cols_needed]
    else:
        game_df = master_df[cols_needed]
    max_date_id = max(master_df['grouped_date_id'])
    # Standings are cumulative - no window to fill, so we start from the first game-day.
    min_date_id = int(master_df['grouped_date_id'].min())
    if len(existing_standings_df) > 0 and 'ranking_id' in existing_standings_df.columns:
        all_ids = sorted(existing_standings_df['ranking_id'].unique())
        if len(all_ids) > RECOMPUTE_TAIL_DAYS:
            tail_threshold = all_ids[-RECOMPUTE_TAIL_DAYS]
            n_dropped = int((existing_standings_df['ranking_id'] >= tail_threshold).sum())
            existing_standings_df = existing_standings_df[existing_standings_df['ranking_id'] < tail_threshold].copy()
            print(f"  Re-processing tail {RECOMPUTE_TAIL_DAYS} game-days "
                  f"({n_dropped:,} rows dropped from standings cache for late-arriving-data refresh)")
        max_ranked = int(max(existing_standings_df['ranking_id'])) if len(existing_standings_df) else -1
        min_ranked = int(min(existing_standings_df['ranking_id'])) if len(existing_standings_df) else -1
    else:
        max_ranked = -1
        min_ranked = -1

    print("Producing standings...")
    new_frames = []

    for i in range(min_date_id, max_date_id + 1):
        if min_ranked <= i <= max_ranked:
            continue

        season_slice = game_df[game_df['grouped_date_id'] <= i]
        season = season_slice['season'].max()
        season_slice = season_slice[season_slice['season'] == season]
        ranking_date = season_slice['date_game'].max()
        print(ranking_date)

        vw = _make_pivot(season_slice, 'visitor_win', 'visitor_team_name', 'visitor_wins')
        vg = _make_pivot(season_slice, 'visitor_win', 'visitor_team_name', 'visitor_games', aggfunc='count')
        hw = _make_pivot(season_slice, 'home_win',    'home_team_name',    'home_wins')
        hg = _make_pivot(season_slice, 'home_win',    'home_team_name',    'home_games',    aggfunc='count')

        merged = (
            vw.merge(vg, on='name', how='outer')
              .merge(hw, on='name', how='outer')
              .merge(hg, on='name', how='outer')
              .fillna(0)
        )

        merged['wins']   = (merged['visitor_wins'] + merged['home_wins']).astype(int)
        merged['losses'] = (merged['visitor_games'] + merged['home_games'] - merged['wins']).astype(int)
        merged['record'] = merged['wins'].map(str) + "-" + merged['losses'].map(str)
        merged = merged[['name', 'wins', 'losses', 'record']]

        merged['ranking_id']   = i
        merged['ranking_date'] = ranking_date
        merged['season']       = season
        new_frames.append(merged)

    standings_df = pd.concat([existing_standings_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    standings_df.sort_values(['ranking_id', 'name'], inplace=True)
    standings_df.drop_duplicates(keep="first", inplace=True)
    standings_df['ranking_date'] = pd.to_datetime(standings_df['ranking_date']).dt.date

    standings_df.to_csv('daily_standings.csv', index=False)
    print("CSV of standings is ready!")
    return standings_df


# =========================================================
# FINAL ASSEMBLY
# =========================================================

def _get_regular_season_end_date(master_df, season):
    """
    Estimate the last date of the regular season for a given season.

    Approach: for each team that reached the season's RS game threshold, find
    the date of their threshold-th game. Most teams' threshold-th game lands on
    the actual league-wide last RS day; outliers (teams that played < threshold
    RS games due to cancellations) have their threshold-th game in playoffs.

    Take the modal date and then return the max date within +/- 2 days of it.
    This handles:
      - 2013 Boston-Indiana (Boston Marathon cancellation): 2 teams' game 82
        landed on R1G1, mode is the real RS-end date.
      - 2020 bubble: 1 outlier whose game 72 was a playoff game; mode + window
        correctly anchors to Aug 14.
      - Normal seasons: window encompasses all real RS-end dates spread over
        ~1-3 days near the cluster.
    """
    threshold = REGULAR_SEASON_GAMES.get(int(season), 82)
    season_games = master_df[master_df['season'] == season].copy()

    home = season_games[['date_game', 'home_team_name']].rename(columns={'home_team_name': 'team'})
    away = season_games[['date_game', 'visitor_team_name']].rename(columns={'visitor_team_name': 'team'})
    all_games = pd.concat([home, away]).sort_values('date_game')
    all_games['team_game_num'] = all_games.groupby('team').cumcount() + 1

    totals = all_games.groupby('team')['team_game_num'].max()
    reached = totals[totals >= threshold].index
    if not len(reached):
        return None

    thresh_dates = (
        all_games[(all_games['team_game_num'] == threshold) & (all_games['team'].isin(reached))]
        .groupby('team')['date_game']
        .first()
    )
    mode_date = thresh_dates.mode().iloc[0]
    delta = pd.Timedelta(days=2)
    in_window = thresh_dates[(thresh_dates >= mode_date - delta) & (thresh_dates <= mode_date + delta)]
    return in_window.max()


def assemble_final(master_df, ratings_df, standings_df):
    """Merge ratings and standings, add flags and last-game context."""
    print("Final step - merging DUNCAN ratings and standings...")

    final_df = pd.merge(ratings_df, standings_df, how='left', on=['ranking_id', 'name'])
    final_df.rename(columns={'ranking_date_x': 'date', 'season_x': 'season'}, inplace=True)
    final_df['season'] = final_df['season'].astype(int)
    final_df['record'] = final_df['record'].fillna("0-0")

    # Flag the most recent date overall
    latest_date_id = final_df['ranking_id'].max()
    final_df['current_date'] = (final_df['ranking_id'] == latest_date_id).astype(int)

    final_df['name_season'] = final_df['name'] + " - " + final_df['season'].map(str)

    # -------------------------------------------------------------------------
    # season_flag: 0 = regular season, 1 = last day of regular season,
    #              2 = last day of postseason
    # -------------------------------------------------------------------------
    final_df['season_flag'] = 0

    # Detect NBA Finals champion + runner-up via bracket walk over post-RS
    # games. For each playoff matchup (a sorted team pair), the H2H winner
    # is the team with more wins; in-progress matchups (tied H2H) are
    # skipped. A team is "still in" if their LATEST matchup was a win
    # (handles 8-seed play-in arc: lost 7-vs-8 then won Game 3 -> still in).
    # When exactly one team is still in, they're the champion, and their
    # latest opponent is the runner-up. No date cushion - the structure of
    # the bracket distinguishes CF clinch (2 teams still in) from Finals
    # clinch (1 team still in).
    def detect_finals_champion(season_games, rs_end_date):
        if rs_end_date is None:
            return None, None
        pg = season_games[pd.to_datetime(season_games['date_game']) > pd.Timestamp(rs_end_date)].copy()
        if pg.empty:
            return None, None
        pg['date_game'] = pd.to_datetime(pg['date_game'])
        pg['_matchup'] = pg.apply(
            lambda r: tuple(sorted([r['home_team_name'], r['visitor_team_name']])),
            axis=1
        )
        # Split each matchup's games into consecutive series (gap > 10 days
        # = a new series). Handles formats where the same pair could play
        # in two separate stages (e.g. NBA 2020 bubble had no such mix, but
        # NHL 2020 bubble had round-robin + playoff series for same pairs;
        # the rule is harmless for normal seasons where every pair plays
        # exactly one series).
        team_history = {}  # team -> list of (last_game_date, won, opponent)
        for matchup, mg in pg.groupby('_matchup'):
            a, b = matchup
            mg_sorted = mg.sort_values('date_game').reset_index(drop=True)
            current_idx = [0]
            for i in range(1, len(mg_sorted)):
                gap = (mg_sorted.loc[i, 'date_game'] - mg_sorted.loc[i-1, 'date_game']).days
                if gap > 10:
                    # Close out the current series
                    series_df = mg_sorted.iloc[current_idx]
                    _process_series(series_df, a, b, team_history)
                    current_idx = [i]
                else:
                    current_idx.append(i)
            series_df = mg_sorted.iloc[current_idx]
            _process_series(series_df, a, b, team_history)
        still_in = []
        for team, hist in team_history.items():
            hist.sort(key=lambda x: x[0])
            if hist[-1][1]:
                still_in.append((team, hist))
        if len(still_in) != 1:
            return None, None
        champion, hist = still_in[0]
        _, _, runner_up = hist[-1]
        return champion, runner_up

    # Best-of-7 clinch threshold. Any team that has reached 4 H2H wins in
    # a playoff matchup has won the series; until then the matchup is in
    # progress and the bracket walk must skip it (otherwise a 1-0 Finals
    # G1 looks "decided" and the latest game's winner gets crowned).
    _SERIES_CLINCH_WINS = 4

    def _process_series(series_df, a, b, team_history):
        a_wins = (((series_df['home_team_name'] == a) & (series_df['home_win'] == 1)) |
                  ((series_df['visitor_team_name'] == a) & (series_df['home_win'] == 0))).sum()
        b_wins = len(series_df) - a_wins
        if a_wins >= _SERIES_CLINCH_WINS and a_wins > b_wins:
            winner, loser = a, b
        elif b_wins >= _SERIES_CLINCH_WINS and b_wins > a_wins:
            winner, loser = b, a
        else:
            return
        last_date = series_df['date_game'].max()
        team_history.setdefault(winner, []).append((last_date, True, loser))
        team_history.setdefault(loser, []).append((last_date, False, winner))

    _finals_results = {}  # season -> (champion, runner_up)
    for season in final_df['season'].unique():
        season_games = master_df[master_df['season'] == season]
        if season_games.empty:
            continue
        rs_end = _get_regular_season_end_date(master_df, season)
        champ, ru = detect_finals_champion(season_games, rs_end)
        if champ is not None:
            _finals_results[season] = (champ, ru)

    def season_is_fully_complete(season):
        return season in _finals_results

    # Regular season is "done" once any team has played the threshold count.
    # (MIN would break for 2020 bubble - some teams didn't qualify for full schedule.)
    regular_season_complete = set()
    for season in final_df['season'].unique():
        sg = master_df[master_df['season'] == season]
        if sg.empty:
            continue
        home = sg[['home_team_name']].rename(columns={'home_team_name': 'team'})
        away = sg[['visitor_team_name']].rename(columns={'visitor_team_name': 'team'})
        all_g = pd.concat([home, away])
        threshold = REGULAR_SEASON_GAMES.get(int(season), 82)
        if all_g.groupby('team').size().max() >= threshold:
            regular_season_complete.add(season)

    # Last day of postseason - only for seasons where Finals are fully done
    season_max_id = final_df.groupby('season')['ranking_id'].transform('max')
    is_completed = final_df['season'].apply(season_is_fully_complete)
    final_df['season_flag'] = np.where(
        (final_df['ranking_id'] == season_max_id) & is_completed,
        2,
        0
    )

    # Last day of regular season - only for seasons where regular season has actually ended
    for season in final_df['season'].unique():
        if season not in regular_season_complete:
            continue
        rs_end_date = _get_regular_season_end_date(master_df, season)
        if rs_end_date is None:
            continue
        rs_end_str = str(rs_end_date.date()) if hasattr(rs_end_date, 'date') else str(rs_end_date)
        match = final_df[(final_df['season'] == season) & (final_df['date'].astype(str) == rs_end_str)]
        if match.empty:
            continue
        rs_end_ranking_id = match['ranking_id'].max()
        final_df['season_flag'] = np.where(
            (final_df['season'] == season) &
            (final_df['ranking_id'] == rs_end_ranking_id) &
            (final_df['season_flag'] != 2),
            1,
            final_df['season_flag']
        )

    # -------------------------------------------------------------------------
    # Champion & runner-up: assign from the _finals_results dict computed
    # earlier alongside season_is_fully_complete (same event-based detection).
    # -------------------------------------------------------------------------
    final_df['champ'] = 0
    final_df['runnerup'] = 0
    for season, (champion, runner_up) in _finals_results.items():
        champ_season = f"{champion} - {season}"
        runnerup_season = f"{runner_up} - {season}"
        final_df['champ'] = np.where(final_df['name_season'] == champ_season, 1, final_df['champ'])
        final_df['runnerup'] = np.where(final_df['name_season'] == runnerup_season, 1, final_df['runnerup'])

    # Combined status column: 0 = neither, 1 = runner-up, 2 = champion
    final_df['finals_status'] = final_df['runnerup'] + 2 * final_df['champ']

    # -------------------------------------------------------------------------
    # NBA Cup champion & runner-up (since 2023-24)
    # -------------------------------------------------------------------------
    final_df['cup_champ']    = 0
    final_df['cup_runnerup'] = 0

    if 'is_nba_cup_final' in master_df.columns:
        cup_games = master_df[master_df["is_nba_cup_final"] == 1]
        for _, game in cup_games.iterrows():
            if game['home_win'] == 1:
                champion, runner_up = game['home_team_name'], game['visitor_team_name']
            else:
                champion, runner_up = game['visitor_team_name'], game['home_team_name']
            champ_ns    = f"{champion} - {game['season']}"
            runnerup_ns = f"{runner_up} - {game['season']}"
            final_df['cup_champ']    = np.where(final_df['name_season'] == champ_ns,    1, final_df['cup_champ'])
            final_df['cup_runnerup'] = np.where(final_df['name_season'] == runnerup_ns, 1, final_df['cup_runnerup'])

    # 0 = neither, 1 = cup runner-up, 2 = cup champion
    final_df['cup_status'] = final_df['cup_runnerup'] + 2 * final_df['cup_champ']

    # -------------------------------------------------------------------------
    # Last game result
    # -------------------------------------------------------------------------
    final_df['date_str'] = final_df['date'].astype(str)

    # is_nba_cup_final rides along so the frontend can tag the NBA Cup final
    # "Cup Final" in the Last Game column - the game shows as a played result
    # even though it never counted in the W-L record.
    lastgameh = (
        master_df[['date_game', 'home_team_name', 'home_result', 'visitor_team_name', 'is_nba_cup_final']]
        .rename(columns={'home_team_name': 'name', 'date_game': 'date_str', 'is_nba_cup_final': 'h_cup'})
        .assign(date_str=lambda d: d['date_str'].astype(str))
    )
    lastgamev = (
        master_df[['date_game', 'visitor_team_name', 'visitor_result', 'home_team_name', 'is_nba_cup_final']]
        .rename(columns={'visitor_team_name': 'name', 'date_game': 'date_str', 'is_nba_cup_final': 'v_cup'})
        .assign(date_str=lambda d: d['date_str'].astype(str))
    )

    final_df = final_df.merge(lastgameh, how='left', on=['date_str', 'name'])
    final_df = final_df.merge(lastgamev, how='left', on=['date_str', 'name'])

    for col in ['home_result', 'visitor_result', 'home_team_name', 'visitor_team_name']:
        final_df[col] = final_df[col].fillna("")

    final_df['last_game_result'] = (final_df['home_result'] + final_df['visitor_result'])
    final_df['opponent'] = final_df['home_team_name'] + final_df['visitor_team_name']
    # 1 iff the displayed Last Game is the NBA Cup final (one side matches per day).
    final_df['last_game_is_cup'] = (
        final_df['h_cup'].fillna(0) + final_df['v_cup'].fillna(0)
    ).clip(upper=1).astype(int)

    final_df = final_df[[
        'ranking_id', 'date', 'season', 'name', 'rating', 'rank',
        'rating_o', 'rank_o', 'rating_d', 'rank_d',
        'record', 'current_date', 'season_flag', 'name_season',
        'champ', 'runnerup', 'finals_status',
        'cup_champ', 'cup_runnerup', 'cup_status',
        'last_game_result', 'last_game_is_cup', 'opponent'
    ]]

    final_df.to_csv('duncan_ratings_with_standings.csv', index=False)
    print("CSV of everything is ready!")
    return final_df


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    max_season = datetime.now().year + 1

    # 1. Scrape
    existing_games = pd.read_csv("loaded_nba_games.csv")
    raw_df = scrape_games(MIN_SEASON, max_season, existing_games)

    # 2. Prepare game data (NBA Cup finals first: cup_finals.py finds each from ESPN's label, and one
    #    basketball-reference doesn't list yet is added from ESPN)
    cups, new_cups = cup_finals.update('nba')
    NBA_CUP_FINAL_DATES.update(v['date'] for v in cups.values() if v)
    raw_df = add_cup_finals(raw_df, cups)
    master_df = prepare_game_data(raw_df)
    # A newly found final can add a game day and changes its teams' records: every cached day from it on
    # is recomputed (ratings and standings)
    redo_from = min((cups[str(y)]['date'] for y in new_cups), default=None)

    # 3. Ratings
    try:
        existing_ratings = pd.read_csv("duncan_ratings.csv")
    except FileNotFoundError:
        existing_ratings = pd.DataFrame(columns=['name', 'rating', 'rank', 'ranking_date', 'ranking_id', 'season'])
    if redo_from and len(existing_ratings):
        existing_ratings = existing_ratings[existing_ratings['ranking_date'].astype(str) < redo_from]
    ratings_df = compute_ratings(master_df, existing_ratings)

    # 4. Standings
    try:
        existing_standings = pd.read_csv("daily_standings.csv")
    except FileNotFoundError:
        existing_standings = pd.DataFrame(columns=['name', 'wins', 'losses', 'record', 'ranking_id', 'ranking_date', 'season'])
    if redo_from and len(existing_standings):
        existing_standings = existing_standings[existing_standings['ranking_date'].astype(str) < redo_from]
    standings_df = compute_standings(master_df, existing_standings)

    # 5. Final merge
    assemble_final(master_df, ratings_df, standings_df)
