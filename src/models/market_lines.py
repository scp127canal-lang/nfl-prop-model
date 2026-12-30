"""Current market spread and total of each game: the last odds pull before kickoff, else the schedule's line.

nflverse's ``schedules.spread_line`` / ``total_line`` only move when the schedule is re-ingested, so between two
weekly refreshes they lag the market. Every consumer (game model, Player Sim pill, snap replay summary, thread
posts) reads its line here, so they all show the same one. ``spread_line`` keeps nflverse's sign: the home
team's expected margin, positive = home favoured ("CIN -11" at home is +11).
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from src.models.ev_calculator import CIRCA_BOOKS
from src.utils.entity_resolution import team_to_abbr

COLUMNS = ["game_id", "spread_line", "total_line", "spread_as_of", "total_as_of"]


def _quotes(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Main spread (home side) and total (Over) quotes recorded before kickoff, from ``odds_snapshots`` (one row per
    line, ``n`` books) and ``raw_odds`` (one per book; also covers cached payloads loaded without a snapshot)."""
    have = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    books = ", ".join(f"'{b}'" for b in CIRCA_BOOKS)
    parts = []
    for table, n, circa, exact in (("odds_snapshots", "consensus_n_books", "circa_line", "FALSE"),
                                   ("raw_odds", "1", f"CASE WHEN bookmaker_key IN ({books}) THEN outcome_point END", "TRUE")):
        if table in have:
            parts.append(f"""SELECT event_id, home_team, away_team, CAST(commence_time_utc AS DATE) AS day, snapshot_ts_utc AS ts,
                                    market_key, outcome_point AS point, {n} AS n, {circa} AS circa, {exact} AS exact
                             FROM {table}
                             WHERE market_key IN ('spreads', 'totals') AND outcome_point IS NOT NULL
                               AND outcome_name = CASE market_key WHEN 'spreads' THEN home_team ELSE 'Over' END
                               AND snapshot_ts_utc < commence_time_utc""")
    return con.execute(" UNION ALL ".join(parts)).df() if parts else pd.DataFrame()


def _main_line(q: pd.DataFrame) -> float:
    """Circa's line in one pull, else the median over the books (always a line somebody quotes)."""
    circa = q[q["circa"].notna()].sort_values(["exact", "n"], ascending=False, kind="stable")
    if len(circa):
        return float(circa["circa"].iloc[0])
    q = q.sort_values("point")
    n = q["n"].fillna(1).clip(lower=1).cumsum()
    return float(q["point"].iloc[int(np.searchsorted(n.to_numpy(float), n.iloc[-1] / 2))])


def current_lines(con: duckdb.DuckDBPyConnection, game_id: str | None = None) -> pd.DataFrame:
    """:data:`COLUMNS` for every game (or only ``game_id``). ``*_as_of``: UTC time of the pull each line comes from,
    NaT when it is the schedule's.

    Spread and total each come from the latest pull that quoted them. Played games keep nflverse's closing line,
    which is newer than any pull (and what the backtests use); a pull only fills it in when missing."""
    cols = {r[0] for r in con.execute("DESCRIBE schedules").fetchall()}
    col = lambda c: c if c in cols else f"NULL AS {c}"  # noqa: E731
    games = con.execute(f"""SELECT game_id, home_team, away_team, game_date, {col('home_score')}, {col('spread_line')}, {col('total_line')}
                            FROM schedules {'WHERE game_id = ?' if game_id else ''}""", [game_id] if game_id else []).df()
    for c in ("spread_line", "total_line"):
        games[c] = pd.to_numeric(games[c], errors="coerce").astype(float)
    games["spread_as_of"] = games["total_as_of"] = pd.Series(pd.NaT, index=games.index, dtype="datetime64[us]")
    q = _quotes(con)
    if q.empty or games.empty:
        return games[COLUMNS]
    ev = q[["event_id", "home_team", "away_team", "day"]].drop_duplicates()
    ev["h"], ev["a"] = ev["home_team"].map(team_to_abbr), ev["away_team"].map(team_to_abbr)
    m = ev.merge(games.reset_index(names="row")[["row", "home_team", "away_team", "game_date"]], left_on=["h", "a"],
                 right_on=["home_team", "away_team"], suffixes=("", "_s"))
    m = m[(pd.to_datetime(m["game_date"]) - pd.to_datetime(m["day"])).abs() <= pd.Timedelta(days=1)]
    q = q.merge(m[["event_id", "row"]].drop_duplicates("event_id"), on="event_id")
    for (row, market), g in q.groupby(["row", "market_key"]):
        name = {"spreads": "spread", "totals": "total"}[market]
        if pd.notna(games.at[row, "home_score"]) and pd.notna(games.at[row, f"{name}_line"]):
            continue
        ts = g["ts"].max()
        line = _main_line(g[g["ts"] == ts])
        games.at[row, f"{name}_line"] = 0.0 - line if name == "spread" else line
        games.at[row, f"{name}_as_of"] = ts
    return games[COLUMNS]


def current_line(con: duckdb.DuckDBPyConnection, game_id: str) -> tuple[float | None, float | None]:
    """(home spread, total) of one game from :func:`current_lines`; None where there is no line at all."""
    d = current_lines(con, game_id)
    if d.empty:
        return None, None
    return tuple(None if pd.isna(v) else float(v) for v in d.loc[d.index[0], ["spread_line", "total_line"]])
