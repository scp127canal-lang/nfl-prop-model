"""Build the compact ``data/deploy_model.duckdb`` shipped to Streamlit Community Cloud.

Usage
-----
    python scripts/export_deploy_db.py                      # data/nfl_model.duckdb -> data/deploy_model.duckdb
    python scripts/export_deploy_db.py --src X.duckdb --dst Y.duckdb --max-mb 65

What is copied
--------------
* Full copies of the tables the UI and simulations read: ``team_features``, ``player_features``,
  ``player_id_map``, ``schedules``, ``backtest_results``, ``backtest_bets``, ``raw_odds``,
  ``td_predictions``, ``rosters`` and ``players`` (the last two feed the entity resolver, rule 4), and
  ``defense_vs_position`` (DvP factors; the slim ``player_weekly`` can't rebuild it),
  ``defense_scheme`` / ``player_scheme`` (pressure and pass-depth profiles, built from ``pbp``),
  ``team_formations`` (shotgun and personnel rates behind the snap-by-snap formations), plus
  ``odds_snapshots`` (one row per selection per Pull Live Odds, for historical CLV; skipped if absent)
  and ``injuries`` (official weekly reports).
  ``player_features`` already carries the roster-only rows (backups / depth players with no recent
  snaps, e.g. a QB2) built by ``player_usage``, so the full active roster reaches the UI selectors.
* ``depth_charts`` reduced to the latest snapshot per (season, team) — what the app and
  ``player_usage`` read — instead of every daily snapshot.
* ``player_weekly`` slimmed to the id/date/stat columns used by the simulator's efficiency priors
  and prop settlement.
* ``skill_games``: ``snap_counts`` reduced to (player, game, team) of the last two seasons.
* ``team_game_actuals``: the per-(game, offense) aggregate the game model trains on, computed
  from ``pbp`` with the exact same SQL as ``game_sim.build_game_dataset``.
* ``pbp`` itself (and the other raw nflverse tables) is excluded.

Roster validation (before anything reaches the +EV scanner)
-----------------------------------------------------------
:func:`validate_player_rosters` removes ``player_features`` rows of *unplayed* games whose team is
not that game's home or away team, or whose roster status says the player left the team (cut /
traded / retired / not on roster). Played games are untouched (training rows stay
point-in-time). The app then prices a prop only for an active player of the event's two teams,
and a QB only if he is the starter (``src.models.ev_calculator.roster_check``).

Missing optional tables are skipped with a warning. Makes no network calls.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.backtest import SETTLE_COLUMNS  # noqa: E402
from src.features.player_usage import ROSTER_GONE_STATUSES  # noqa: E402
from src.models.game_sim import TEAM_GAME_ACTUALS_SQL, TEAM_GAME_ACTUALS_TABLE  # noqa: E402

logger = logging.getLogger("export_deploy_db")

DEFAULT_SRC = PROJECT_ROOT / "data" / "nfl_model.duckdb"
DEFAULT_DST = PROJECT_ROOT / "data" / "deploy_model.duckdb"
DEFAULT_MAX_MB = 65.0

FULL_TABLES = ["team_features", "player_features", "player_id_map", "schedules", "backtest_results",
               "backtest_bets", "raw_odds", "td_predictions", "rosters", "players", "defense_vs_position",
               "odds_snapshots", "injuries", "defense_scheme", "player_scheme",
               "team_formations"]
REQUIRED_TABLES = {"team_features", "player_features", "schedules"}
PLAYER_WEEKLY_COLUMNS = ["gsis_id", "player_name", "player_display_name", "position", "team", "game_id",
                         "season", "week", "season_type", "game_date", "targets", "receptions",
                         "receiving_yards", "receiving_tds", "carries", "rushing_yards", "rushing_tds",
                         "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
                         "punt_returns", "kickoff_returns", "pat_att",
                         *SETTLE_COLUMNS.values()]


def _tables(con: duckdb.DuckDBPyConnection, schema: str) -> set[str]:
    return {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_catalog = ? AND table_schema = 'main'",
        [schema]).fetchall()}


def _columns(con: duckdb.DuckDBPyConnection, table: str) -> list[str]:
    return [r[0] for r in con.execute(f"DESCRIBE src.{table}").fetchall()]


def validate_player_rosters(con: duckdb.DuckDBPyConnection, table: str = "main.player_features") -> int:
    """Delete invalid upcoming-game rows (see module docstring); returns how many were removed."""
    cols = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    sched_cols = {r[0] for r in con.execute("DESCRIBE main.schedules").fetchall()}
    unplayed = "s.home_score IS NULL" if "home_score" in sched_cols else "TRUE"
    gone = ", ".join(f"'{g}'" for g in ROSTER_GONE_STATUSES)
    status = f"OR f.roster_status IN ({gone})" if "roster_status" in cols else ""
    where = f"""FROM main.schedules s WHERE s.game_id = f.game_id AND {unplayed}
                AND (f.team NOT IN (s.home_team, s.away_team) {status})"""
    n = con.execute(f"SELECT COUNT(*) FROM {table} f WHERE EXISTS (SELECT 1 {where})").fetchone()[0]
    if n:
        con.execute(f"DELETE FROM {table} f WHERE EXISTS (SELECT 1 {where})")
        logger.warning("removed %d player_features rows failing the per-game roster check", n)
    orphans = con.execute(f"""SELECT COUNT(*) FROM {table} f
                              WHERE NOT EXISTS (SELECT 1 FROM main.schedules s WHERE s.game_id = f.game_id)""").fetchone()[0]
    if orphans:
        con.execute(f"""DELETE FROM {table} f
                        WHERE NOT EXISTS (SELECT 1 FROM main.schedules s WHERE s.game_id = f.game_id)""")
        logger.warning("removed %d player_features rows without a scheduled game", orphans)
    return int(n + orphans)


def export(src: Path = DEFAULT_SRC, dst: Path = DEFAULT_DST, max_mb: float = DEFAULT_MAX_MB,
           keep_from_dst: Sequence[str] = ()) -> dict[str, int]:
    """``keep_from_dst``: tables copied from the *existing* ``dst`` instead of ``src`` (when ``dst``
    has them), e.g. ``raw_odds`` / backtests in CI, whose freshly built source DB never pulled odds."""
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise FileNotFoundError(f"Source DB not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError("--dst must differ from --src")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    for p in (tmp, tmp.with_name(tmp.name + ".wal")):
        p.unlink(missing_ok=True)

    counts: dict[str, int] = {}
    con = duckdb.connect(str(tmp))
    try:
        con.execute(f"ATTACH '{src.as_posix()}' AS src (READ_ONLY)")
        have = _tables(con, "src")
        missing = REQUIRED_TABLES - have
        if missing:
            raise RuntimeError(f"Source DB lacks required tables: {sorted(missing)}")

        kept: set[str] = set()
        if keep_from_dst and dst.exists():
            con.execute(f"ATTACH '{dst.as_posix()}' AS prev (READ_ONLY)")
            prev = _tables(con, "prev")
            for t in keep_from_dst:
                if t in prev:
                    con.execute(f'CREATE TABLE main."{t}" AS SELECT * FROM prev."{t}"')
                    kept.add(t)
                    logger.info("kept %s from the existing %s", t, dst.name)
            con.execute("DETACH prev")

        for t in FULL_TABLES:
            if t in kept:
                continue
            if t not in have:
                logger.warning("skipping %s (not in source DB)", t)
                continue
            con.execute(f'CREATE TABLE main."{t}" AS SELECT * FROM src."{t}"')

        if "depth_charts" in have:
            con.execute("""
                CREATE TABLE main.depth_charts AS
                WITH d AS (SELECT *, COALESCE(CAST(snapshot_date AS VARCHAR), LPAD(CAST(week AS VARCHAR), 2, '0')) AS k
                           FROM src.depth_charts),
                     m AS (SELECT season, team, MAX(k) AS k FROM d GROUP BY ALL)
                SELECT d.* EXCLUDE (k) FROM d JOIN m USING (season, team, k)""")
        else:
            logger.warning("skipping depth_charts (not in source DB)")

        if "player_weekly" in have:
            src_cols = _columns(con, "player_weekly")
            keep = [c for c in dict.fromkeys(PLAYER_WEEKLY_COLUMNS) if c in src_cols]
            con.execute(f'CREATE TABLE main.player_weekly AS SELECT {", ".join(keep)} FROM src.player_weekly')
        else:
            logger.warning("skipping player_weekly (not in source DB)")

        if "snap_counts" in have and "position" in _columns(con, "snap_counts"):              # who played, for games without a stat row (prop infographics)
            con.execute("""CREATE TABLE main.skill_games AS
                SELECT DISTINCT gsis_id, game_id, team FROM src.snap_counts
                WHERE gsis_id IS NOT NULL AND offense_snaps > 0 AND position IN ('QB', 'RB', 'FB', 'HB', 'WR', 'TE')
                  AND season >= (SELECT MAX(season) - 1 FROM src.snap_counts)""")
        elif "skill_games" in have:
            con.execute("CREATE TABLE main.skill_games AS SELECT * FROM src.skill_games")

        if "pbp" in have:
            con.execute(f"CREATE TABLE main.{TEAM_GAME_ACTUALS_TABLE} AS "
                        f"WITH pbp AS (SELECT * FROM src.pbp) {TEAM_GAME_ACTUALS_SQL}")
        elif TEAM_GAME_ACTUALS_TABLE in have:
            con.execute(f"CREATE TABLE main.{TEAM_GAME_ACTUALS_TABLE} AS SELECT * FROM src.{TEAM_GAME_ACTUALS_TABLE}")
        else:
            raise RuntimeError("Source DB has neither pbp nor team_game_actuals; the game model can't be fit")

        con.execute("DETACH src")
        validate_player_rosters(con)
        for t in sorted(_tables(con, con.execute("SELECT current_database()").fetchone()[0])):
            counts[t] = con.execute(f'SELECT COUNT(*) FROM main."{t}"').fetchone()[0]
        con.execute("CHECKPOINT")
    finally:
        con.close()

    size_mb = tmp.stat().st_size / 1e6
    if size_mb > max_mb:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Deploy DB would be {size_mb:.1f} MB (> {max_mb} MB limit); not written")
    for p in (dst, dst.with_name(dst.name + ".wal")):
        p.unlink(missing_ok=True)
    tmp.replace(dst)
    logger.info("wrote %s (%.1f MB)", dst, size_mb)
    return counts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", type=Path, default=DEFAULT_SRC)
    p.add_argument("--dst", type=Path, default=DEFAULT_DST)
    p.add_argument("--max-mb", type=float, default=DEFAULT_MAX_MB)
    p.add_argument("--keep-from-dst", default="",
                   help="Comma list of tables to carry over from the existing --dst (e.g. raw_odds,backtest_results).")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    keep = [t.strip() for t in args.keep_from_dst.split(",") if t.strip()]
    counts = export(args.src, args.dst, args.max_mb, keep_from_dst=keep)
    for t, n in sorted(counts.items()):
        print(f"  {t:<20} {n:>9,} rows")
    print(f"{args.dst}  {args.dst.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
