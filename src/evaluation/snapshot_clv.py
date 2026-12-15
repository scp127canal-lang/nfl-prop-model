"""Historical CLV from ``odds_snapshots`` (recorded on every "Pull Live Odds").

For each selection quoted in at least one pre-kickoff snapshot:

* **open** = its first snapshot, **close** = its last snapshot before kickoff;
* ``consensus_move_pp`` = close - open consensus no-vig probability (percentage points);
* ``clv_best_pct`` = EV of the best price available at open, valued at the closing consensus
  no-vig probability (``devig.clv_pct``): what taking the best number at the first pull was worth;
* ``clv_circa_pct`` = the same for Circa's opening price against Circa's closing no-vig
  probability, only when Circa hung the *same* line at both snapshots.

Only selections with ``n_snapshots >= 2`` carry CLV (a single snapshot is its own close).
Everything is devigged before comparison (rule 5): snapshots store no-vig probabilities only.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from src.evaluation import devig as dv

SNAPSHOT_TABLE = "odds_snapshots"
CLV_COLUMNS = ["selection_key", "event_id", "home_team", "away_team", "commence_time_utc", "market_key",
               "base_market", "outcome_name", "outcome_description", "outcome_point", "n_snapshots",
               "open_ts_utc", "close_ts_utc", "hours_before_kickoff", "open_consensus", "close_consensus",
               "consensus_move_pp", "open_best_american", "open_best_book", "clv_best_pct",
               "circa_line", "open_circa_american", "open_circa_fair", "close_circa_fair", "clv_circa_pct"]


def load_snapshots(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Pre-kickoff snapshot rows (empty frame without the table)."""
    exists = con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
                         [SNAPSHOT_TABLE]).fetchone()[0]
    if not exists:
        return pd.DataFrame()
    return con.execute(f"""SELECT * FROM {SNAPSHOT_TABLE}
                           WHERE commence_time_utc IS NULL OR snapshot_ts_utc < commence_time_utc
                           ORDER BY snapshot_ts_utc""").df()


def selection_clv(snaps: pd.DataFrame) -> pd.DataFrame:
    """One row per selection: open vs close snapshot, line move and CLV (see module docstring)."""
    if snaps is None or snaps.empty:
        return pd.DataFrame(columns=CLV_COLUMNS)
    s = snaps.sort_values(["selection_key", "snapshot_ts_utc"])
    g = s.groupby("selection_key", sort=False)
    first, last = g.head(1).set_index("selection_key"), g.tail(1).set_index("selection_key")
    out = first[["event_id", "home_team", "away_team", "commence_time_utc", "market_key", "base_market",
                 "outcome_name", "outcome_description", "outcome_point"]].copy()
    out["n_snapshots"] = g.size()
    out["open_ts_utc"], out["close_ts_utc"] = first["snapshot_ts_utc"], last["snapshot_ts_utc"]
    out["hours_before_kickoff"] = ((pd.to_datetime(out["commence_time_utc"]) - pd.to_datetime(out["open_ts_utc"]))
                                   .dt.total_seconds() / 3600.0)
    out["open_consensus"], out["close_consensus"] = first["consensus_fair_prob"], last["consensus_fair_prob"]
    multi = out["n_snapshots"] >= 2
    out["consensus_move_pp"] = np.where(multi, 100 * (out["close_consensus"] - out["open_consensus"]), np.nan)
    out["open_best_american"], out["open_best_book"] = first["best_american"], first["best_book"]
    open_dec = dv.american_to_decimal(out["open_best_american"].to_numpy(float))
    out["clv_best_pct"] = np.where(multi, dv.clv_pct(open_dec, out["close_consensus"].to_numpy(float)), np.nan)

    same_line = (first["circa_line"].eq(last["circa_line"])
                 | (first["circa_line"].isna() & last["circa_line"].isna()))
    has_circa = first["circa_american"].notna() & last["circa_fair_prob"].notna()
    ok = (multi & same_line & has_circa).to_numpy()
    out["circa_line"] = first["circa_line"]
    out["open_circa_american"], out["open_circa_fair"] = first["circa_american"], first["circa_fair_prob"]
    out["close_circa_fair"] = last["circa_fair_prob"]
    circa_dec = dv.american_to_decimal(out["open_circa_american"].fillna(100.0).to_numpy(float))
    out["clv_circa_pct"] = np.where(ok, dv.clv_pct(circa_dec, out["close_circa_fair"].fillna(0.5).to_numpy(float)),
                                    np.nan)
    return out.reset_index()[CLV_COLUMNS]


def clv_by_market(clv: pd.DataFrame) -> pd.DataFrame:
    """Per base market (plus an ``All`` row): selections with >= 2 snapshots, mean / mean-absolute
    consensus move, mean CLV of the opening best price and of Circa's opening price."""
    cols = ["base_market", "selections", "avg_move_pp", "avg_abs_move_pp", "avg_clv_best_pct",
            "beat_close_pct", "circa_n", "avg_clv_circa_pct"]
    c = clv[clv["n_snapshots"] >= 2] if not clv.empty else clv
    if c.empty:
        return pd.DataFrame(columns=cols)

    def agg(d: pd.DataFrame) -> dict:
        circa = d["clv_circa_pct"].dropna()
        return {"selections": len(d), "avg_move_pp": d["consensus_move_pp"].mean(),
                "avg_abs_move_pp": d["consensus_move_pp"].abs().mean(), "avg_clv_best_pct": d["clv_best_pct"].mean(),
                "beat_close_pct": 100 * (d["clv_best_pct"] > 0).mean(), "circa_n": len(circa),
                "avg_clv_circa_pct": circa.mean() if len(circa) else np.nan}

    rows = [{"base_market": m, **agg(d)} for m, d in c.groupby("base_market", sort=True)]
    rows.append({"base_market": "All", **agg(c)})
    return pd.DataFrame(rows, columns=cols)
