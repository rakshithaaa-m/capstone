"""
Stage 13 - predictive maintenance dashboard.

The dashboard is a serving view, not another training step.  It keeps the
important operational boundary visible:

    ML models -> frozen prediction -> action agent -> operator review

The large drive-day exports are queried through the compact ``drive_status``
table built by ``build_dashboard_db.py``.  The app fails fast with setup
instructions when that serving table is absent, rather than silently scanning
multi-gigabyte CSVs on every interaction.

Run from the project directory::

    streamlit run 13_dashboard.py -- --results_dir results

The only optional live-agent dependency is Anthropic.  Simulation mode is the
default when no API key is configured and exercises the same action/tool
result shape without making a network call.
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import streamlit as st


TIER_COLORS = {"HIGH": "#ef6b73", "MEDIUM": "#f3b562", "LOW": "#43c59e"}
TIER_ICONS = {"HIGH": "HIGH", "MEDIUM": "MED", "LOW": "LOW"}

SMART_NAMES = {
    1: "Read error rate", 3: "Spin-up time", 4: "Start/stop count", 5: "Reallocated sectors",
    7: "Seek error rate", 9: "Power-on hours", 10: "Spin retry count", 12: "Power cycles",
    183: "Runtime bad blocks", 184: "End-to-end errors", 187: "Uncorrectable errors",
    188: "Command timeouts", 189: "High fly writes", 190: "Airflow temperature",
    192: "Emergency retracts", 193: "Load/unload cycles", 194: "Temperature",
    195: "Hardware ECC recovered", 197: "Pending sectors", 198: "Offline uncorrectable",
    199: "Interface CRC errors", 240: "Head flying hours", 241: "Total LBAs written",
    242: "Total LBAs read",
}
_SUFFIXES = {"_roll7_mean": "7-day average", "_roll14_mean": "14-day average", "_roll30_mean": "30-day average",
             "_roll7_std": "7-day variation", "_roll14_std": "14-day variation",
             "_roll30_std": "30-day variation", "_delta": "change since yesterday"}
_DERIVED = {"power_on_years": "Drive age (power-on years)", "days_since_install": "Days in service",
            "error_total": "Total error count", "temp_stress": "Heat stress"}


def friendly_feature(name: Any) -> str:
    """smart_5_raw_roll30_mean -> 'Reallocated sectors (SMART 5), 30-day average'."""
    feat = str(name or "")
    if feat in _DERIVED:
        return _DERIVED[feat]
    detail = next((label for suf, label in _SUFFIXES.items() if feat.endswith(suf)), "")
    base = feat[: -len(next(suf for suf in _SUFFIXES if feat.endswith(suf)))] if detail else feat
    parts = base.split("_")
    if len(parts) >= 3 and parts[0] == "smart" and parts[1].isdigit():
        sid = int(parts[1])
        label = f"{SMART_NAMES.get(sid, 'SMART attribute')} (SMART {sid}"
        label += ", health value)" if parts[2] == "normalized" else ")"
        return f"{label}, {detail}" if detail else label
    return feat or "Not available"


def _load_agent_module():
    path = Path(__file__).with_name("14_agentic_mitigation.py")
    spec = importlib.util.spec_from_file_location("capstone_agent14", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load agent module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_AGENT = _load_agent_module()
sys.path.insert(0, str(Path(__file__).parent))
import ticket_store as TICKETS  # noqa: E402


CUSTOM_CSS = """
<style>
    :root {
        --ink: #e8eef7;
        --muted: #91a0b5;
        --panel: #111a2a;
        --panel-2: #162238;
        --line: rgba(170, 190, 220, .14);
        --blue: #6ea8fe;
        --cyan: #63d6d0;
        --red: #ef6b73;
        --amber: #f3b562;
        --green: #43c59e;
    }
    .stApp {
        background:
            radial-gradient(circle at 80% -10%, rgba(74, 125, 220, .16), transparent 34rem),
            #0b1220;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: #0d1728;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] hr { border-color: var(--line); }
    h1, h2, h3, h4 { letter-spacing: -.02em; }
    .brand {
        font-size: 1.03rem;
        font-weight: 800;
        letter-spacing: .13em;
        color: var(--ink);
        margin: 0 0 .2rem 0;
    }
    .brand span { color: var(--cyan); }
    .brand-sub {
        color: var(--muted);
        font-size: .78rem;
        line-height: 1.35;
        margin-bottom: 1rem;
    }
    .kicker {
        color: var(--cyan);
        font-size: .72rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin: .1rem 0 .45rem 0;
    }
    .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }
    .page-title { font-size: 1.9rem; font-weight: 760; margin: 0 0 .35rem 0; padding: 0; }
    .page-subtitle { color: var(--muted); margin-bottom: 1.4rem; max-width: 900px; line-height: 1.45; }
    .section-title {
        font-size: 1.12rem; font-weight: 720; color: var(--ink);
        margin: 1.7rem 0 .2rem 0; padding-top: 1.1rem; border-top: 1px solid var(--line);
    }
    .section-sub { color: var(--muted); font-size: .86rem; margin-bottom: .8rem; max-width: 900px; }
    .side-stat { display: flex; justify-content: space-between; font-size: .84rem; margin: .25rem 0; }
    .side-stat span { color: var(--muted); }
    .side-stat b { color: var(--ink); font-weight: 700; }
    .side-flow { color: var(--muted); font-size: .8rem; line-height: 1.6; }
    div[data-testid="stSegmentedControl"] { margin-bottom: .4rem; }
    .panel {
        border: 1px solid var(--line);
        border-radius: 14px;
        background: rgba(17, 26, 42, .72);
        padding: 1rem 1.1rem;
        margin-bottom: .85rem;
    }
    .panel-title {
        color: var(--ink);
        font-size: .98rem;
        font-weight: 720;
        margin-bottom: .55rem;
    }
    .panel-copy { color: var(--muted); line-height: 1.42; }
    .metric-card {
        border: 1px solid var(--line);
        border-radius: 14px;
        background: rgba(17, 26, 42, .82);
        padding: .85rem 1rem;
        min-height: 104px;
    }
    .metric-label { color: var(--muted); font-size: .76rem; text-transform: uppercase; letter-spacing: .08em; }
    .metric-value {
        color: var(--ink);
        font-size: 1.38rem;
        font-weight: 760;
        letter-spacing: -.035em;
        margin-top: .28rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .metric-note { color: var(--muted); font-size: .74rem; margin-top: .15rem; }
    .metric-high .metric-value { color: var(--red); }
    .metric-medium .metric-value { color: var(--amber); }
    .metric-low .metric-value { color: var(--green); }
    .tier-badge {
        display: inline-block;
        padding: .26rem .62rem;
        border-radius: 999px;
        color: #fff;
        font-size: .7rem;
        font-weight: 800;
        letter-spacing: .08em;
    }
    .score-track {
        height: 9px;
        border-radius: 999px;
        background: rgba(255,255,255,.09);
        overflow: hidden;
        margin: .45rem 0 .1rem 0;
    }
    .score-fill { height: 100%; border-radius: 999px; }
    .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: .35rem; }
    .muted { color: var(--muted); }
    .small { font-size: .78rem; }
    .tight { margin-top: -.45rem; }
    div[data-testid="stMetric"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        background: rgba(17, 26, 42, .82);
        padding: .8rem 1rem;
    }
    div[data-testid="stMetricLabel"] { color: var(--muted); font-size: .78rem; }
    div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    .stButton > button { border-radius: 10px; font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { gap: .25rem; }
    .stTabs [data-baseweb="tab"] { padding: .55rem .85rem; }
    @media (max-width: 760px) {
        .hero-title { font-size: 1.35rem; }
        .flow-step { font-size: .7rem; }
    }
</style>
"""


def parse_args() -> argparse.Namespace:
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Predictive HDD maintenance dashboard")
    # results_deploy2026: the deployed model on 2026 data (31_deploy_2026.py)
    parser.add_argument("--results_dir", type=str, default="results_deploy2026")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Cached serving-data functions
# ---------------------------------------------------------------------------


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def _source_signature(results: Path) -> str:
    """Fingerprint every artifact that can change agent-visible context."""
    paths = [
        results / "risk_tiers_test.csv",
        results / "hybrid_test_scores.csv",
        results / "mitigation_mapping.json",
        results / "tier_cutoffs.json",
        results.parent / "models" / "hybrid_config.json",
        # Must match build_dashboard_db.py's signature order exactly.
        results / "pa_urgency_test.csv",
    ]
    parts: list[str] = []
    for path in paths:
        if not path.exists():
            parts.append("missing")
        else:
            stat = path.stat()
            parts.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return "|".join(parts)


def _table_names(con: duckdb.DuckDBPyConnection) -> set[str]:
    rows = con.execute(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'main'
        """
    ).fetchall()
    return {str(row[0]) for row in rows}


def get_source_connection(results_dir: str):
    """Return connection, prediction source, and optional hybrid source.

    The compact ``drive_status`` table is the only indexed source.  CSV is
    used only when no database exists at all; if a database is present but
    locked or incomplete, fail visibly instead of silently scanning a 6.8GB
    export on every interaction.  The three-value shape is retained for
    compatibility with the original dashboard.
    """
    results = Path(results_dir)
    db_path = results / "dashboard.duckdb"
    if db_path.exists():
        con = None
        try:
            con = duckdb.connect(str(db_path), read_only=True)
            tables = _table_names(con)
            if "drive_status" in tables:
                return con, "drive_status", "drive_status"
            con.close()
        except Exception as exc:
            if con is not None:
                con.close()
            raise RuntimeError(
                f"Cannot open indexed dashboard data at {db_path}. Close any "
                "build process and retry; CSV fallback is disabled while a "
                "database exists."
            ) from exc
        raise RuntimeError(
            f"{db_path} has no drive_status serving table. Run "
            "build_dashboard_db.py --results_dir results once."
        )

    con = duckdb.connect()
    risk_source = f"read_csv_auto('{_sql_path(results / 'risk_tiers_test.csv')}')"
    hybrid_path = results / "hybrid_test_scores.csv"
    hybrid_source = (
        f"read_csv_auto('{_sql_path(hybrid_path)}')" if hybrid_path.exists() else None
    )
    return con, risk_source, hybrid_source


@st.cache_data(ttl=300, show_spinner=False)
def serving_status(results_dir: str, source_version: str | None = None) -> dict[str, Any]:
    results = Path(results_dir)
    if not results.exists():
        return {"ok": False, "indexed": False, "last_date": None, "count": None}
    con, source, _ = get_source_connection(results_dir)
    try:
        is_status = source == "drive_status"
        if is_status:
            row = con.execute(
                "SELECT MAX(date), COUNT(*) FROM drive_status"
            ).fetchone()
        else:
            # Do not run COUNT(DISTINCT serial_number) on a raw export at app
            # startup; max(date) is cheap and sufficient for the status card.
            row = con.execute(f"SELECT MAX(date) FROM {source}").fetchone()
        last_date = row[0] if row else None
        count = int(row[1]) if is_status and row and len(row) > 1 else None
        stale = None
        if is_status:
            try:
                meta = con.execute(
                    "SELECT source_version FROM dashboard_meta LIMIT 1"
                ).fetchone()
                expected_version = source_version or _source_signature(results)
                stale = None if meta is None else bool(meta[0] != expected_version)
            except Exception:
                # Older serving databases do not have metadata; they remain
                # usable, but the UI simply does not claim freshness.
                stale = None
        return {
            "ok": True,
            "indexed": is_status,
            "last_date": str(last_date)[:10] if last_date is not None else None,
            "count": count,
            "stale": stale,
        }
    finally:
        con.close()


@st.cache_data(ttl=600, show_spinner=False)
def load_small_tables(
    results_dir: str, source_version: str = ""
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load only the small, overview-level metrics.

    The mitigation mapping is intentionally not loaded here.  The agent loads
    its date-matched record lazily for the selected drive, so the dashboard
    does not spend startup time parsing a multi-megabyte JSON file.
    """
    del source_version  # cache-key only; invalidates when metric/config files change
    results = Path(results_dir)
    tier_path = results / "tier_accuracy_test.csv"
    tier_accuracy = (
        pd.read_csv(tier_path)
        if tier_path.exists()
        else pd.DataFrame(
            columns=[
                "tier",
                "total_drives",
                "cumulative_share_captured",
            ]
        )
    )
    metrics_path = results / "hybrid_metrics.csv"
    metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    lgbm_path = results / "lgbm_metrics.csv"
    lgbm_metrics = pd.read_csv(lgbm_path) if lgbm_path.exists() else pd.DataFrame()
    return tier_accuracy, metrics, lgbm_metrics


@st.cache_data(ttl=300, show_spinner=False)
def fleet_overview(results_dir: str, source_version: str = "") -> dict[str, int]:
    del source_version  # cache-key only; invalidates when serving inputs change
    con, source, _ = get_source_connection(results_dir)
    try:
        if source == "drive_status":
            result = con.execute(
                """
                SELECT risk_tier, COUNT(*) AS n
                FROM drive_status
                GROUP BY risk_tier
                """
            ).fetchdf()
        else:
            result = con.execute(
                f"""
                WITH latest AS (
                    SELECT serial_number, risk_tier,
                           ROW_NUMBER() OVER (
                               PARTITION BY serial_number ORDER BY date DESC
                           ) AS rn
                    FROM {source}
                )
                SELECT risk_tier, COUNT(*) AS n
                FROM latest
                WHERE rn = 1
                GROUP BY risk_tier
                """
            ).fetchdf()
    finally:
        con.close()
    counts = {str(row["risk_tier"]): int(row["n"]) for _, row in result.iterrows()}
    return {
        "total": sum(counts.values()),
        "HIGH": counts.get("HIGH", 0),
        "MEDIUM": counts.get("MEDIUM", 0),
        "LOW": counts.get("LOW", 0),
    }


@st.cache_data(ttl=300, show_spinner=False)
def at_risk_drive_list(results_dir: str, source_version: str = "") -> list[str]:
    del source_version  # cache-key only; invalidates when serving inputs change
    con, source, _ = get_source_connection(results_dir)
    try:
        if source == "drive_status":
            result = con.execute(
                """
                SELECT serial_number
                FROM drive_status
                WHERE risk_tier IN ('HIGH', 'MEDIUM')
                ORDER BY hybrid_score DESC, serial_number
                """
            ).fetchdf()
        else:
            result = con.execute(
                f"""
                WITH latest AS (
                    SELECT serial_number, risk_tier,
                           ROW_NUMBER() OVER (
                               PARTITION BY serial_number ORDER BY date DESC
                           ) AS rn
                    FROM {source}
                )
                SELECT serial_number
                FROM latest
                WHERE rn = 1 AND risk_tier IN ('HIGH', 'MEDIUM')
                ORDER BY serial_number
                """
            ).fetchdf()
    finally:
        con.close()
    return result["serial_number"].astype(str).tolist()


@st.cache_data(ttl=180, show_spinner=False)
def get_flagged_drives_preview(
    results_dir: str, limit: int = 100, source_version: str = ""
) -> pd.DataFrame:
    del source_version  # cache-key only; invalidates when serving inputs change
    con, source, _ = get_source_connection(results_dir)
    try:
        if source == "drive_status":
            result = con.execute(
                f"""
                SELECT serial_number,
                       date,
                       hybrid_score AS risk_score,
                       risk_tier,
                       fleet_urgency_pct,
                       CAST(date_diff('day', date, (SELECT MAX(date) FROM drive_status)) AS INTEGER)
                           AS observation_age_days
                FROM drive_status
                WHERE risk_tier IN ('HIGH', 'MEDIUM')
                ORDER BY risk_score DESC
                LIMIT {int(limit)}
                """
            ).fetchdf()
        else:
            result = con.execute(
                f"""
                WITH bounds AS (
                    SELECT MAX(date) AS latest_date FROM {source}
                ),
                latest AS (
                    SELECT serial_number, date, hybrid_score, risk_tier,
                           ROW_NUMBER() OVER (
                               PARTITION BY serial_number ORDER BY date DESC
                           ) AS rn
                    FROM {source}
                )
                SELECT l.serial_number,
                       l.date,
                       l.hybrid_score AS risk_score,
                       l.risk_tier,
                       CAST(NULL AS DOUBLE) AS fleet_urgency_pct,
                       CAST(date_diff('day', l.date, b.latest_date) AS INTEGER)
                           AS observation_age_days
                FROM latest l CROSS JOIN bounds b
                WHERE l.rn = 1 AND l.risk_tier IN ('HIGH', 'MEDIUM')
                ORDER BY l.hybrid_score DESC
                LIMIT {int(limit)}
                """
            ).fetchdf()
    finally:
        con.close()
    return result


def alert_policy(results_dir: str) -> dict[str, Any] | None:
    """The adopted daily top-k policy, when the deployment records one."""
    path = Path(results_dir) / "deployment.json"
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("alert_policy")


@st.cache_data(ttl=180, show_spinner=False)
def get_daily_alert_queue(results_dir: str, k: int, source_version: str = "") -> pd.DataFrame:
    """Daily top-k: the k highest scores among drives assessed on the latest date.

    Only drives scored on that date compete, so the rank is the drive's rank in that
    day's fleet, as in 32_alert_policies.py."""
    del source_version  # cache-key only
    con, source, _ = get_source_connection(results_dir)
    try:
        if source != "drive_status":
            return pd.DataFrame()
        return con.execute(
            """
            SELECT row_number() OVER (ORDER BY hybrid_score DESC) AS rank,
                   serial_number, date, hybrid_score AS risk_score, risk_tier, fleet_urgency_pct
            FROM drive_status
            WHERE date = (SELECT MAX(date) FROM drive_status)
            ORDER BY hybrid_score DESC
            LIMIT ?
            """,
            [int(k)],
        ).fetchdf()
    finally:
        con.close()


def render_alert_queue(results_dir: str, policy: dict[str, Any], source_version: str) -> None:
    section("Today's alert queue",
            "The drives with the highest risk each day go to the maintenance team. "
            "Move the slider to change how many drives the team can check per day.")
    curve = pd.DataFrame(policy["budget_curve_2026"]).sort_values("k")
    budgets = sorted(set(curve["k"].astype(int)))
    k = st.select_slider(
        "Drives checked per day",
        options=budgets,
        value=int(policy["k"]),
        help=f"The default ({int(policy['k']):,} a day) catches as many failing drives as the "
        "original alert threshold. A smaller list is more precise but catches fewer.",
    )
    point = curve.loc[curve["k"] == k].iloc[0]
    cols = st.columns(3, gap="medium")
    with cols[0]:
        metric_card("Drives to check today", f"{k:,}", "fixed daily workload")
    with cols[1]:
        metric_card("Failing drives caught", f"{point['catch_rate']:.1%}",
                    "measured on Jan–Jun 2026", "metric-low")
    with cols[2]:
        metric_card("Alerts that are real failures", f"{point['row_precision']:.1%}",
                    f"about 1 in {1 / point['row_precision']:.0f} · measured on Jan–Jun 2026")
    queue = get_daily_alert_queue(results_dir, k, source_version=source_version)
    if queue.empty:
        st.info("The daily queue is not available.")
        return
    display = queue.drop(columns=["date"]).rename(
        columns={"rank": "Rank", "serial_number": "Drive", "risk_score": "Risk score",
                 "risk_tier": "Tier", "fleet_urgency_pct": "Urgency"}
    )
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        height=400,
        column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "Risk score": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0),
            "Urgency": st.column_config.NumberColumn(
                format="%.0f%%",
                help="Expected to fail sooner than this share of the fleet (days-to-failure model).",
            ),
        },
    )
    st.caption(f"Ranked by risk score on {pd.to_datetime(queue['date'].iloc[0]):%d %b %Y}. "
               "Open a drive in Drive explorer to see why it was flagged.")


@st.cache_data(ttl=180, show_spinner=False)
def get_drive_context_cached(
    results_dir: str,
    serial_number: str,
    source_version: str = "",
) -> dict[str, Any]:
    del source_version  # included in the cache key for source-change invalidation
    return _AGENT.build_drive_context(Path(results_dir), serial_number)


@st.cache_data(ttl=180, show_spinner=False)
def get_drive_detail(results_dir: str, serial_number: str) -> dict[str, Any] | None:
    """Return one drive's latest ML row using the compact serving table."""
    con, source, hybrid_source = get_source_connection(results_dir)
    try:
        if source == "drive_status":
            row = con.execute(
                """
                SELECT *
                FROM drive_status
                WHERE serial_number = ?
                LIMIT 1
                """,
                [str(serial_number)],
            ).fetchdf()
            if row.empty:
                return None
            record = row.iloc[0].to_dict()
            record.pop("target", None)
            return _json_safe_record(record)  # includes fleet_urgency_pct

        row = con.execute(
            f"""
            SELECT serial_number, date, hybrid_score, risk_tier
            FROM {source}
            WHERE serial_number = ?
            ORDER BY date DESC
            LIMIT 1
            """,
            [str(serial_number)],
        ).fetchdf()
        if row.empty:
            return None
        record = row.iloc[0].to_dict()
        return _json_safe_record(record)
    finally:
        con.close()


@st.cache_data(ttl=300, show_spinner=False)
def run_simulation_cached(
    results_dir: str,
    serial_number: str,
    prediction_version: str = "",
) -> dict[str, Any]:
    context = _AGENT.build_drive_context(Path(results_dir), serial_number)
    return _AGENT.run_agent(context, dry_run=True)


def run_agent_cached(
    results_dir: str,
    serial_number: str,
    dry_run: bool,
    model: str | None,
    prediction_version: str = "",
) -> dict[str, Any]:
    """Run an action request.

    Simulation is cached by Streamlit. Live results stay in the current
    session only, so a paid API response is never persisted in a shared
    on-disk cache or silently reused for a different prediction.
    """
    context = _AGENT.build_drive_context(Path(results_dir), serial_number)
    return _AGENT.run_agent(context, dry_run=dry_run, model=model)


def _json_safe_record(record: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in record.items():
        if value is None:
            safe[key] = None
        elif hasattr(value, "isoformat"):
            safe[key] = value.isoformat()[:10]
        elif isinstance(value, (int, float, str, bool)):
            safe[key] = value
        else:
            safe[key] = str(value)
    return safe


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------


def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def tier_badge_html(tier: str) -> str:
    normalized = str(tier or "UNKNOWN").upper()
    color = TIER_COLORS.get(normalized, "#8391a8")
    label = TIER_ICONS.get(normalized, normalized[:3])
    return f'<span class="tier-badge" style="background:{color}">{esc(label)}</span>'


def metric_card(label: str, value: str, note: str = "", tone: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card {esc(tone)}">
          <div class="metric-label">{esc(label)}</div>
          <div class="metric-value">{esc(value)}</div>
          <div class="metric-note">{esc(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel(title: str, body_html: str) -> None:
    """Render one self-contained HTML panel.

    Keeping the opening and closing tags in the same Streamlit block avoids
    the empty rounded rectangle produced when Streamlit splits separate
    markdown calls.
    """
    st.markdown(
        f'<div class="panel"><div class="panel-title">{esc(title)}</div>{body_html}</div>',
        unsafe_allow_html=True,
    )


def score_bar(score: float, tier: str) -> None:
    value = max(0.0, min(1.0, float(score)))
    color = TIER_COLORS.get(tier, "#6ea8fe")
    st.markdown(
        f'<div class="score-track"><div class="score-fill" style="width:{value * 100:.1f}%;background:{color}">'
        "</div></div>",
        unsafe_allow_html=True,
    )


def render_drive_picker(prefix: str, options: list[str]) -> str | None:
    if not options:
        return None
    search = st.text_input(
        "Search serial number",
        value="",
        placeholder="Search by serial number",
        key=f"{prefix}_search",
        label_visibility="collapsed",
    )
    query = search.strip().lower()
    matches = [serial for serial in options if not query or query in serial.lower()]
    # Streamlit selectboxes become slow when given tens of thousands of
    # options.  Search narrows the list; this cap keeps the widget responsive.
    filtered = matches[:500]
    if not filtered:
        st.info("No serial number matches that search. Clear the search to restore the queue.")
        return None

    # One shared widget key keeps Explorer -> Agent navigation on the same
    # drive.  Normalize the persisted value before constructing the widget so
    # Streamlit never has to resolve an out-of-options session value.
    select_key = "drive_select"
    canonical = st.session_state.get("selected_drive")
    persisted = st.session_state.get(select_key)
    current = canonical or persisted
    if current and not query and current not in filtered:
        # Keep a cross-page selection visible even when it is outside the
        # alphabetical first-500 window.
        filtered = [current] + filtered[:499]
    if current and current in filtered:
        st.session_state[select_key] = current
    else:
        st.session_state.pop(select_key, None)
        if query and current:
            st.session_state.pop("selected_drive", None)

    selected = st.selectbox(
        "Select a drive",
        filtered,
        key=select_key,
        label_visibility="collapsed",
    )
    st.session_state["selected_drive"] = selected
    truncated = len(matches) > len(filtered)
    suffix = f" · showing the {len(filtered):,} riskiest" if truncated else ""
    st.caption(
        f"{len(matches):,} at-risk drive{'s' if len(matches) != 1 else ''}, riskiest first{suffix}"
    )
    return selected


def render_prediction(context: dict[str, Any], compact: bool = False) -> None:
    prediction = context.get("prediction", {})
    tier = str(prediction.get("risk_tier") or context.get("risk_tier") or "UNKNOWN").upper()
    score = float(prediction.get("risk_score", context.get("hybrid_score", 0.0)))
    urgency = prediction.get("fleet_urgency_pct")
    as_of = str(prediction.get("as_of", context.get("date")) or "unknown")[:10]
    top_driver = prediction.get("top_driver_feature")
    tone = {"HIGH": "metric-high", "MEDIUM": "metric-medium", "LOW": "metric-low"}.get(tier, "")

    cols = st.columns(4, gap="medium")
    with cols[0]:
        metric_card("Risk tier", tier.title(), f"risk score {score:.3f}", tone)
    with cols[1]:
        metric_card("Urgency", "—" if urgency is None else f"{float(urgency):.0f}%",
                    "expected to fail sooner than this share of the fleet")
    with cols[2]:
        metric_card("Main warning sign", friendly_feature(top_driver) if top_driver else "—",
                    str(prediction.get("top_driver_direction") or ""))
    with cols[3]:
        metric_card("Drive", str(context.get("drive_model", "UNKNOWN")), f"last reading {as_of}")
    score_bar(score, tier)

    if not compact:
        panel(
            "Why the model flagged it",
            f'<div class="panel-copy">{esc(context.get("root_cause", "No explanation available."))}</div>'
            f'<div class="panel-copy" style="margin-top:.6rem"><strong>Suggested check:</strong> '
            f'{esc(context.get("recommended_action", "Continue standard monitoring."))}</div>',
        )


def model_description(results_dir: str) -> str:
    """Name the scoring model; a deployment dir records it in deployment.json."""
    path = Path(results_dir) / "deployment.json"
    if not path.exists():
        return "LightGBM, 5-model ensemble"
    info = json.loads(path.read_text())
    return f"LightGBM, 5-model ensemble, trained on data up to {info['train_window'][1]}"


def page_header(kicker: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="kicker">{esc(kicker)}</div><h2 class="page-title">{esc(title)}</h2>'
        + (f'<div class="page-subtitle">{esc(subtitle)}</div>' if subtitle else ""),
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="section-title">{esc(title)}</div>'
        + (f'<div class="section-sub">{esc(subtitle)}</div>' if subtitle else ""),
        unsafe_allow_html=True,
    )


def render_overview(
    results_dir: str,
    overview: dict[str, int],
    status: dict[str, Any],
    source_version: str = "",
) -> None:
    last = str(status.get("last_date") or "")[:10]
    page_header("Fleet overview", "Fleet risk today",
                f"Each drive's latest assessment{' on ' + last if last else ''}.")

    total = max(overview["total"], 1)
    cols = st.columns(4, gap="medium")
    with cols[0]:
        metric_card("Drives monitored", f"{overview['total']:,}", "latest assessment per drive")
    with cols[1]:
        metric_card("HIGH risk", f"{overview['HIGH']:,}",
                    f"{overview['HIGH'] / total:.1%} of fleet · replace soon", "metric-high")
    with cols[2]:
        metric_card("MEDIUM risk", f"{overview['MEDIUM']:,}",
                    f"{overview['MEDIUM'] / total:.1%} of fleet · watch closely", "metric-medium")
    with cols[3]:
        metric_card("LOW risk", f"{overview['LOW']:,}",
                    f"{overview['LOW'] / total:.1%} of fleet · routine", "metric-low")

    policy = alert_policy(results_dir)
    if policy and policy.get("rule") == "daily_top_k":
        render_alert_queue(results_dir, policy, source_version)
    else:
        render_tier_queue(results_dir, source_version)


def render_model_health_page(results_dir: str, tier_accuracy: pd.DataFrame, metrics: pd.DataFrame) -> None:
    page_header("Model health", "Is the model still working?",
                "Accuracy on held-out data, drift checks, automatic retraining and the nightly run.")
    view = st.segmented_control(
        "Section", ["Performance", "Drift monitor", "Retraining", "Nightly run"],
        default="Performance", key="health_view", label_visibility="collapsed",
    ) or "Performance"
    if view == "Performance":
        render_model_health_section(results_dir, tier_accuracy, metrics)
    elif view == "Drift monitor":
        render_drift_panel(results_dir)
    elif view == "Retraining":
        render_retrain_panel()
    else:
        render_daily_run_panel()


def render_drift_panel(results_dir: str) -> None:
    """Drift monitor (33_drift_monitor.py): the deployed model against its own
    validation period."""
    info_path = Path(results_dir) / "drift.json"
    monthly_path = Path(results_dir) / "drift_monthly.csv"
    if not (info_path.exists() and monthly_path.exists()):
        return
    info = json.loads(info_path.read_text())
    deployed = info["deployed"]
    monthly = pd.read_csv(monthly_path)
    latest = monthly.iloc[-1]
    labelled = monthly.dropna(subset=["auprc_ratio"])
    lim = deployed["limits"]

    section("Drift monitor", "Checks every month whether the fleet still looks like the data the model was built on.")
    style = {"RETRAIN": "metric-high", "WARN": "metric-medium", "OK": "metric-low"}[latest["status"]]
    cols = st.columns(4, gap="medium")
    with cols[0]:
        metric_card("Status", str(latest["status"]), f"month {latest['month']}", style)
    with cols[1]:
        metric_card("Alert volume", f"{latest['alert_ratio']:.2f}×",
                    f"vs validation · retrain at {lim['RETRAIN']['alert_ratio']:.2f}×")
    with cols[2]:
        metric_card("Score shift (PSI)", f"{latest['psi']:.3f}",
                    f"warn {lim['WARN']['psi']:.2f} · retrain {lim['RETRAIN']['psi']:.2f}")
    with cols[3]:
        if labelled.empty:
            metric_card("AUPRC", "—", "labels arrive 14 days late")
        else:
            last = labelled.iloc[-1]
            metric_card("AUPRC, last 3 months", f"{last['auprc_ratio']:.2f}×",
                        f"to {last['month']} vs validation · retrain at {lim['RETRAIN']['auprc_ratio']:.2f}×")
    level = latest["status"]
    if level != "OK":
        lv = lim[level]
        reasons = [label for label, hit in (
            (f"alert volume {latest['alert_ratio']:.2f}×", latest["alert_ratio"] >= lv["alert_ratio"]),
            (f"score shift PSI {latest['psi']:.3f}", latest["psi"] >= lv["psi"]),
            (f"3-month AUPRC {latest['auprc_ratio']:.2f}×",
             pd.notna(latest["auprc_ratio"]) and latest["auprc_ratio"] <= lv["auprc_ratio"]),
        ) if hit]
        ranking_ok = pd.notna(latest["auprc_ratio"]) and latest["auprc_ratio"] > lim["WARN"]["auprc_ratio"]
        note = (" Accuracy has not dropped yet, so this is an early warning; the daily queue size "
                "stays fixed meanwhile." if ranking_ok else "")
        (st.error if level == "RETRAIN" else st.warning)(
            f"{level}: triggered by {', '.join(reasons)}.{note}"
        )
    chart = monthly.set_index("month")[["alert_ratio", "auprc_ratio"]].rename(
        columns={"alert_ratio": "Alert volume", "auprc_ratio": "AUPRC"})
    # columns sort alphabetically (AUPRC, Alert volume); same blue/orange pair as the paper's Fig. 2
    st.line_chart(chart, height=220, y_label="× validation", color=["#2a78d6", "#eb6834"])
    st.caption("Alert volume and score shift are known immediately; AUPRC needs 14 days for failures "
               "to be confirmed. A RETRAIN status starts automatic retraining (see Retraining).")
    with st.expander("Monthly values"):
        st.dataframe(
            monthly.rename(columns={"month": "Month", "alert_ratio": "Alert volume ×", "psi": "Score shift (PSI)",
                                    "auprc_ratio": "AUPRC ×", "status": "Status"}),
            hide_index=True, width="stretch")


AUTORETRAIN_DIR = Path("results_autoretrain")


def render_retrain_panel() -> None:
    """Automatic retraining (43_auto_retrain.py): drift trigger -> retrain -> quality gate ->
    promotion request that waits for operator approval."""
    req_path = AUTORETRAIN_DIR / "promotion_request.json"
    if not req_path.exists():
        return
    req = json.loads(req_path.read_text())
    replay_path = AUTORETRAIN_DIR / "replay.json"
    replay = json.loads(replay_path.read_text()) if replay_path.exists() else None

    section("Automatic retraining", "When drift is detected, the model retrains itself on newer data, "
            "is tested, and waits for a person to approve it.")
    status = req["status"]
    style = {"PROMOTE_PENDING_APPROVAL": "metric-medium", "APPROVED_DEPLOYED": "metric-low",
             "REJECTED_KEEP_CHAMPION": "metric-high"}.get(status, "")
    label = {"PROMOTE_PENDING_APPROVAL": "Awaiting approval", "APPROVED_DEPLOYED": "Approved",
             "REJECTED_KEEP_CHAMPION": "Rejected"}.get(status, status)
    cols = st.columns(4, gap="medium")
    with cols[0]:
        metric_card("Promotion", label, f"triggered by RETRAIN in {req['retrain_month']}", style)
    with cols[1]:
        metric_card("Retrained on", f"{req['train_rows']:,} rows",
                    f"{req['new_rows']:,} newly labelled · data to {req['train_end']}")
    with cols[2]:
        metric_card("Quality gate AUPRC", f"{req['gate_auprc_challenger']:.3f}",
                    f"current model {req['gate_auprc_champion']:.3f} · {req['gate'][0]} to {req['gate'][1]}")
    with cols[3]:
        metric_card("New alert threshold", f"{req['challenger_threshold']:.3f}",
                    "restores the planned alert volume")

    if replay:
        ch, nw = replay["champion_at_0.73"], replay["challenger_at_recalibrated"]
        st.dataframe(pd.DataFrame({
            "Measure (after the trigger, " + " to ".join(replay["window"]) + ")":
                ["Drive-day AUPRC", "Alert volume vs plan", "Alert precision", "Recall"],
            "Current model": [f"{replay['auprc_champion']:.4f}", f"{ch['alert_ratio']:.2f}×",
                              f"{ch['precision']:.1%}", f"{ch['recall']:.1%}"],
            "Retrained model": [f"{replay['auprc_challenger']:.4f}", f"{nw['alert_ratio']:.2f}×",
                                f"{nw['precision']:.1%}", f"{nw['recall']:.1%}"],
        }), hide_index=True, width="stretch")

    if status == "PROMOTE_PENDING_APPROVAL":
        st.warning("The retrained model passed the quality gate. It is not used until an operator approves it.",
                   icon="⏸️")
        if st.button("Approve and deploy retrained model", type="primary"):
            req["status"] = "APPROVED_DEPLOYED"
            req["approved_at"] = pd.Timestamp.now().isoformat(timespec="seconds")
            req_path.write_text(json.dumps(req, indent=2))
            (AUTORETRAIN_DIR / "deployed_model.json").write_text(json.dumps(
                {"model_dir": "models_autoretrain", "threshold": req["challenger_threshold"],
                 "approved_at": req["approved_at"]}, indent=2))
            st.rerun()
    elif status == "APPROVED_DEPLOYED":
        st.success(f"Approved by the operator at {req.get('approved_at', 'unknown time')}; "
                   "the retrained model is the deployed model.", icon="✅")
        if st.button("Undo approval (demo reset)"):
            req["status"] = "PROMOTE_PENDING_APPROVAL"
            req.pop("approved_at", None)
            req_path.write_text(json.dumps(req, indent=2))
            (AUTORETRAIN_DIR / "deployed_model.json").unlink(missing_ok=True)
            st.rerun()
    else:
        st.error("The retrained model failed the quality gate; the current model stays.")
    st.caption("Steps: drift monitor says RETRAIN → retrain on the newest labelled data → quality check on "
               "the last labelled days → new alert threshold → a person approves.")


DAILY_DIR = Path("results_daily")


def render_daily_run_panel() -> None:
    """Latest nightly scoring run (score_day.py): one day of raw SMART data -> alert queue."""
    latest = DAILY_DIR / "latest.json"
    if not latest.exists():
        return
    day = json.loads(latest.read_text())["date"]
    summ_path, queue_path = DAILY_DIR / day / "summary.json", DAILY_DIR / day / "queue.csv"
    if not summ_path.exists() or not queue_path.exists():
        return
    s = json.loads(summ_path.read_text())
    section("Nightly run", "One day of raw SMART data scored end to end, as it would run every night.")
    cols = st.columns(4, gap="medium")
    ratio = s["alert_ratio_vs_plan"]
    with cols[0]:
        model_name = "current model" if s["model"] == "shipped" else s["model"]
        metric_card("Scored day", s["date"], f"{s['drives_scored']:,} drives · {model_name}")
    with cols[1]:
        metric_card("HIGH / MEDIUM", f"{s['tiers']['HIGH']:,} / {s['tiers']['MEDIUM']:,}",
                    f"{s['tiers']['LOW']:,} LOW", "metric-high" if s["tiers"]["HIGH"] else "")
    with cols[2]:
        metric_card("Alerts at threshold", f"{s['alerts_at_threshold']:,}",
                    f"threshold {s['alert_threshold']:.3f} · {ratio:.2f}× plan",
                    "metric-medium" if ratio >= 1.10 else "metric-low")
    with cols[3]:
        metric_card("Run time", f"{s['total_seconds'] / 60:.1f} min", "whole fleet, one laptop")
    q = pd.read_csv(queue_path)
    top = q.head(50).assign(top_driver=q["top_driver"].head(50).map(friendly_feature))
    top = top[["rank", "serial_number", "model", "score", "tier", "urgency_pct", "top_driver", "action"]].rename(
        columns={"rank": "Rank", "serial_number": "Drive", "model": "Drive model", "score": "Risk score",
                 "tier": "Tier", "urgency_pct": "Urgency", "top_driver": "Main warning sign",
                 "action": "Suggested check"})
    st.dataframe(top, hide_index=True, width="stretch", height=400, column_config={
        "Rank": st.column_config.NumberColumn(width="small"),
        "Risk score": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0),
        "Urgency": st.column_config.NumberColumn(format="%.0f%%"),
    })
    st.caption(f"Top 50 of the {len(q):,} drives in that day's queue, with the main warning sign and the "
               "suggested check for each.")


def render_tier_queue(results_dir: str, source_version: str) -> None:
    section("At-risk drives", "Highest risk scores first. Open a drive in Drive explorer for details.")
    queue = get_flagged_drives_preview(results_dir, limit=50, source_version=source_version)
    if queue.empty:
        st.success("No HIGH or MEDIUM drives in the current queue.")
    else:
        display = queue.rename(
            columns={
                "serial_number": "Drive",
                "date": "As of",
                "risk_score": "Risk score",
                "risk_tier": "Tier",
                "fleet_urgency_pct": "Fleet urgency (%)",
                "observation_age_days": "Age (days)",
            }
        )
        display["As of"] = pd.to_datetime(display["As of"], errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
        st.dataframe(
            display,
            hide_index=True,
            width="stretch",
            height=420,
            column_config={
                "Risk score": st.column_config.NumberColumn(format="%.3f"),
                "Fleet urgency (%)": st.column_config.NumberColumn(
                    format="%.0f",
                    help="Share of the fleet expected to outlive this drive; not a day count.",
                ),
                "Age (days)": st.column_config.NumberColumn(format="%d"),
            },
        )
        max_age = pd.to_numeric(display["Age (days)"], errors="coerce").max()
        if pd.notna(max_age) and float(max_age) > 30:
            st.caption(
                "Age is relative to the latest assessment date; older rows are "
                "last-known retrospective results, not live telemetry."
            )


def _json(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def render_model_health_section(results_dir: str, tier_accuracy: pd.DataFrame, metrics: pd.DataFrame) -> None:
    if metrics.empty:
        st.info("Model metrics are not available yet.")
        return
    row = metrics.iloc[0]
    auprc = float(row["test_auprc"])
    prevalence = None
    if not tier_accuracy.empty and {"total_drives", "true_failures_in_tier_alone"} <= set(tier_accuracy):
        prevalence = tier_accuracy["true_failures_in_tier_alone"].sum() / tier_accuracy["total_drives"].sum()
    tiers = _json("results_tiers2026/results.json")
    q3 = _json("results_q3_2026/results.json")
    holdout = Path("results_drive_holdout/summary_mean_sd.csv")

    section("Held-out test", "January to June 2026 — data the model never saw during training or tuning.")
    cols = st.columns(3, gap="medium")
    with cols[0]:
        metric_card("AUPRC", f"{auprc:.3f}",
                    f"{auprc / prevalence:.0f}× better than random" if prevalence else "held-out test")
    with cols[1]:
        if tiers:
            metric_card("Failing drives flagged", f"{tiers['test']['R80']['failing_drive_capture']:.1%}",
                        "placed in HIGH or MEDIUM before failing", "metric-low")
    with cols[2]:
        metric_card("ROC-AUC", f"{float(row['test_roc_auc']):.3f}", "ranking quality, drive-days")

    if q3 or holdout.exists():
        section("Robustness checks", "The same model, tested where it could have broken.")
        cols = st.columns(3, gap="medium")
        if q3:
            with cols[0]:
                metric_card("New data · Jul–Sep 2026", f"{q3['auprc_p_A']:.3f}",
                            f"{q3['lift_p_A']:.0f}× better than random")
            with cols[1]:
                metric_card("Failing drives flagged · Q3", f"{q3['high_med_capture']:.1%}",
                            "HIGH or MEDIUM before failing", "metric-low")
        if holdout.exists():
            h = pd.read_csv(holdout, header=[0, 1], index_col=0)
            with cols[2]:
                metric_card("Drives never seen in training", f"{h.loc['unseen', ('auprc', 'mean')]:.3f}",
                            f"vs {h.loc['seen', ('auprc', 'mean')]:.3f} for seen drives (5-fold)")
    st.caption(f"Model: {model_description(results_dir)}. AUPRC is the main measure because failures are rare "
               "(about 1 drive-day in 2,000).")


def render_explorer(
    results_dir: str, options: list[str], source_version: str = ""
) -> None:
    page_header("Drive explorer", "Why is this drive at risk?",
                "Pick an at-risk drive to see its risk, its main warning sign and the suggested check.")
    selected = render_drive_picker("explorer", options)
    if not selected:
        return
    try:
        with st.spinner("Loading the latest prediction...", show_time=True):
            context = get_drive_context_cached(
                results_dir, selected, source_version
            )
    except Exception as exc:
        st.error(f"Could not load drive {selected}: {exc}")
        return

    render_prediction(context)
    st.caption("The warning sign comes from SHAP: the feature that pushed this drive's risk up the most.")


def render_trace(trace: list[dict[str, Any]]) -> None:
    if not trace:
        st.caption("The agent returned without calling a tool.")
        return
    for step in trace:
        tool = step.get("tool", "tool")
        with st.expander(f"{step.get('turn', '')} · {tool}"):
            st.json({"input": step.get("input", {}), "output": step.get("output", {})})


def render_agent_workspace(
    results_dir: str, options: list[str], source_version: str = ""
) -> None:
    page_header("Agent workspace", "From prediction to a maintenance ticket",
                "The agent checks spare parts and technician availability, then drafts a ticket. "
                "It cannot change the prediction, and nothing happens until a person approves.")
    selected = render_drive_picker("agent", options)
    if not selected:
        return
    try:
        with st.spinner("Loading prediction...", show_time=True):
            context = get_drive_context_cached(
                results_dir, selected, source_version
            )
    except Exception as exc:
        st.error(f"Could not load drive {selected}: {exc}")
        return

    render_prediction(context)
    with st.container(border=True):
        has_key = _AGENT.live_provider() is not None
        mode_label = st.radio(
            "Agent mode",
            ["Simulation", "Live agent"],
            horizontal=True,
            key="agent_mode",
            help="Simulation follows fixed rules and needs no internet. Live agent uses a language model "
            "and needs an API key.",
        )
        if mode_label == "Live agent" and not has_key:
            st.warning("No API key is configured, so the live agent is unavailable. Use Simulation.")
        if mode_label == "Live agent" and has_key:
            st.caption(f"Live model: {_AGENT.live_provider()} / {_AGENT.live_model()}")
        st.caption("Spare-parts, scheduling and ticket systems are simulated; nothing outside this app is changed.")

    dry_run = mode_label == "Simulation"
    model = _AGENT.live_model() if not dry_run and has_key else None
    prediction_version = (
        f"{context.get('prediction', {}).get('as_of')}:"
        f"{float(context.get('prediction', {}).get('risk_score', 0.0)):.6f}"
    )
    cache_version = f"{source_version}|{prediction_version}"
    if st.button("Run action agent", type="primary", width="stretch"):
        if not dry_run and not has_key:
            st.error("The live agent needs an API key; use Simulation.")
        else:
            result_key = (selected, dry_run, model, cache_version)
            try:
                with st.spinner("The agent is checking parts and technicians...", show_time=True):
                    if dry_run:
                        result = run_simulation_cached(
                            results_dir, selected, cache_version
                        )
                    else:
                        result = run_agent_cached(
                            results_dir, selected, dry_run, model, cache_version
                        )
                st.session_state["agent_result_key"] = result_key
                st.session_state["agent_result"] = result
            except Exception as exc:
                st.session_state.pop("agent_result", None)
                st.session_state.pop("agent_result_key", None)
                st.error(f"Agent run failed: {exc}")

    result_key = st.session_state.get("agent_result_key")
    result = st.session_state.get("agent_result")
    if not result or result_key != (selected, dry_run, model, cache_version):
        st.info("Run the action agent to draft a maintenance ticket for this drive.")
        return

    decision = result.get("decision", {})
    if result.get("status") != "complete":
        st.warning(f"Agent run ended with status: {result.get('status', 'unknown')}.")
    section("Agent decision")
    priority = str(decision.get("priority", "—")).upper()
    a1, a2, a3 = st.columns(3, gap="medium")
    with a1:
        metric_card("Priority", priority.title(), "",
                    {"HIGH": "metric-high", "MEDIUM": "metric-medium", "LOW": "metric-low"}.get(priority, ""))
    with a2:
        metric_card("Mode", str(result.get("mode", "—")).replace("_", " ").title(), "")
    with a3:
        metric_card("Checks run", str(len(result.get("tool_trace", []))), "tool calls by the agent")
    panel("Recommended response",
          f'<div class="panel-copy">{esc(result.get("summary", "No summary available."))}</div>')

    if result.get("ticket"):
        t = result["ticket"]
        section("Draft maintenance ticket")
        parts = t.get("parts_available")
        fields = ["Ticket", "Drive", "Drive model", "Priority", "Suggested action"]
        values = [t.get("ticket_id"), t.get("serial_number"), t.get("drive_model"), t.get("priority"),
                  t.get("recommended_action")]
        if t.get("model_rule_action"):
            # The rule-table action for this drive, kept beside the agent's wording so the
            # operator can see any difference before approving.
            fields.append("Rule-based action")
            values.append(t.get("model_rule_action"))
        fields += ["Technician slot", "Spare part"]
        values += [t.get("technician_slot") or "—",
                   "—" if parts is None else ("in stock" if parts else "not in stock")]
        st.dataframe(pd.DataFrame({"Field": fields, "Value": values}), hide_index=True, width="stretch")
        st.caption("The suggested action is a proposal. A person approves it, and the technician "
                   "records the action actually taken when the work order is closed.")
        render_ticket_decision(result)
    with st.expander("Agent steps (tool calls)"):
        render_trace(result.get("tool_trace", []))


TICKET_BADGE = {"draft": "⏸️ Draft, waiting for approval", "approved": "✅ Approved work order",
                "rejected": "✖️ Rejected", "done": "✔️ Done"}


def render_ticket_decision(result: dict[str, Any]) -> None:
    """Save the agent's draft to the ticket store and let a named operator approve or reject it."""
    try:
        stored = TICKETS.save_draft(result["ticket"], str(result.get("mode", "")),
                                    str(result.get("decision_source", "")))
    except Exception as exc:
        st.error(f"Ticket store unavailable: {exc}")
        return
    tid = stored["ticket_id"]
    st.markdown(f"**Status:** {TICKET_BADGE.get(stored['status'], stored['status'])}")
    if stored["status"] != "draft":
        st.caption(f"Decided by {stored['decided_by']} at {stored['decided_at']}"
                   + (f" · note: {stored['decision_note']}" if stored.get("decision_note") else "")
                   + ".")
        if stored.get("action_taken"):
            st.markdown(f"**Action taken:** {esc(stored['action_taken'])}<br>"
                        f"<span style='opacity:.7'>closed by {esc(stored.get('closed_by') or '—')} "
                        f"at {esc(stored.get('closed_at') or '—')}</span>", unsafe_allow_html=True)
        return
    with st.form(f"decide_{tid}", border=True):
        c1, c2 = st.columns([1, 2])
        approver = c1.text_input("Operator name", key=f"approver_{tid}")
        note = c2.text_input("Note (optional)", key=f"note_{tid}")
        b1, b2 = st.columns(2)
        approve = b1.form_submit_button("Approve as work order", type="primary", width="stretch")
        reject = b2.form_submit_button("Reject", width="stretch")
    if approve or reject:
        try:
            TICKETS.decide(tid, "approve" if approve else "reject", approver, note)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))


def render_work_orders() -> None:
    page_header("Work orders", "Maintenance tickets",
                "Drafts come from the action agent. Only a named person can approve or reject them, "
                "and every change is logged.")
    tickets = TICKETS.list_tickets()
    counts = {s: sum(t["status"] == s for t in tickets) for s in TICKETS.STATUSES}
    cols = st.columns(4, gap="medium")
    for col, s in zip(cols, TICKETS.STATUSES):
        with col:
            metric_card(s.title(), f"{counts[s]:,}", "tickets")
    if not tickets:
        st.info("No tickets yet. Run the action agent on a drive in the Agent workspace to draft one.")
        return
    st.markdown('<div style="height:.6rem"></div>', unsafe_allow_html=True)
    status = st.segmented_control("Show", ["All", *[x.title() for x in TICKETS.STATUSES]], default="All",
                                  key="wo_filter", label_visibility="collapsed") or "All"
    shown = [t for t in tickets if status == "All" or t["status"] == status.lower()]
    if not shown:
        st.caption("No tickets with this status.")
    else:
        view = pd.DataFrame(shown).reindex(columns=[
            "ticket_id", "status", "priority", "drive_model", "recommended_action", "action_taken",
            "technician_slot", "decided_by", "closed_by", "updated_at"])
        view["status"] = view["status"].str.title()
        view["action_taken"] = view["action_taken"].fillna("—")
        view["closed_by"] = view["closed_by"].fillna("—")
        st.dataframe(view.rename(columns={
            "ticket_id": "Ticket", "status": "Status", "priority": "Priority", "drive_model": "Drive model",
            "recommended_action": "Suggested action", "action_taken": "Action taken",
            "technician_slot": "Technician slot", "decided_by": "Approved / rejected by",
            "closed_by": "Closed by", "updated_at": "Last change"}), hide_index=True, width="stretch")

    approved = [t["ticket_id"] for t in tickets if t["status"] == "approved"]
    if approved:
        with st.form("close_wo", border=True):
            st.markdown('<div class="panel-title">Close a completed work order</div>', unsafe_allow_html=True)
            c1, c2 = st.columns([2, 1])
            tid = c1.selectbox("Approved work order", approved)
            who = c2.text_input("Technician name")
            taken = st.text_area("Action actually taken",
                                 placeholder="e.g. Replaced the drive with a spare of the same model; "
                                             "RAID rebuild completed.", height=80)
            if st.form_submit_button("Mark done"):
                try:
                    TICKETS.decide(tid, "close", who, action_taken=taken)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    with st.expander("Audit log"):
        log = pd.DataFrame(TICKETS.events()).iloc[::-1]
        st.dataframe(log[["at", "ticket_id", "actor", "event", "note"]].rename(columns={
            "at": "Time", "ticket_id": "Ticket", "actor": "Who", "event": "What", "note": "Note"}),
            hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Application shell
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    st.set_page_config(
        page_title="HDD Risk Control Room",
        page_icon="💽",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        st.error(f"Results directory '{results_dir}' was not found. Run Stages 6-12 first.")
        st.stop()
    if not (results_dir / "dashboard.duckdb").exists():
        st.error(
            "The indexed dashboard data is missing. Run "
            "`python build_dashboard_db.py --results_dir results` once, then reload."
        )
        st.stop()

    try:
        source_version = _source_signature(results_dir)
        status = serving_status(args.results_dir, source_version)
        overview = fleet_overview(args.results_dir, source_version)
        tier_accuracy, metrics, lgbm_metrics = load_small_tables(
            args.results_dir, source_version
        )
        at_risk = at_risk_drive_list(args.results_dir, source_version)
    except Exception as exc:
        st.error(f"Serving data could not be loaded: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown('<div class="brand">HDD<span> RISK</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="brand-sub">Predictive maintenance control room</div>',
                    unsafe_allow_html=True)
        page = st.radio(
            "Workspace",
            ["Fleet overview", "Model health", "Drive explorer", "Agent workspace", "Work orders"],
            key="workspace",
            label_visibility="collapsed",
        )
        st.divider()
        last = str(status.get("last_date") or "unknown")[:10]
        st.markdown(
            f'<div class="side-stat"><span>Data as of</span><b>{esc(last)}</b></div>'
            f'<div class="side-stat"><span>Drives at risk</span><b>{len(at_risk):,}</b></div>',
            unsafe_allow_html=True,
        )
        if status.get("stale") is True:
            st.warning("Source data changed; rebuild the dashboard database.", icon="⚠️")
        st.divider()
        st.markdown(
            '<div class="side-flow">ML predicts the risk<br>→ the agent proposes an action<br>'
            '→ a person approves it</div>',
            unsafe_allow_html=True,
        )

    if page == "Fleet overview":
        render_overview(args.results_dir, overview, status, source_version)
    elif page == "Model health":
        render_model_health_page(args.results_dir, tier_accuracy, metrics)
    elif page == "Drive explorer":
        render_explorer(args.results_dir, at_risk, source_version)
    elif page == "Work orders":
        render_work_orders()
    else:
        render_agent_workspace(args.results_dir, at_risk, source_version)


if __name__ == "__main__":
    main()
