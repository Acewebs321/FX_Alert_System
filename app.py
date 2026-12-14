import requests
import pandas as pd
import numpy as np
import time
import os
import csv
import json
import tempfile

import threading
import sqlite3
import joblib
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from collections import deque
from flask import Flask, jsonify, request, render_template_string, send_file

try:
    import fcntl  # POSIX file lock (best effort; falls back to thread lock)
except ImportError:  # pragma: no cover
    fcntl = None



# ==============================
# CREDENTIAL PLACEHOLDERS
# ==============================
# Replace the placeholder strings below or export the matching environment variables.
OANDA_TOKEN = os.getenv("OANDA_TOKEN", "56c3289f164a1a64b30de44241b6ec5a-4aa1d8f08ad01339e4ee2f4d6be3d7c9")
OANDA_URL = "https://api-fxpractice.oanda.com"
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "8641583463:AAGrsLR0Xmf-fOd3FXafjC8lbqUiqCasZGM")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "1110417286")
# Both pairs are scanned independently with their own ML model when available.

app_state = {
    "symbol": "EUR_JPY",
    "oanda_health": "Waiting...", "telegram_health": "Waiting...",
    "scanner_status": "Starting up...", "m5_trend": "Unknown",
    "ml_status": "Checking model...", "todays_news": [], "pairs": {}
}

AVAILABLE_PAIRS = ["EUR_JPY", "GBP_JPY"]
SCAN_INTERVAL = 20
FVG_LOOKBACK = 10
M3_SMA_PERIOD = 20
M5_SMA_PERIOD = 50
FVG_LOOKAHEAD = 10
M5_CACHE_SECONDS = 60
M5_MAX_STALENESS_MINUTES = 12
LONDON_TZ = ZoneInfo("Europe/London")

# M5 fractal configuration — must match training exactly
M5_FRACTAL_BARS = 3

MAX_SETUP_AGE_SECONDS = 30 * 60
DEDUP_TTL_SECONDS = 2 * 60 * 60
DB_CLEANUP_INTERVAL_SECONDS = 5 * 60
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
ALERT_DB_PATH = os.path.join(BASE_DIR, "alert_deduplication.sqlite3")
REVISIT_LOG_FILE = os.path.join(BASE_DIR, "live_revisit_log.csv")
REVISIT_LOG_LOCK_FILE = REVISIT_LOG_FILE + ".lock"

# v4: added M5_Next_Swing_Level, M5_Next_Swing_Dist_Pips, M5_Next_Swing_Dist_ATR, Has_Unbroken_M5_Swing
REVISIT_LOG_COLUMNS = [
    "Setup ID", "Alert Time (UTC)", "Symbol", "Direction", "FVG Type",
    "FVG Bottom", "FVG Top", "ML Prob", "Raw Model Probability",
    "Signal Tier", "FVG Revisited", "Time Taken (Mins)",
    "Crossing Close Time (UTC)", "FVG Close Time (UTC)", "ATR14", "M5 Close",
    "M5 Trend At Alert", "Bundle Version", "Feature Version",
    "Raw_xgboost", "Raw_random_forest", "Raw_extra_trees", "Raw_logreg",
    "Raw Stack Score", "Delivery Latency (Secs)", "Revisited (0/1)",
    "Wait_After_Cross_Mins", "FVG_to_Cross_Mins", "Total_Setup_Mins",
    "Dist_in_ATR", "Gap_in_ATR", "Wick_in_ATR", "SMA20_Slope_ATR",
    "RSI_Exhaustion", "SMA_3m_20_50_Pct", "SMA_3m20_5m50_Pct",
    "SMA_3m50_5m50_Pct", "SMA_3m_20_50_ATR", "SMA_3m20_5m50_ATR",
    "Gap_to_3mSpread_Log", "Gap_to_5mSpread_Log",
    "M5_Trend_Strength_ATR", "M5_Slope_ATR", "Dist_to_Gap", "Far_Edge_ATR",
    "FVG_Impulse_ATR", "ATR_Regime", "ATR_Frac_Price", "Body_ATR", "Range_ATR",
    "Close_Loc", "Disp5_ATR", "Hour_Sin", "Hour_Cos", "Mins_Since_London_Open",
    "DayOfWeek", "LondonNY_Overlap", "Trend_Bullish",
    "FVG GAP", "3min 20 SMA", "3min 50 SMA", "5min 50 SMA",
    "Trend", "Selected Model", "ML Status",
    # v4 additions
    "M5_Next_Swing_Level", "M5_Next_Swing_Dist_Pips",
    "M5_Next_Swing_Dist_ATR", "Has_Unbroken_M5_Swing",
]

tracked_alerts = []
tracked_lock = threading.Lock()
revisit_log_lock = threading.Lock()
state_lock = threading.RLock()

MODEL_FILENAMES = {
    "EUR_JPY": ["fvg_revisit_model_EUR_JPY.joblib", "fvg_revisit_model.joblib"],
    "GBP_JPY": ["fvg_revisit_model_GBP_JPY.joblib"]
}
MODEL_PATHS = {
    pair: [os.path.join(MODEL_DIR, f) for f in files] + [os.path.join(BASE_DIR, f) for f in files]
    for pair, files in MODEL_FILENAMES.items()
}

# v4 ensemble feature schema — must be 100% identical to training FEATURE_COLS
FEATURE_COLS = [
    "Wait_After_Cross_Mins", "FVG_to_Cross_Mins", "Total_Setup_Mins",
    "Dist_in_ATR", "Gap_in_ATR", "Wick_in_ATR", "SMA20_Slope_ATR", "RSI_Exhaustion",
    "SMA_3m_20_50_Pct", "SMA_3m20_5m50_Pct", "SMA_3m50_5m50_Pct",
    "SMA_3m_20_50_ATR", "SMA_3m20_5m50_ATR",
    "Gap_to_3mSpread_Log", "Gap_to_5mSpread_Log",
    "M5_Trend_Strength_ATR", "M5_Slope_ATR",
    "Dist_to_Gap", "Far_Edge_ATR", "FVG_Impulse_ATR",
    "ATR_Regime", "ATR_Frac_Price",
    "Body_ATR", "Range_ATR", "Close_Loc", "Disp5_ATR",
    "Hour_Sin", "Hour_Cos", "Mins_Since_London_Open", "DayOfWeek", "LondonNY_Overlap",
    "Trend_Bullish",
    # v4: M5 fractal swing features (same order as training)
    "M5_Next_Swing_Dist_ATR", "Has_Unbroken_M5_Swing",
]

EXPECTED_FEATURE_VERSION = "v4_ens"
EXPECTED_BUNDLE_VERSION = 3
MEMBER_NAMES = ["xgboost", "random_forest", "extra_trees", "logreg"]
UK_SESSION_START_HOUR = 7

news_cache = {"timestamp": None, "data": []}
pending_crossings = {pair: {} for pair in AVAILABLE_PAIRS}
last_processed_crossing = {pair: None for pair in AVAILABLE_PAIRS}
sending_setups = set()
alert_lock = threading.Lock()
m5_cache = {pair: {"timestamp": 0.0, "trend": None, "sma50": None, "close": None,
                   "slope": None, "frame": None} for pair in AVAILABLE_PAIRS}
ml_bundles = {pair: None for pair in AVAILABLE_PAIRS}
ml_bundle_mtimes = {pair: None for pair in AVAILABLE_PAIRS}
pair_status = {
    pair: {"oanda_health": "Waiting...", "scanner_status": "Starting up...",
           "m5_trend": "Unknown", "ml_status": "Checking model...",
           "last_candle": None, "last_alert": None}
    for pair in AVAILABLE_PAIRS
}
MAX_LOGS = 100
system_logs = deque(maxlen=MAX_LOGS)
app = Flask(__name__)


# ==============================
# LOGGING SYSTEM
# ==============================
def log_msg(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_msg = f"[{timestamp}] {msg}"
    print(formatted_msg, flush=True)
    system_logs.append(formatted_msg)


# ==============================
# ML MODEL LOADER & PREDICTOR
# ==============================
def _resolve_model_path(pair):
    for path in MODEL_PATHS.get(pair, []):
        if os.path.exists(path):
            return path
    return None


def _validate_bundle_schema(pair, bundle):
    """Strict parity checks against the v4 ensemble bundle (plain dict, no custom classes)."""
    if not isinstance(bundle, dict):
        raise ValueError("Bundle is not a plain dict.")
    if bundle.get("bundle_version") != EXPECTED_BUNDLE_VERSION:
        raise ValueError(f"Expected bundle_version={EXPECTED_BUNDLE_VERSION}, got {bundle.get('bundle_version')}.")
    if bundle.get("feature_version") != EXPECTED_FEATURE_VERSION:
        raise ValueError(f"Expected feature_version={EXPECTED_FEATURE_VERSION}, got {bundle.get('feature_version')}.")
    if bundle.get("symbol") != pair:
        raise ValueError(f"Bundle symbol mismatch: {bundle.get('symbol')}")
    if list(bundle.get("features", [])) != FEATURE_COLS:
        raise ValueError("Bundle feature names/order do not match live feature schema.")
    names = list(bundle.get("member_names", []))
    if names != MEMBER_NAMES:
        raise ValueError(f"Unexpected member names: {names}")
    members = bundle.get("members") or {}
    for n in names:
        if n not in members or not hasattr(members[n], "predict_proba"):
            raise ValueError(f"Member '{n}' missing or lacks predict_proba.")
    for key in ("scaler", "stacker", "calibrator", "cutoffs"):
        if bundle.get(key) is None:
            raise ValueError(f"Bundle is missing '{key}'.")
    for k in ("clip_lo", "clip_hi", "mean", "scale"):
        if k not in bundle["scaler"]:
            raise ValueError(f"Scaler missing '{k}'.")
    st = bundle["stacker"]
    if "coef" not in st or "intercept" not in st or len(np.asarray(st["coef"])) != len(names):
        raise ValueError("Stacker is malformed.")
    cal = bundle["calibrator"]
    if cal.get("kind") not in ("platt", "beta") or "coef" not in cal or "intercept" not in cal:
        raise ValueError("Calibrator is malformed.")
    for k in ("p30_cutoff", "p50_cutoff", "p70_cutoff", "p85_cutoff"):
        if bundle["cutoffs"].get(k) is None:
            raise ValueError(f"Missing cutoff {k}.")


def load_ml_models(force=False):
    """Load (or hot-reload on mtime change) the standalone plain-dict ensemble bundles."""
    for pair in AVAILABLE_PAIRS:
        path = _resolve_model_path(pair)
        if path is None:
            if ml_bundles[pair] is not None and force:
                ml_bundles[pair] = None
            continue
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        if not force and ml_bundles[pair] is not None and ml_bundle_mtimes[pair] == mtime:
            continue
        try:
            bundle = joblib.load(path)
            _validate_bundle_schema(pair, bundle)
            ml_bundles[pair] = bundle
            ml_bundle_mtimes[pair] = mtime
            log_msg(f"Loaded ML ensemble for {pair} from {path} "
                    f"(feature_version={bundle.get('feature_version')}).")
        except Exception as e:
            ml_bundles[pair] = None
            ml_bundle_mtimes[pair] = None
            log_msg(f"Error loading model for {pair} from {path}: {type(e).__name__}: {e}")
    update_ml_status_badge()


def update_ml_status_badge():
    for pair in AVAILABLE_PAIRS:
        pair_status[pair]["ml_status"] = (
            f"Loaded ({pair}) 🟢" if ml_bundles.get(pair) is not None
            else f"Model Unavailable ({pair}) 🟡"
        )
    app_state["ml_status"] = "Both pair models checked"


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def score_bundle(bundle, X_live):
    """Standalone scorer identical to training score_bundle. Returns (calibrated, stack, member_probs)."""
    Xv = X_live[bundle["features"]].to_numpy(dtype=float)
    if not np.isfinite(Xv).all():
        raise ValueError("Live setup contains missing/non-finite model features.")
    sc = bundle["scaler"]
    cols = []
    for n in bundle["member_names"]:
        m = bundle["members"][n]
        if n == "logreg":
            Xin = (np.clip(Xv, sc["clip_lo"], sc["clip_hi"]) - sc["mean"]) / sc["scale"]
        else:
            Xin = Xv
        cols.append(m.predict_proba(Xin)[:, 1])
    probs = np.column_stack(cols)
    st = bundle["stacker"]
    stack = _sigmoid(_logit(probs) @ np.asarray(st["coef"], dtype=float) + float(st["intercept"]))
    cal = bundle["calibrator"]
    s = np.clip(stack, 1e-6, 1 - 1e-6)
    if cal["kind"] == "platt":
        F = _logit(s).reshape(-1, 1)
    else:
        F = np.column_stack([np.log(s), -np.log(1 - s)])
    out = np.clip(_sigmoid(F @ np.asarray(cal["coef"], dtype=float) + float(cal["intercept"])), 1e-4, 1 - 1e-4)
    return out, stack, probs


# ===================================
# LIVE FVG REVISIT TRACKER & REPORT
# ===================================
class _FileLock:
    """Cross-process (POSIX) + cross-thread lock for the revisit CSV."""
    def __enter__(self):
        revisit_log_lock.acquire()
        self._fh = None
        if fcntl is not None:
            try:
                self._fh = open(REVISIT_LOG_LOCK_FILE, "a+")
                fcntl.flock(self._fh, fcntl.LOCK_EX)
            except OSError:
                self._fh = None
        return self

    def __exit__(self, *exc):
        try:
            if self._fh is not None:
                if fcntl is not None:
                    fcntl.flock(self._fh, fcntl.LOCK_UN)
                self._fh.close()
        finally:
            revisit_log_lock.release()
        return False


def _read_logged_setup_ids():
    ids = set()
    if os.path.exists(REVISIT_LOG_FILE) and os.path.getsize(REVISIT_LOG_FILE) > 0:
        with open(REVISIT_LOG_FILE, "r", newline="") as f:
            for row in csv.DictReader(f):
                sid = (row.get("Setup ID") or "").strip()
                if sid:
                    ids.add(sid)
    return ids


def _rewrite_log_with_current_header(existing_rows):
    """Atomically rewrite the CSV so all rows conform to REVISIT_LOG_COLUMNS."""
    fd, tmp_path = tempfile.mkstemp(prefix="revisit_", suffix=".csv", dir=BASE_DIR)
    try:
        with os.fdopen(fd, "w", newline="") as tmp:
            writer = csv.DictWriter(tmp, fieldnames=REVISIT_LOG_COLUMNS, extrasaction="ignore", restval="")
            writer.writeheader()
            for r in existing_rows:
                writer.writerow(r)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, REVISIT_LOG_FILE)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def log_revisit_outcome(record: dict):
    """Idempotent append keyed on Setup ID; migrates legacy headers atomically."""
    setup_id = str(record.get("Setup ID", "")).strip()
    with _FileLock():
        file_exists = os.path.exists(REVISIT_LOG_FILE) and os.path.getsize(REVISIT_LOG_FILE) > 0
        if file_exists:
            with open(REVISIT_LOG_FILE, "r", newline="") as f:
                reader = csv.DictReader(f)
                header = reader.fieldnames or []
                rows = list(reader)
            if setup_id and any((r.get("Setup ID") or "").strip() == setup_id for r in rows):
                return False
            if header != REVISIT_LOG_COLUMNS:
                rows.append(record)
                _rewrite_log_with_current_header(rows)
                return True
        with open(REVISIT_LOG_FILE, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=REVISIT_LOG_COLUMNS, extrasaction="ignore", restval="")
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)
            f.flush()
            os.fsync(f.fileno())
        return True


# ---- Tracked alert persistence (SQLite) ----
def initialise_tracked_db():
    with sqlite3.connect(ALERT_DB_PATH, timeout=10) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS tracked_alerts (
                setup_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                created_at REAL NOT NULL
            )
        """)
        connection.commit()


def _alert_to_payload(alert):
    def conv(v):
        if isinstance(v, pd.Timestamp):
            return {"__ts__": v.isoformat()}
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, float) and not np.isfinite(v):
            return {"__nan__": True}
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        return v
    return json.dumps(conv(alert))


def _payload_to_alert(payload):
    def conv(v):
        if isinstance(v, dict):
            if "__ts__" in v:
                return pd.Timestamp(v["__ts__"])
            if "__nan__" in v:
                return float("nan")
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, list):
            return [conv(x) for x in v]
        return v
    return conv(json.loads(payload))


def persist_tracked_alert(alert):
    try:
        with sqlite3.connect(ALERT_DB_PATH, timeout=10) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO tracked_alerts (setup_id, payload, created_at) VALUES (?, ?, ?)",
                (alert["setup_id"], _alert_to_payload(alert), time.time()))
            connection.commit()
    except Exception as exc:
        log_msg(f"Could not persist tracked alert: {type(exc).__name__}: {exc}")


def remove_persisted_tracked_alert(setup_id):
    try:
        with sqlite3.connect(ALERT_DB_PATH, timeout=10) as connection:
            connection.execute("DELETE FROM tracked_alerts WHERE setup_id = ?", (setup_id,))
            connection.commit()
    except Exception as exc:
        log_msg(f"Could not remove persisted tracked alert: {type(exc).__name__}: {exc}")


def restore_tracked_alerts():
    restored = 0
    try:
        with sqlite3.connect(ALERT_DB_PATH, timeout=10) as connection:
            rows = connection.execute("SELECT setup_id, payload FROM tracked_alerts").fetchall()
        with tracked_lock:
            existing = {a["setup_id"] for a in tracked_alerts}
            for setup_id, payload in rows:
                if setup_id in existing:
                    continue
                try:
                    alert = _payload_to_alert(payload)
                    alert["setup_id"] = setup_id
                    tracked_alerts.append(alert)
                    restored += 1
                except Exception as exc:
                    log_msg(f"Skipping unreadable tracked alert {setup_id}: {exc}")
        if restored:
            log_msg(f"Restored {restored} tracked alert(s) from SQLite.")
    except Exception as exc:
        log_msg(f"Could not restore tracked alerts: {type(exc).__name__}: {exc}")


def check_tracked_alerts():
    """Checks open alerts against OANDA M1 candles with explicit from/to windows."""
    with tracked_lock:
        alerts_snapshot = list(tracked_alerts)
    if not alerts_snapshot:
        return

    now_utc = pd.Timestamp.now(tz="UTC")
    closed_alerts = []

    for alert in alerts_snapshot:
        window_start = alert["alert_close_time"]
        # Wait until at least one M1 candle has had time to close after the alert
        if now_utc < window_start + pd.Timedelta(minutes=1):
            continue

        safe_now = now_utc - pd.Timedelta(seconds=5)
        window_end = min(alert["expires_at"] + pd.Timedelta(minutes=1), safe_now)
        completed_1m = get_oanda_candles_range("M1", window_start, window_end,
                                               symbol=alert["symbol"])
        if completed_1m.empty:
            continue
        completed_1m = completed_1m[completed_1m["Complete"]].sort_index()

        window = completed_1m.loc[
            (completed_1m.index >= alert["alert_close_time"]) &
            (completed_1m.index < alert["expires_at"])
        ]

        revisited = False
        revisit_mins = None

        for m1_time, row in window.iterrows():
            hit_bearish = alert["fvg_type"] == "Bearish FVG" and row["High"] >= alert["fvg_bottom"]
            hit_bullish = alert["fvg_type"] == "Bullish FVG" and row["Low"] <= alert["fvg_top"]
            if hit_bearish or hit_bullish:
                revisited = True
                revisit_mins = round(
                    ((m1_time + pd.Timedelta(minutes=1)) - alert["alert_close_time"]).total_seconds() / 60.0,
                    2
                )
                break

        window_elapsed = now_utc >= alert["expires_at"] + pd.Timedelta(seconds=15)
        if not revisited and window_elapsed:
            last_covered = window.index.max() + pd.Timedelta(minutes=1) if not window.empty else None
            needed = int(np.ceil(60 * 0.90))
            if window.empty or len(window) < needed or last_covered < alert["expires_at"] - pd.Timedelta(minutes=1):
                if now_utc < alert["expires_at"] + pd.Timedelta(minutes=30):
                    continue
                log_msg(f"[{alert['symbol']}] Tracked alert dropped: insufficient M1 coverage to label.")
                closed_alerts.append(alert)
                continue

        if revisited or window_elapsed:
            ml_prob_val = alert["ml_prob"]
            ml_prob_str = f"{ml_prob_val:.1%}" if pd.notna(ml_prob_val) else "N/A"
            feats = alert.get("features", {}) or {}
            outcome = {
                **feats,
                "Setup ID": alert["setup_id"],
                "Alert Time (UTC)": alert["alert_close_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "Symbol": alert["symbol"],
                "Direction": alert["alert_label"],
                "FVG Type": alert["fvg_type"],
                "FVG Bottom": alert["fvg_bottom"],
                "FVG Top": alert["fvg_top"],
                "ML Prob": round(ml_prob_val, 4) if pd.notna(ml_prob_val) else "",
                "Signal Tier": alert["confidence_tier"],
                "FVG Revisited": revisited,
                "Revisited (0/1)": 1 if revisited else 0,
                "Time Taken (Mins)": revisit_mins if revisit_mins is not None else "",
                "Delivery Latency (Secs)": alert.get("delivery_latency", ""),
            }
            written = log_revisit_outcome(outcome)
            log_msg(
                f"[{alert['symbol']}] Tracked alert closed | "
                f"Revisited: {revisited} | Time: {revisit_mins}m | ML Prob was: {ml_prob_str}"
                + ("" if written else " | (already logged)")
            )
            closed_alerts.append(alert)

    if closed_alerts:
        with tracked_lock:
            for alert in closed_alerts:
                if alert in tracked_alerts:
                    tracked_alerts.remove(alert)
        for alert in closed_alerts:
            remove_persisted_tracked_alert(alert["setup_id"])


def get_revisit_report(limit=40):
    """Builds summary stats + active/completed alert rows for the dashboard."""
    now_utc = pd.Timestamp.now(tz="UTC")
    active_rows = []
    with tracked_lock:
        for alert in tracked_alerts:
            mins_left = max(0, int(round((alert["expires_at"] - now_utc).total_seconds() / 60.0)))
            ml_prob_val = alert["ml_prob"]
            active_rows.append({
                "alert_time": alert["alert_close_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "symbol": alert["symbol"],
                "direction": alert["alert_label"],
                "fvg_type": alert["fvg_type"],
                "fvg_zone": f"{alert['fvg_bottom']:.3f} - {alert['fvg_top']:.3f}",
                "ml_prob": round(float(ml_prob_val) * 100.0, 1) if pd.notna(ml_prob_val) else None,
                "tier": alert["confidence_tier"],
                "status": "TRACKING",
                "mins_left": mins_left,
                "time_taken": None
            })

    completed_all = []
    seen_ids = set()
    if os.path.exists(REVISIT_LOG_FILE) and os.path.getsize(REVISIT_LOG_FILE) > 0:
        try:
            with open(REVISIT_LOG_FILE, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    sid = (row.get("Setup ID") or "").strip()
                    if sid:
                        if sid in seen_ids:
                            continue
                        seen_ids.add(sid)
                    revisited_bool = str(row.get("FVG Revisited", "")).strip().lower() == "true"
                    try:
                        ml_pct = round(float(row.get("ML Prob", "")) * 100.0, 1)
                    except (ValueError, TypeError):
                        ml_pct = None
                    try:
                        fvg_zone = f"{float(row.get('FVG Bottom', 0)):.3f} - {float(row.get('FVG Top', 0)):.3f}"
                    except (ValueError, TypeError):
                        fvg_zone = "--"
                    time_taken_raw = str(row.get("Time Taken (Mins)", "")).strip()
                    completed_all.append({
                        "alert_time": row.get("Alert Time (UTC)", "--"),
                        "symbol": row.get("Symbol", "--"),
                        "direction": row.get("Direction", "--"),
                        "fvg_type": row.get("FVG Type", "--"),
                        "fvg_zone": fvg_zone,
                        "ml_prob": ml_pct,
                        "tier": row.get("Signal Tier", "--"),
                        "status": "REVISITED" if revisited_bool else "MISSED",
                        "revisited": revisited_bool,
                        "time_taken": time_taken_raw if time_taken_raw else None
                    })
        except Exception as exc:
            log_msg(f"Error reading revisit report CSV: {exc}")

    total = len(completed_all)
    revisited_count = sum(1 for r in completed_all if r["revisited"])
    missed_count = total - revisited_count
    win_rate = round((revisited_count / total) * 100.0, 1) if total > 0 else None
    valid_probs = [r["ml_prob"] for r in completed_all if r["ml_prob"] is not None]
    avg_ml_prob = round(sum(valid_probs) / len(valid_probs), 1) if valid_probs else None

    recent_history = list(reversed(completed_all))[:limit]

    return {
        "summary": {
            "active_count": len(active_rows),
            "total": total,
            "revisited": revisited_count,
            "missed": missed_count,
            "win_rate": win_rate,
            "avg_ml_prob": avg_ml_prob
        },
        "active": active_rows,
        "history": recent_history
    }


def initialise_alert_db():
    """Create/migrate the SQLite de-duplication table (2-hour TTL)."""
    with sqlite3.connect(ALERT_DB_PATH, timeout=10) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS alert_setups (
                setup_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                updated_at REAL NOT NULL,
                created_at REAL
            )
        """)
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(alert_setups)")
        }
        if "created_at" not in columns:
            connection.execute("ALTER TABLE alert_setups ADD COLUMN created_at REAL")
            connection.execute(
                "UPDATE alert_setups SET created_at = updated_at WHERE created_at IS NULL"
            )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_alert_setups_created_at "
            "ON alert_setups(created_at)"
        )
        connection.commit()
    initialise_tracked_db()
    cleanup_expired_setup_records()


def cleanup_expired_setup_records(now=None):
    """Delete SQLite setup records once they have been stored for the dedupe TTL (2 hours)."""
    now = time.time() if now is None else now
    cutoff = now - DEDUP_TTL_SECONDS
    with sqlite3.connect(ALERT_DB_PATH, timeout=10) as connection:
        cursor = connection.execute(
            "DELETE FROM alert_setups WHERE created_at IS NOT NULL AND created_at <= ?",
            (cutoff,)
        )
        deleted = cursor.rowcount
        connection.commit()
    if deleted:
        log_msg(f"SQLite cleanup: deleted {deleted} setup record(s) older than 2 hours.")
    return deleted


def claim_setup(setup_id, stale_after=120):
    """Atomically reserve a setup before Telegram send."""
    now = time.time()
    cutoff = now - DEDUP_TTL_SECONDS
    with sqlite3.connect(ALERT_DB_PATH, timeout=10) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT status, updated_at, created_at FROM alert_setups WHERE setup_id = ?",
            (setup_id,)
        ).fetchone()

        if row and row[2] is not None and row[2] <= cutoff:
            connection.execute("DELETE FROM alert_setups WHERE setup_id = ?", (setup_id,))
            row = None

        if row and row[0] == "sent":
            connection.commit()
            return False
        if row and row[0] == "claimed" and now - row[1] < stale_after:
            connection.commit()
            return False

        connection.execute("""
            INSERT INTO alert_setups (setup_id, status, updated_at, created_at)
            VALUES (?, 'claimed', ?, ?)
            ON CONFLICT(setup_id) DO UPDATE SET
                status = 'claimed', updated_at = excluded.updated_at
        """, (setup_id, now, now))
        connection.commit()
        return True


def update_setup_status(setup_id, status):
    with sqlite3.connect(ALERT_DB_PATH, timeout=10) as connection:
        connection.execute(
            "UPDATE alert_setups SET status = ?, updated_at = ? WHERE setup_id = ?",
            (status, time.time(), setup_id)
        )
        connection.commit()


def make_setup_id(symbol, setup, fvg):
    """FVG-level id: crossing time is deliberately excluded."""
    return "|".join((
        symbol, fvg["type"], pd.Timestamp(fvg["time"]).isoformat(),
        f"{float(fvg['bottom']):.5f}", f"{float(fvg['top']):.5f}"
    ))


def is_fvg_mitigated(df, fvg):
    later = df.loc[df.index > fvg["time"]]
    if later.empty:
        return False
    if fvg["type"] == "Bearish FVG":
        return bool((later["High"] >= fvg["bottom"]).any())
    return bool((later["Low"] <= fvg["top"]).any())


def _calc_rsi14(close):
    """RSI14 with RSI=100 when loss==0 and gain>0; flat window -> 50 (matches training)."""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((loss == 0) & (gain > 0)), 100.0)
    rsi = rsi.where(~(rsi.isna() & gain.notna() & loss.notna()), 50.0)
    return rsi


# ==============================
# M5 FRACTAL SWING — LIVE (pure Python, 100% parity with training Numba helpers)
# ==============================

def _precompute_m5_swings_python(m5_highs, m5_lows, fractal_bars=M5_FRACTAL_BARS):
    """
    Pure-Python equivalent of training _precompute_m5_swings_numba.

    Candle k is a confirmed swing high iff:
      m5_high[k] > max(m5_high[k-fractal_bars : k])      (strictly greater than left bars)
      m5_high[k] >= max(m5_high[k+1 : k+fractal_bars+1]) (>= all right bars)

    Candle k is a confirmed swing low iff:
      m5_low[k] < min(m5_low[k-fractal_bars : k])
      m5_low[k] <= min(m5_low[k+1 : k+fractal_bars+1])

    Valid confirmation range: [fractal_bars, n - fractal_bars - 1].
    """
    n = len(m5_highs)
    is_swing_high = np.zeros(n, dtype=bool)
    is_swing_low = np.zeros(n, dtype=bool)

    for k in range(fractal_bars, n - fractal_bars):
        # --- Swing High ---
        left_max_h = np.max(m5_highs[k - fractal_bars: k])
        if m5_highs[k] > left_max_h:
            right_max_h = np.max(m5_highs[k + 1: k + fractal_bars + 1])
            if m5_highs[k] >= right_max_h:
                is_swing_high[k] = True

        # --- Swing Low ---
        left_min_l = np.min(m5_lows[k - fractal_bars: k])
        if m5_lows[k] < left_min_l:
            right_min_l = np.min(m5_lows[k + 1: k + fractal_bars + 1])
            if m5_lows[k] <= right_min_l:
                is_swing_low[k] = True

    return is_swing_high, is_swing_low


def compute_live_m5_next_swing(eligible_m5_frame, current_close, trend, symbol,
                                cur_atr, fractal_bars=M5_FRACTAL_BARS):
    """
    Compute the next unbroken M5 3-bar fractal swing for a live setup.

    Exact mathematical parity with training find_next_unbroken_m5_swing:
    - Uses ONLY the eligible_m5_frame (closed M5 candles with close_time <= alert_close_time).
    - Swing confirmation requires fractal_bars right-side closed candles, so the
      newest confirmable index is last_idx - fractal_bars (zero-lookahead guarantee).
    - Unlimited backward search with no lookback cap.
    - Bullish trend  → first confirmed swing HIGH strictly ABOVE current_close.
    - Bearish trend  → first confirmed swing LOW  strictly BELOW current_close.

    Sentinel convention (100% matches training engineer_features):
      - Has_Unbroken_M5_Swing = 0.0  → open-sky breakout
      - M5_Next_Swing_Dist_ATR = -1.0 (finite sentinel; passes np.isfinite checks)
      - M5_Next_Swing_Level = np.nan
      - M5_Next_Swing_Dist_Pips = np.nan

    Args:
        eligible_m5_frame : DataFrame with columns [High, Low] indexed by M5 open_time (UTC).
                            Must already be filtered to close_time <= alert_close_time.
        current_close     : float — M3 alert candle close price.
        trend             : str — "bullish" or "bearish".
        symbol            : str — e.g. "EUR_JPY" (used for pip_size).
        cur_atr           : float — M3 ATR14 at alert candle.
        fractal_bars      : int — number of bars each side (must be 3, matching training).

    Returns:
        dict with keys:
          M5_Next_Swing_Level, M5_Next_Swing_Dist_Pips,
          M5_Next_Swing_Dist_ATR, Has_Unbroken_M5_Swing
    """
    pip_size = 0.01 if "JPY" in symbol else 0.0001

    # Default: open-sky / not found
    result = {
        "M5_Next_Swing_Level": np.nan,
        "M5_Next_Swing_Dist_Pips": np.nan,
        "M5_Next_Swing_Dist_ATR": -1.0,  # finite sentinel
        "Has_Unbroken_M5_Swing": 0.0,
    }

    if eligible_m5_frame is None or len(eligible_m5_frame) < (2 * fractal_bars + 1):
        return result

    df = eligible_m5_frame.copy().sort_index()
    m5_highs = df["High"].to_numpy(dtype=np.float64)
    m5_lows = df["Low"].to_numpy(dtype=np.float64)
    n = len(m5_highs)

    # Newest confirmable swing index (needs fractal_bars right-side confirmed candles)
    newest_confirmable = n - 1 - fractal_bars
    if newest_confirmable < fractal_bars:
        return result

    # Precompute swing flags on the eligible frame
    is_swing_high, is_swing_low = _precompute_m5_swings_python(m5_highs, m5_lows, fractal_bars)

    # Unlimited backward search from newest_confirmable down to fractal_bars
    found_level = np.nan
    found = False

    if trend == "bullish":
        for k in range(newest_confirmable, fractal_bars - 1, -1):
            if is_swing_high[k] and m5_highs[k] > current_close:
                found_level = m5_highs[k]
                found = True
                break
    else:  # bearish
        for k in range(newest_confirmable, fractal_bars - 1, -1):
            if is_swing_low[k] and m5_lows[k] < current_close:
                found_level = m5_lows[k]
                found = True
                break

    if not found:
        return result

    # Compute distances
    if trend == "bullish":
        raw_dist = found_level - current_close
    else:
        raw_dist = current_close - found_level

    dist_pips = raw_dist / pip_size

    if np.isfinite(cur_atr) and cur_atr > 0:
        dist_atr = raw_dist / cur_atr
    else:
        dist_atr = -1.0  # fallback sentinel if ATR is bad

    # Ensure ATR distance is finite and positive; guard against edge cases
    if not np.isfinite(dist_atr) or dist_atr <= 0:
        dist_atr = -1.0

    result.update({
        "M5_Next_Swing_Level": float(found_level),
        "M5_Next_Swing_Dist_Pips": float(dist_pips),
        "M5_Next_Swing_Dist_ATR": float(dist_atr),
        "Has_Unbroken_M5_Swing": 1.0,
    })
    return result


def evaluate_pair_ml_setup(symbol, setup, fvg, completed_3m, alert_close_time,
                            m5_context=None):
    """
    v4 ensemble inference with 100% schema parity to the training module.

    All timestamps used for timing features are candle CLOSE times (open + 3 min).
    M5 values (close, SMA50, slope) are taken at/before the alert close from closed M5 candles.
    v4 addition: M5_Next_Swing_Dist_ATR and Has_Unbroken_M5_Swing are computed from the
    eligible closed M5 frame returned inside m5_context["eligible_frame"].

    Returns (calibrated_probability, raw_stack_score, confidence_tier, feature_summary).
    """
    symbol = str(symbol).strip().upper().replace("/", "_")
    bundle = ml_bundles.get(symbol)

    def model_unavailable(reason, feature_summary=None):
        summary = dict(feature_summary or {})
        summary["ML Status"] = "MODEL UNAVAILABLE"
        summary["ML Error"] = str(reason)
        log_msg(f"[{symbol}] ML prediction unavailable: {reason}")
        return float("nan"), float("nan"), "⚠️ MODEL UNAVAILABLE", summary

    if bundle is None:
        return model_unavailable(f"No trained model loaded for {symbol}")

    try:
        _validate_bundle_schema(symbol, bundle)

        if completed_3m is None or completed_3m.empty:
            raise ValueError("No completed M3 candles available.")
        required_columns = ["Open", "High", "Low", "Close"]
        missing_columns = [c for c in required_columns if c not in completed_3m.columns]
        if missing_columns:
            raise ValueError(f"Missing M3 candle columns: {missing_columns}")

        def to_utc(value, field_name):
            if value is None or pd.isna(value):
                raise ValueError(f"{field_name} is missing.")
            ts = pd.Timestamp(value)
            return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

        # ---- Candle-OPEN times -> candle-CLOSE times (+3 min) to match training ----
        crossing_close = to_utc(setup["time"], "Crossing time") + pd.Timedelta(minutes=3)
        fvg_close = to_utc(fvg["time"], "FVG time") + pd.Timedelta(minutes=3)
        alert_time = to_utc(alert_close_time, "Alert close time")
        if alert_time < crossing_close:
            raise ValueError("Alert close time is earlier than the SMA crossing close.")

        df_calc = completed_3m.copy()
        for column in required_columns:
            df_calc[column] = pd.to_numeric(df_calc[column], errors="coerce")
        df_calc = df_calc.dropna(subset=required_columns).sort_index()

        df_calc = df_calc.loc[df_calc.index + pd.Timedelta(minutes=3) <= alert_time]
        if len(df_calc) < 110:
            raise ValueError("Not enough valid completed M3 candles (need >=110 for ATR regime).")
        if df_calc.index[-1] + pd.Timedelta(minutes=3) != alert_time:
            raise ValueError("Last completed M3 candle does not match alert close time.")

        m3_period = M3_SMA_PERIOD
        m5_period = M5_SMA_PERIOD

        df_calc["SMA20"] = df_calc["Close"].rolling(m3_period, min_periods=m3_period).mean()
        df_calc["SMA50"] = df_calc["Close"].rolling(m5_period, min_periods=m5_period).mean()

        previous_close = df_calc["Close"].shift(1)
        true_range = pd.concat([
            df_calc["High"] - df_calc["Low"],
            (df_calc["High"] - previous_close).abs(),
            (df_calc["Low"] - previous_close).abs()
        ], axis=1).max(axis=1)
        df_calc["ATR14"] = true_range.rolling(14, min_periods=14).mean().replace(0, np.nan)
        df_calc["ATR_Mean100"] = df_calc["ATR14"].rolling(100, min_periods=30).mean()
        df_calc["RSI14"] = _calc_rsi14(df_calc["Close"])

        current = df_calc.iloc[-1]
        c_open, c_high = float(current["Open"]), float(current["High"])
        c_low, c_close = float(current["Low"]), float(current["Close"])
        sma_3m_20, sma_3m_50 = float(current["SMA20"]), float(current["SMA50"])
        cur_atr, cur_rsi = float(current["ATR14"]), float(current["RSI14"])
        atr_mean100 = float(current["ATR_Mean100"])

        if not np.isfinite(sma_3m_20):
            raise ValueError("M3 SMA20 unavailable.")
        if not np.isfinite(sma_3m_50):
            raise ValueError("M3 SMA50 unavailable.")
        if not np.isfinite(cur_atr) or cur_atr <= 0:
            raise ValueError("Invalid M3 ATR14.")
        if not np.isfinite(cur_rsi):
            raise ValueError("Invalid RSI14.")
        if not np.isfinite(atr_mean100) or atr_mean100 <= 0:
            raise ValueError("Invalid ATR_Mean100.")

        # ---- M5 context as of alert close (closed M5 candles <= alert close) ----
        if m5_context is None:
            m5_context = get_m5_context_at(symbol, alert_time, force_refresh=True)
        if m5_context is None:
            raise ValueError("M5 context unavailable or stale at alert close.")
        sma_5m_50 = float(m5_context["sma50"])
        m5_close = float(m5_context["close"])
        m5_slope = float(m5_context["slope"])
        if not all(np.isfinite(v) for v in (sma_5m_50, m5_close, m5_slope)):
            raise ValueError("Invalid M5 values.")

        trend = str(setup["trend"]).strip().lower()
        if trend not in ("bullish", "bearish"):
            raise ValueError("Trend must be bullish or bearish.")
        trend_bullish = 1 if trend == "bullish" else 0
        sign = 1.0 if trend_bullish == 1 else -1.0

        if (trend == "bullish" and m5_close <= sma_5m_50) or (trend == "bearish" and m5_close >= sma_5m_50):
            raise ValueError("M5 trend flipped between crossing and alert close.")

        # ---- Timing features (all close-time based) ----
        fvg_to_cross_mins = (crossing_close - fvg_close).total_seconds() / 60.0
        wait_after_cross_mins = (alert_time - crossing_close).total_seconds() / 60.0
        total_setup_mins = (alert_time - fvg_close).total_seconds() / 60.0

        fvg_type = str(fvg["type"]).strip()
        if fvg_type not in ("Bearish FVG", "Bullish FVG"):
            raise ValueError(f"Unknown FVG type: {fvg_type}")
        fvg_top, fvg_bottom = float(fvg["top"]), float(fvg["bottom"])
        gap_size = abs(fvg_top - fvg_bottom)
        if gap_size <= 0:
            raise ValueError("Invalid FVG gap size.")

        if fvg_type == "Bearish FVG":
            dist_to_fvg = fvg_bottom - c_close
            rejection_wick = c_high - max(c_open, c_close)
            rsi_exhaustion = 100.0 - cur_rsi
        else:
            dist_to_fvg = c_close - fvg_top
            rejection_wick = min(c_open, c_close) - c_low
            rsi_exhaustion = cur_rsi

        dist_in_atr = dist_to_fvg / cur_atr
        gap_in_atr = gap_size / cur_atr
        wick_in_atr = rejection_wick / cur_atr

        sma20_prev3 = float(df_calc["SMA20"].iloc[-4])
        if not np.isfinite(sma20_prev3):
            raise ValueError("Previous M3 SMA20 unavailable.")
        sma20_slope_atr = (sma_3m_20 - sma20_prev3) / cur_atr

        price_ref = abs(sma_3m_20)
        if price_ref <= 0:
            raise ValueError("Invalid SMA20 price reference.")
        sma_3m_20_50_pct = (sma_3m_20 - sma_3m_50) * sign / price_ref * 1e4
        sma_3m20_5m50_pct = (sma_3m_20 - sma_5m_50) * sign / price_ref * 1e4
        sma_3m50_5m50_pct = (sma_3m_50 - sma_5m_50) * sign / price_ref * 1e4
        sma_3m_20_50_atr = (sma_3m_20 - sma_3m_50) * sign / cur_atr
        sma_3m20_5m50_atr = (sma_3m_20 - sma_5m_50) * sign / cur_atr

        r3 = float(np.clip(gap_size / (abs(sma_3m_20 - sma_3m_50) + 1e-8), 0, 20))
        r5 = float(np.clip(gap_size / (abs(sma_3m_20 - sma_5m_50) + 1e-8), 0, 20))
        gap_to_3m_log = float(np.log1p(r3))
        gap_to_5m_log = float(np.log1p(r5))

        m5_trend_strength_atr = (m5_close - sma_5m_50) * sign / cur_atr
        m5_slope_atr = m5_slope * sign / cur_atr

        dist_to_gap = float(np.clip(dist_in_atr / gap_in_atr, -50, 50)) if gap_in_atr != 0 else float("nan")
        far_edge_atr = dist_in_atr + gap_in_atr

        fvg_open_time = to_utc(fvg["time"], "FVG time")
        if fvg_open_time not in df_calc.index:
            raise ValueError("FVG candle not present in M3 frame.")
        fpos = df_calc.index.get_loc(fvg_open_time)
        if fpos < 2:
            raise ValueError("FVG candle lacks two preceding candles.")
        fvg_impulse = abs(float(df_calc["Close"].iloc[fpos]) - float(df_calc["Open"].iloc[fpos - 2]))
        fvg_impulse_atr = fvg_impulse / cur_atr

        atr_regime = cur_atr / atr_mean100
        atr_frac_price = cur_atr / abs(c_close) * 1e4 if c_close != 0 else float("nan")

        rng = c_high - c_low
        body_atr = abs(c_close - c_open) / cur_atr
        range_atr = rng / cur_atr
        close_loc = ((c_close - c_low) / rng) if rng != 0 else 0.5
        disp5 = c_close - float(df_calc["Close"].iloc[-6])
        disp5_atr = disp5 * sign / cur_atr

        loc_t = alert_time.tz_convert(LONDON_TZ)
        hf = loc_t.hour + loc_t.minute / 60.0 + loc_t.second / 3600.0
        hour_sin = float(np.sin(2.0 * np.pi * hf / 24.0))
        hour_cos = float(np.cos(2.0 * np.pi * hf / 24.0))
        mins_since_open = (hf - UK_SESSION_START_HOUR) * 60.0
        day_of_week = float(loc_t.dayofweek)
        overlap = 1.0 if (13.5 <= hf < 17.0) else 0.0

        # ------------------------------------------------------------------ #
        # v4: M5 fractal swing features
        # Uses eligible_frame from m5_context (closed M5 candles with close_time <= alert_close).
        # compute_live_m5_next_swing enforces zero-lookahead and uses -1.0 sentinel.
        # ------------------------------------------------------------------ #
        eligible_m5_frame = m5_context.get("eligible_frame")
        swing_feats = compute_live_m5_next_swing(
            eligible_m5_frame=eligible_m5_frame,
            current_close=c_close,
            trend=trend,
            symbol=symbol,
            cur_atr=cur_atr,
            fractal_bars=M5_FRACTAL_BARS,
        )
        m5_next_swing_dist_atr = swing_feats["M5_Next_Swing_Dist_ATR"]
        has_unbroken_m5_swing = swing_feats["Has_Unbroken_M5_Swing"]

        # Enforce sentinel parity with training engineer_features:
        # If swing not found -> ATR distance must be -1.0 (finite).
        # If swing found but ATR distance ended up non-finite -> also use -1.0.
        if has_unbroken_m5_swing == 0.0:
            m5_next_swing_dist_atr = -1.0
        elif not np.isfinite(m5_next_swing_dist_atr):
            m5_next_swing_dist_atr = -1.0

        row_dict = {
            "Wait_After_Cross_Mins": wait_after_cross_mins,
            "FVG_to_Cross_Mins": fvg_to_cross_mins,
            "Total_Setup_Mins": total_setup_mins,
            "Dist_in_ATR": dist_in_atr,
            "Gap_in_ATR": gap_in_atr,
            "Wick_in_ATR": wick_in_atr,
            "SMA20_Slope_ATR": sma20_slope_atr,
            "RSI_Exhaustion": rsi_exhaustion,
            "SMA_3m_20_50_Pct": sma_3m_20_50_pct,
            "SMA_3m20_5m50_Pct": sma_3m20_5m50_pct,
            "SMA_3m50_5m50_Pct": sma_3m50_5m50_pct,
            "SMA_3m_20_50_ATR": sma_3m_20_50_atr,
            "SMA_3m20_5m50_ATR": sma_3m20_5m50_atr,
            "Gap_to_3mSpread_Log": gap_to_3m_log,
            "Gap_to_5mSpread_Log": gap_to_5m_log,
            "M5_Trend_Strength_ATR": m5_trend_strength_atr,
            "M5_Slope_ATR": m5_slope_atr,
            "Dist_to_Gap": dist_to_gap,
            "Far_Edge_ATR": far_edge_atr,
            "FVG_Impulse_ATR": fvg_impulse_atr,
            "ATR_Regime": atr_regime,
            "ATR_Frac_Price": atr_frac_price,
            "Body_ATR": body_atr,
            "Range_ATR": range_atr,
            "Close_Loc": close_loc,
            "Disp5_ATR": disp5_atr,
            "Hour_Sin": hour_sin,
            "Hour_Cos": hour_cos,
            "Mins_Since_London_Open": mins_since_open,
            "DayOfWeek": day_of_week,
            "LondonNY_Overlap": overlap,
            "Trend_Bullish": trend_bullish,
            # v4 features
            "M5_Next_Swing_Dist_ATR": m5_next_swing_dist_atr,
            "Has_Unbroken_M5_Swing": has_unbroken_m5_swing,
        }

        feature_cols = bundle["features"]
        if list(feature_cols) != FEATURE_COLS:
            raise ValueError("Bundle feature schema does not match live feature schema.")

        X_live = pd.DataFrame([[row_dict[c] for c in feature_cols]], columns=feature_cols)
        X_live = X_live.replace([np.inf, -np.inf], np.nan)
        # M5_Next_Swing_Dist_ATR uses -1.0 sentinel so should always be finite
        X_live["M5_Next_Swing_Dist_ATR"] = X_live["M5_Next_Swing_Dist_ATR"].fillna(-1.0)
        if not np.isfinite(X_live.to_numpy(dtype=float)).all():
            raise ValueError("Live ML features contain missing or infinite values.")

        calibrated, stack, member_probs = score_bundle(bundle, X_live)
        calibrated_probability = float(np.clip(calibrated[0], 0.0, 1.0))
        raw_stack = float(stack[0])

        cutoffs = bundle["cutoffs"]
        p30, p50 = cutoffs["p30_cutoff"], cutoffs["p50_cutoff"]
        p70, p85 = cutoffs["p70_cutoff"], cutoffs["p85_cutoff"]

        if calibrated_probability >= p85:
            tier = "🚀 ULTRA CONVICTION (Top 15%)"
        elif calibrated_probability >= p70:
            tier = "🔥 HIGH CONVICTION (Top 30%)"
        elif calibrated_probability >= p50:
            tier = "✅ STRONG SETUP (Top 50%)"
        elif calibrated_probability >= p30:
            tier = "🟡 MODERATE SETUP (Top 70%)"
        else:
            tier = "⚠️ LOWER REVISIT PROBABILITY"

        feature_summary = {
            **row_dict,
            "FVG GAP": gap_size,
            "3min 20 SMA": sma_3m_20,
            "3min 50 SMA": sma_3m_50,
            "5min 50 SMA": sma_5m_50,
            "Trend": trend.title(),
            "FVG Type": fvg_type,
            "ATR14": cur_atr,
            "M5 Close": m5_close,
            "M5 Trend At Alert": "Bullish" if m5_close > sma_5m_50 else "Bearish",
            "Crossing Close Time (UTC)": crossing_close.isoformat(),
            "FVG Close Time (UTC)": fvg_close.isoformat(),
            "Raw Model Probability": raw_stack,
            "Raw Stack Score": raw_stack,
            "Calibrated Revisit Probability": calibrated_probability,
            "Prediction Horizon Minutes": bundle.get("revisit_horizon_minutes", 60),
            "Selected Model": bundle.get("selected_model_name", "ensemble"),
            "Bundle Version": bundle.get("bundle_version"),
            "Feature Version": bundle.get("feature_version"),
            "Confidence Tier": tier,
            "ML Status": "SUCCESS",
            # v4 swing columns for CSV logging
            "M5_Next_Swing_Level": swing_feats["M5_Next_Swing_Level"],
            "M5_Next_Swing_Dist_Pips": swing_feats["M5_Next_Swing_Dist_Pips"],
            "M5_Next_Swing_Dist_ATR": m5_next_swing_dist_atr,
            "Has_Unbroken_M5_Swing": has_unbroken_m5_swing,
        }
        for j, n in enumerate(bundle["member_names"]):
            feature_summary[f"Raw_{n}"] = float(member_probs[0, j])

        return calibrated_probability, raw_stack, tier, feature_summary

    except Exception as e:
        return model_unavailable(e)


# ==============================
# ECONOMIC CALENDAR
# ==============================
def get_weekly_news():
    now = time.time()
    if news_cache["timestamp"] is None or now - news_cache["timestamp"] > 14400:
        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        try:
            response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
            response.raise_for_status()
            news_cache["data"] = response.json()
            news_cache["timestamp"] = now
            log_msg("Economic calendar cache refreshed.")
        except Exception as e:
            log_msg(f"Calendar fetch error: {e}")
    return news_cache["data"]


def get_todays_pair_news(symbol, buffer_minutes=5):
    events = get_weekly_news()
    if not events:
        return []

    currencies = symbol.split("_")
    uk_tz = ZoneInfo("Europe/London")
    now_uk = datetime.now(uk_tz)
    today_date = now_uk.date()

    todays_events = []
    for event in events:
        country = event.get("country")
        impact = event.get("impact")

        if country in currencies and impact in ["High", "Medium"]:
            try:
                event_time_utc = pd.to_datetime(event["date"], utc=True)
                event_time_uk = event_time_utc.tz_convert(uk_tz)

                if event_time_uk.date() == today_date:
                    start_window = (event_time_uk - timedelta(minutes=buffer_minutes)).strftime("%H:%M")
                    end_window = (event_time_uk + timedelta(minutes=buffer_minutes)).strftime("%H:%M")
                    exact_time = event_time_uk.strftime("%H:%M")

                    diff_mins = (now_uk - event_time_uk).total_seconds() / 60.0
                    if abs(diff_mins) <= buffer_minutes:
                        status = "ACTIVE NOW"
                    elif diff_mins > buffer_minutes:
                        status = "Passed"
                    else:
                        status = "Upcoming"

                    todays_events.append({
                        "currency": country,
                        "title": event.get("title", "News Event"),
                        "impact": impact,
                        "time_uk": exact_time,
                        "window_uk": f"{start_window} - {end_window} UK",
                        "status": status,
                        "sort_key": event_time_uk.strftime("%H:%M:%S")
                    })
            except Exception:
                continue

    todays_events.sort(key=lambda x: x["sort_key"])
    for item in todays_events:
        item.pop("sort_key", None)
    return todays_events


# ==============================
# OANDA API
# ==============================
def send_telegram(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        app_state["telegram_health"] = "Missing Credentials"
        log_msg("Telegram credentials are missing. Set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID.")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        response = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=10)
        response.raise_for_status()
        if not response.json().get("ok"):
            app_state["telegram_health"] = "API Rejected"
            log_msg(f"Telegram rejected message: {response.json()}")
            return False
        app_state["telegram_health"] = "Healthy 🟢"
        return True
    except requests.RequestException as e:
        app_state["telegram_health"] = "Error 🔴"
        log_msg(f"Telegram error: {e}")
        return False


def _parse_oanda_candles(payload):
    candles = []
    for candle in payload.get("candles", []):
        mid = candle.get("mid")
        if not mid:
            continue
        candles.append({
            "Time": pd.to_datetime(candle["time"], utc=True),
            "Open": float(mid["o"]), "High": float(mid["h"]),
            "Low": float(mid["l"]), "Close": float(mid["c"]),
            "Complete": bool(candle.get("complete", False))
        })
    return candles


def _oanda_request(symbol, params, granularity):
    """Shared OANDA candle request. Returns DataFrame (possibly empty)."""
    if symbol not in AVAILABLE_PAIRS:
        log_msg(f"Rejected unsupported OANDA instrument: {symbol}")
        return pd.DataFrame()
    if not OANDA_TOKEN:
        pair_status[symbol]["oanda_health"] = "Missing Credentials"
        app_state["oanda_health"] = "Missing Credentials"
        log_msg("OANDA token is missing. Set OANDA_TOKEN.")
        return pd.DataFrame()

    url = f"{OANDA_URL}/v3/instruments/{symbol}/candles"
    headers = {"Authorization": f"Bearer {OANDA_TOKEN}",
               "Accept-Datetime-Format": "RFC3339"}
    try:
        response = requests.get(url, headers=headers, params=params, timeout=15)
        response.raise_for_status()
        candles = _parse_oanda_candles(response.json())
        if not candles:
            log_msg(f"[{symbol}] OANDA returned no usable {granularity} candles.")
            return pd.DataFrame()
        pair_status[symbol]["oanda_health"] = "Healthy 🟢"
        return pd.DataFrame(candles).set_index("Time").sort_index()
    except requests.HTTPError as exc:
        response = exc.response
        status = response.status_code if response is not None else "unknown"
        body = response.text[:1000] if response is not None else "No response body"
        pair_status[symbol]["oanda_health"] = f"HTTP Error {status} 🔴"
        log_msg(f"OANDA HTTP error | {symbol} {granularity} | status={status} | body={body}")
    except requests.Timeout as exc:
        pair_status[symbol]["oanda_health"] = "Timeout 🔴"
        log_msg(f"OANDA timeout | {symbol} {granularity} | {exc}")
    except requests.ConnectionError as exc:
        pair_status[symbol]["oanda_health"] = "Connection Error 🔴"
        log_msg(f"OANDA connection error | {symbol} {granularity} | {exc}")
    except requests.RequestException as exc:
        pair_status[symbol]["oanda_health"] = "Request Error 🔴"
        log_msg(f"OANDA request error | {symbol} {granularity} | {exc}")
    except (ValueError, KeyError, TypeError) as exc:
        pair_status[symbol]["oanda_health"] = "Data Error 🔴"
        log_msg(f"OANDA parsing error | {symbol} {granularity} | {type(exc).__name__}: {exc}")
    return pd.DataFrame()


def get_oanda_candles(granularity="M3", count=60, symbol=None):
    """Fetch the latest `count` candles for an explicit pair."""
    symbol = symbol or app_state["symbol"]
    params = {"granularity": granularity, "count": count, "price": "M"}
    return _oanda_request(symbol, params, granularity)


def get_oanda_candles_range(granularity, start, end, symbol):
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")

    safe_now = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=5)
    end = min(end, safe_now)

    start_str = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_str = end.strftime("%Y-%m-%dT%H:%M:%SZ")
    if end_str <= start_str:
        return pd.DataFrame()

    params = {
        "granularity": granularity,
        "price": "M",
        "from": start_str,
        "to": end_str,
    }
    return _oanda_request(symbol, params, granularity)


def _compute_m5_frame(df):
    """Closed M5 frame with SMA50, prior-5 SMA50 and close time column."""
    df = df[df["Complete"]].copy().sort_index()
    if len(df) < M5_SMA_PERIOD + 5:
        return None
    df["SMA50"] = df["Close"].rolling(M5_SMA_PERIOD, min_periods=M5_SMA_PERIOD).mean()
    df["SMA50_Prev5"] = df["SMA50"].shift(5)
    df["close_time"] = df.index + pd.Timedelta(minutes=5)
    return df


def get_m5_trend_and_sma(symbol, force_refresh=False):
    """
    Cache M5 trend per pair.
    Fetches 1000 M5 candles (~3.5 trading days) for deep backward swing search.
    Refuses to return stale cached data when the refresh fails.
    """
    cached = m5_cache[symbol]
    now = time.monotonic()
    if not force_refresh and cached["trend"] is not None and now - cached["timestamp"] < M5_CACHE_SECONDS:
        return cached["trend"], cached["sma50"]
    # Increased from 120 to 1000 for unlimited backward M5 swing search
    df = get_oanda_candles("M5", count=1000, symbol=symbol)
    frame = _compute_m5_frame(df) if not df.empty else None
    if frame is None:
        if cached["trend"] is not None and now - cached["timestamp"] < M5_CACHE_SECONDS:
            return cached["trend"], cached["sma50"]
        return None, None
    last = frame.iloc[-1]
    sma50 = float(last["SMA50"])
    close = float(last["Close"])
    trend = "bullish" if close > sma50 else "bearish" if close < sma50 else None
    with state_lock:
        cached.update({"timestamp": now, "trend": trend, "sma50": sma50, "close": close,
                       "slope": float(last["SMA50"] - last["SMA50_Prev5"]) if pd.notna(last["SMA50_Prev5"]) else None,
                       "frame": frame})
        pair_status[symbol]["m5_trend"] = trend.upper() if trend else "Neutral"
    return trend, sma50


def get_m5_context_at(symbol, alert_close, force_refresh=True):
    """
    M5 close / SMA50 / SMA50 slope using only closed M5 candles with close_time <= alert close.

    v4 addition: returns "eligible_frame" key containing the closed M5 DataFrame filtered
    to close_time <= alert_close, so compute_live_m5_next_swing can perform the unlimited
    backward fractal scan with zero lookahead.

    Fetches 1000 M5 candles (~3.5 trading days) for deep backward swing search.
    Returns None if the data is unavailable or stale (> M5_MAX_STALENESS_MINUTES behind).
    """
    alert_close = pd.Timestamp(alert_close)
    alert_close = alert_close.tz_localize("UTC") if alert_close.tzinfo is None else alert_close.tz_convert("UTC")

    # Increased from 120 to 1000 for unlimited backward M5 swing search
    df = get_oanda_candles("M5", count=1000, symbol=symbol)
    frame = _compute_m5_frame(df) if not df.empty else None
    if frame is None:
        log_msg(f"[{symbol}] M5 refresh failed; refusing to use stale M5 data.")
        return None

    # Eligible frame: closed M5 candles whose close_time <= alert_close
    # This is the zero-lookahead filter — matches training: close_time = open_time + 5 min
    eligible = frame.loc[frame["close_time"] <= alert_close].copy()
    eligible_for_swing = eligible.dropna(subset=["SMA50"])  # keep all rows for swing, drop NaN SMA only for context

    eligible_sma = eligible.dropna(subset=["SMA50", "SMA50_Prev5"])
    if eligible_sma.empty:
        return None

    last = eligible_sma.iloc[-1]
    age_min = (alert_close - last["close_time"]).total_seconds() / 60.0
    if age_min > M5_MAX_STALENESS_MINUTES:
        log_msg(f"[{symbol}] M5 data stale at alert close ({age_min:.1f} min old); refusing.")
        return None

    with state_lock:
        m5_cache[symbol].update({
            "timestamp": time.monotonic(),
            "sma50": float(last["SMA50"]),
            "close": float(last["Close"]),
            "trend": "bullish" if last["Close"] > last["SMA50"] else "bearish" if last["Close"] < last["SMA50"] else None,
            "slope": float(last["SMA50"] - last["SMA50_Prev5"]),
            "frame": frame,
        })

    return {
        "close": float(last["Close"]),
        "sma50": float(last["SMA50"]),
        "slope": float(last["SMA50"] - last["SMA50_Prev5"]),
        "close_time": last["close_time"],
        # v4: eligible closed M5 frame for fractal swing search (close_time <= alert_close)
        # Includes all rows with valid High/Low; SMA50 NaN rows are still usable for swing detection
        "eligible_frame": eligible_for_swing if not eligible_for_swing.empty else None,
    }


def detect_sma20_cross(df):
    df = df[df["Complete"]].copy()
    if len(df) < M3_SMA_PERIOD + 1:
        return None
    df["SMA20"] = df["Close"].rolling(M3_SMA_PERIOD).mean()
    previous, current = df.iloc[-2], df.iloc[-1]
    if previous["Close"] <= previous["SMA20"] and current["Close"] > current["SMA20"]:
        return "above"
    if previous["Close"] >= previous["SMA20"] and current["Close"] < current["SMA20"]:
        return "below"
    return None


def _build_fvg_candidate(df, i, direction):
    first, second, third = df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]
    if direction == "bearish":
        candles_match = all(c["Close"] < c["Open"] for c in (first, second, third))
        gap_exists = first["Low"] > third["High"]
        if not (candles_match and gap_exists):
            return None
        return {"type": "Bearish FVG", "time": df.index[i],
                "top": float(first["Low"]), "bottom": float(third["High"])}
    if direction == "bullish":
        candles_match = all(c["Close"] > c["Open"] for c in (first, second, third))
        gap_exists = first["High"] < third["Low"]
        if not (candles_match and gap_exists):
            return None
        return {"type": "Bullish FVG", "time": df.index[i],
                "top": float(third["Low"]), "bottom": float(first["High"])}
    raise ValueError("direction must be 'bullish' or 'bearish'")


def find_matching_fvg(df, direction, crossing_time, lookback=10, lookahead=10):
    """
    Mirrors training: most recent fresh FVG at or before the crossing first
    (scanning backward from crossing to crossing-lookback); otherwise the first
    fresh FVG after the crossing (up to lookahead). Mitigated candidates are skipped.
    """
    df = df[df["Complete"]].copy().sort_index()
    if len(df) < 3 or crossing_time not in df.index:
        return None
    crossing_pos = df.index.get_loc(crossing_time)
    first_i = max(2, crossing_pos - lookback)
    last_i = min(len(df) - 1, crossing_pos + lookahead)

    for i in range(min(crossing_pos, last_i), first_i - 1, -1):
        candidate = _build_fvg_candidate(df, i, direction)
        if candidate is not None and not is_fvg_mitigated(df, candidate):
            return candidate
    for i in range(crossing_pos + 1, last_i + 1):
        candidate = _build_fvg_candidate(df, i, direction)
        if candidate is not None and not is_fvg_mitigated(df, candidate):
            return candidate
    return None


def is_trading_time():
    uk_time = datetime.now(ZoneInfo("Europe/London"))
    return 7 <= uk_time.hour < 20


def _remove_pending_for_fvg(symbol, fvg, completed):
    """Remove every pending crossing that maps to the same FVG."""
    target_type = fvg["type"]
    target_time = fvg["time"]
    target_bottom, target_top = float(fvg["bottom"]), float(fvg["top"])
    removed = 0
    with state_lock:
        for key, other in list(pending_crossings[symbol].items()):
            other_dir = other["fvg_direction"]
            if ("Bearish FVG" if other_dir == "bearish" else "Bullish FVG") != target_type:
                continue
            other_fvg = find_matching_fvg(completed, other_dir, other["time"], FVG_LOOKBACK, FVG_LOOKAHEAD)
            if (other_fvg is not None and other_fvg["time"] == target_time
                    and abs(float(other_fvg["bottom"]) - target_bottom) < 1e-9
                    and abs(float(other_fvg["top"]) - target_top) < 1e-9):
                pending_crossings[symbol].pop(key, None)
                removed += 1
    return removed


def process_pair(symbol):
    """Run one independent scan cycle for EUR_JPY or GBP_JPY."""
    pair_status[symbol]["scanner_status"] = "Fetching M3 candles..."
    df_3m = get_oanda_candles("M3", count=140, symbol=symbol)
    if df_3m.empty:
        pair_status[symbol]["scanner_status"] = "Waiting for OANDA data"
        return

    completed = df_3m[df_3m["Complete"]].copy().sort_index()
    if len(completed) < max(M3_SMA_PERIOD + 1, M5_SMA_PERIOD):
        pair_status[symbol]["scanner_status"] = "Waiting for enough completed candles"
        return

    latest_time = completed.index[-1]
    pair_status[symbol]["last_candle"] = latest_time.isoformat()
    latest_close = latest_time + pd.Timedelta(minutes=3)
    candle_age = (pd.Timestamp.now(tz="UTC") - latest_close).total_seconds()
    if candle_age > 6 * 60:
        pair_status[symbol]["scanner_status"] = "Latest completed candle is stale"
        return

    pair_status[symbol]["scanner_status"] = "Checking M3 SMA20 crossing..."
    crossing = detect_sma20_cross(completed)
    if crossing is not None and latest_time != last_processed_crossing[symbol]:
        last_processed_crossing[symbol] = latest_time
        trend, m5_sma50 = get_m5_trend_and_sma(symbol, force_refresh=True)

        if trend == "bullish" and crossing == "below":
            alert_type, label, fvg_direction = "long", "LONG PULLBACK", "bearish"
        elif trend == "bearish" and crossing == "above":
            alert_type, label, fvg_direction = "short", "SHORT PULLBACK", "bullish"
        else:
            alert_type = None

        if alert_type:
            with state_lock:
                pending_crossings[symbol][latest_time.isoformat()] = {
                    "symbol": symbol, "time": latest_time, "created_at": time.time(), "crossing": crossing,
                    "trend": trend, "m5_sma50": m5_sma50,
                    "alert_type": alert_type, "alert_label": label,
                    "fvg_direction": fvg_direction,
                    "price": float(completed.iloc[-1]["Close"])
                }
            log_msg(f"[{symbol}] {crossing.upper()} SMA20 cross | M5={trend} | waiting for {fvg_direction} FVG.")

    with state_lock:
        pending_items = list(pending_crossings[symbol].items())
    pair_status[symbol]["scanner_status"] = f"Processing {len(pending_items)} pending setup(s)"

    resolved = []
    for key, setup in pending_items:
        crossing_time = setup["time"]
        setup_created_at = setup.get("created_at")
        if setup_created_at is None:
            setup_created_at = pd.Timestamp(crossing_time).timestamp()
        if time.time() - float(setup_created_at) >= MAX_SETUP_AGE_SECONDS:
            with state_lock:
                pending_crossings[symbol].pop(key, None)
            log_msg(f"[{symbol}] Pending setup expired after 30 minutes; it will not alert.")
            continue
        if crossing_time not in completed.index:
            with state_lock:
                pending_crossings[symbol].pop(key, None)
            continue
        crossing_pos = completed.index.get_loc(crossing_time)
        age = (len(completed) - 1) - crossing_pos
        if age > FVG_LOOKAHEAD:
            with state_lock:
                pending_crossings[symbol].pop(key, None)
            log_msg(f"[{symbol}] Setup expired; no matching FVG within {FVG_LOOKAHEAD} candles.")
            continue

        fvg = find_matching_fvg(completed, setup["fvg_direction"], crossing_time,
                                FVG_LOOKBACK, FVG_LOOKAHEAD)
        if fvg is None:
            continue
        resolved.append((key, setup, fvg))

    by_fvg = {}
    for key, setup, fvg in resolved:
        sid = make_setup_id(symbol, setup, fvg)
        prev = by_fvg.get(sid)
        if prev is None or pd.Timestamp(setup["time"]) > pd.Timestamp(prev[1]["time"]):
            by_fvg[sid] = (key, setup, fvg)

    for setup_id, (key, setup, fvg) in by_fvg.items():
        with alert_lock:
            if setup_id in sending_setups:
                continue
            sending_setups.add(setup_id)

        try:
            try:
                claimed = claim_setup(setup_id)
            except sqlite3.Error as exc:
                log_msg(f"[{symbol}] Could not claim alert safely (SQLite): {exc}")
                continue

            if not claimed:
                _remove_pending_for_fvg(symbol, fvg, completed)
                continue

            alert_close_time = latest_time + pd.Timedelta(minutes=3)

            # Re-check M5 at alert close using closed M5 candles <= alert close.
            # get_m5_context_at now fetches 1000 candles and returns eligible_frame for swing search.
            m5_ctx = get_m5_context_at(symbol, alert_close_time, force_refresh=True)
            if m5_ctx is None:
                update_setup_status(setup_id, "failed")
                log_msg(f"[{symbol}] M5 data unavailable/stale at alert close; alert withheld (will retry).")
                continue
            if ((setup["trend"] == "bullish" and m5_ctx["close"] <= m5_ctx["sma50"])
                    or (setup["trend"] == "bearish" and m5_ctx["close"] >= m5_ctx["sma50"])):
                update_setup_status(setup_id, "failed")
                with state_lock:
                    pending_crossings[symbol].pop(key, None)
                log_msg(f"[{symbol}] M5 trend flipped since crossing; setup dropped.")
                continue

            probability, raw_score, tier, features = evaluate_pair_ml_setup(
                symbol, setup, fvg, completed, alert_close_time, m5_context=m5_ctx
            )
            if features.get("ML Status") != "SUCCESS" or not np.isfinite(probability):
                update_setup_status(setup_id, "failed")
                continue

            regime = "Post-Cross FVG" if fvg["time"] > setup["time"] else "Pre/At-Cross FVG"
            fvg_close_uk = (fvg["time"] + pd.Timedelta(minutes=3)).tz_convert("Europe/London")
            now_uk = pd.Timestamp.now(tz="Europe/London")
            delay_seconds = max(0.0, (now_uk - fvg_close_uk).total_seconds())
            delivery_latency = max(0.0, (pd.Timestamp.now(tz="UTC") - alert_close_time).total_seconds())

            # ------------------------------------------------------------------ #
            # Build Telegram message with v4 M5 swing line
            # ------------------------------------------------------------------ #
            has_swing = features.get("Has_Unbroken_M5_Swing", 0.0)
            swing_pips = features.get("M5_Next_Swing_Dist_Pips", np.nan)
            swing_level = features.get("M5_Next_Swing_Level", np.nan)

            if has_swing == 1.0 and np.isfinite(swing_pips) and np.isfinite(swing_level):
                swing_line = f"• Next M5 Swing: {swing_pips:.1f} pips ({swing_level:.3f})"
            else:
                swing_line = "• Next M5 Swing: Open Sky (No unbroken M5 swing)"

            message = (
                f"{symbol} - {setup['alert_label']}\n"
                f"• ML 60m Revisit Est: {probability:.1%}\n"
                f"• Signal Tier: {tier}\n"
                f"• Trend (M5 SMA50): {setup['trend'].upper()}\n"
                f"• FVG: {fvg['type']} ({fvg['bottom']:.3f} - {fvg['top']:.3f})\n"
                f"{swing_line}\n"
            )

            if send_telegram(message):
                update_setup_status(setup_id, "sent")
                removed = _remove_pending_for_fvg(symbol, fvg, completed)
                with state_lock:
                    pending_crossings[symbol].pop(key, None)
                pair_status[symbol]["last_alert"] = datetime.now(
                    ZoneInfo("Europe/London")).strftime("%Y-%m-%d %H:%M:%S UK")
                features = dict(features)
                features["Delivery Latency (Secs)"] = round(delivery_latency, 2)
                alert_record = {
                    "setup_id": setup_id,
                    "symbol": symbol,
                    "alert_label": setup["alert_label"],
                    "fvg_type": fvg["type"],
                    "fvg_bottom": fvg["bottom"],
                    "fvg_top": fvg["top"],
                    "alert_close_time": alert_close_time,
                    "expires_at": alert_close_time + pd.Timedelta(minutes=60),
                    "ml_prob": probability,
                    "confidence_tier": tier,
                    "delivery_latency": round(delivery_latency, 2),
                    "features": features
                }
                with tracked_lock:
                    tracked_alerts.append(alert_record)
                persist_tracked_alert(alert_record)
                log_msg(f"[{symbol}] Telegram alert sent once | {fvg['type']} | {regime} | "
                        f"score={raw_score:.3f} | dedup removed {removed} pending crossing(s) | "
                        f"time since FVG close {delay_seconds:.0f}s | "
                        f"swing={'found' if has_swing == 1.0 else 'open sky'}")
            else:
                update_setup_status(setup_id, "failed")
                log_msg(f"[{symbol}] Telegram send failed; setup remains pending for retry.")
        finally:
            with alert_lock:
                sending_setups.discard(setup_id)

    pair_status[symbol]["scanner_status"] = "Idle — monitoring"


def run_fvg_scanner():
    initialise_alert_db()
    load_ml_models(force=True)
    restore_tracked_alerts()
    log_msg("Scanner started: EUR_JPY and GBP_JPY are both enabled.")
    last_db_cleanup = 0.0

    while True:
        cycle_start = time.monotonic()
        if cycle_start - last_db_cleanup >= DB_CLEANUP_INTERVAL_SECONDS:
            try:
                cleanup_expired_setup_records()
            except sqlite3.Error as exc:
                log_msg(f"SQLite cleanup error: {exc}")
            try:
                load_ml_models()
            except Exception as exc:
                log_msg(f"Model reload error: {type(exc).__name__}: {exc}")
            last_db_cleanup = cycle_start
        if not is_trading_time():
            for pair in AVAILABLE_PAIRS:
                pair_status[pair]["scanner_status"] = "Paused (outside UK 07:00–20:00)"
        else:
            for pair in AVAILABLE_PAIRS:
                try:
                    process_pair(pair)
                except Exception as exc:
                    pair_status[pair]["scanner_status"] = "Scanner error"
                    log_msg(f"[{pair}] Scanner error: {type(exc).__name__}: {exc}")

        try:
            check_tracked_alerts()
        except Exception as exc:
            log_msg(f"Revisit tracker error: {type(exc).__name__}: {exc}")

        elapsed = time.monotonic() - cycle_start
        time.sleep(max(1, SCAN_INTERVAL - elapsed))


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="theme-color" content="#080d18">
    <title>FX Pulse | Trading Intelligence</title>

    <style>
        :root {
            --bg: #080d18;
            --bg-secondary: #0c1424;
            --panel: rgba(16, 27, 45, 0.88);
            --panel-hover: rgba(20, 35, 57, 0.96);
            --cyan: #00e5ff;
            --blue: #3984ff;
            --purple: #a855f7;
            --green: #00f5a0;
            --red: #ff4d6d;
            --yellow: #ffbd4a;
            --text: #f1f5f9;
            --muted: #8493a8;
            --border: rgba(148, 163, 184, 0.13);
            --log-bg: #050a13;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        html {
            scroll-behavior: smooth;
        }

        body {
            min-height: 100vh;
            font-family: Inter, -apple-system, BlinkMacSystemFont,
                'Segoe UI', Roboto, sans-serif;
            background:
                radial-gradient(ellipse at 10% 10%,
                    rgba(0, 229, 255, .08), transparent 38%),
                radial-gradient(ellipse at 90% 85%,
                    rgba(168, 85, 247, .09), transparent 38%),
                var(--bg);
            background-attachment: fixed;
            color: var(--text);
            padding: 26px;
            overflow-x: hidden;
        }

        /* Background ambient effects */

        .fx-glow {
            position: fixed;
            width: 300px;
            height: 300px;
            border-radius: 50%;
            filter: blur(110px);
            opacity: .15;
            pointer-events: none;
            z-index: -1;
            animation: floatGlow 14s ease-in-out infinite alternate;
        }

        .fx-glow.cyan {
            background: var(--cyan);
            top: 8%;
            left: -130px;
        }

        .fx-glow.purple {
            background: var(--purple);
            right: -130px;
            bottom: 5%;
            animation-delay: -7s;
        }

        @keyframes floatGlow {
            0% {
                transform: translate(0, 0) scale(1);
            }
            50% {
                transform: translate(70px, 50px) scale(1.2);
            }
            100% {
                transform: translate(-20px, 100px) scale(.9);
            }
        }

        /* Main layout */

        .dashboard {
            max-width: 1500px;
            margin: auto;
            position: relative;
            z-index: 1;
        }

        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 20px;
            margin-bottom: 28px;
            flex-wrap: wrap;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 15px;
        }

        .brand-icon {
            width: 48px;
            height: 48px;
            display: grid;
            place-items: center;
            border-radius: 14px;
            background: linear-gradient(135deg, #00c6e8, #6654ed);
            color: white;
            font-size: 23px;
            font-weight: 900;
            box-shadow: 0 0 25px rgba(0, 229, 255, .2);
        }

        .brand-name {
            font-size: 1.65rem;
            font-weight: 850;
            letter-spacing: 2px;
            background: linear-gradient(
                90deg,
                #fff,
                var(--cyan),
                #fff,
                var(--purple),
                #fff
            );
            background-size: 300% auto;
            color: transparent;
            background-clip: text;
            -webkit-background-clip: text;
            animation: logoShine 6s linear infinite;
        }

        @keyframes logoShine {
            to {
                background-position: 300% center;
            }
        }

        .brand-subtitle {
            color: var(--muted);
            font-size: .75rem;
            letter-spacing: 2px;
            margin-top: 3px;
        }

        .header-right {
            display: flex;
            align-items: center;
            gap: 16px;
            flex-wrap: wrap;
        }

        .live-indicator {
            display: flex;
            align-items: center;
            gap: 9px;
            padding: 10px 15px;
            border: 1px solid rgba(0, 245, 160, .2);
            background: rgba(0, 245, 160, .05);
            border-radius: 30px;
            color: var(--green);
            font-size: .75rem;
            font-weight: 700;
            letter-spacing: 1px;
        }

        .status-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: var(--green);
            box-shadow: 0 0 10px var(--green);
            animation: statusPulse 1.5s ease-in-out infinite;
            display: inline-block;
            flex-shrink: 0;
        }

        .status-dot.warning {
            background: var(--yellow);
            box-shadow: 0 0 10px var(--yellow);
        }

        .status-dot.offline {
            background: var(--red);
            box-shadow: 0 0 10px var(--red);
            animation: none;
        }

        @keyframes statusPulse {
            0%, 100% {
                opacity: 1;
                transform: scale(1);
            }
            50% {
                opacity: .45;
                transform: scale(1.4);
            }
        }

        .clock {
            color: var(--muted);
            font-size: .85rem;
            font-variant-numeric: tabular-nums;
        }

        /* Main grid */

        .main-grid {
            display: grid;
            grid-template-columns: minmax(320px, .9fr) minmax(0, 1.6fr);
            gap: 22px;
            align-items: stretch;
        }

        .left-column {
            display: flex;
            flex-direction: column;
            gap: 20px;
            min-width: 0;
        }

        .right-column {
            min-width: 0;
        }

        .panel {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 17px;
            padding: 22px;
            backdrop-filter: blur(16px);
            box-shadow: 0 10px 35px rgba(0, 0, 0, .2);
            transition:
                transform .3s ease,
                border-color .3s ease,
                box-shadow .3s ease;
            min-width: 0;
        }

        .panel:hover {
            border-color: rgba(0, 229, 255, .28);
            box-shadow: 0 12px 38px rgba(0, 229, 255, .06);
        }

        .panel-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 18px;
            flex-wrap: wrap;
        }

        .panel-title {
            font-size: .88rem;
            font-weight: 750;
            letter-spacing: 1.3px;
            text-transform: uppercase;
            color: #e2e8f0;
        }

        .panel-tag {
            color: var(--cyan);
            font-size: .65rem;
            letter-spacing: 1px;
            font-weight: 700;
            background: rgba(0, 229, 255, .08);
            padding: 5px 9px;
            border-radius: 6px;
        }

        .section-divider {
            border: 0;
            border-top: 1px solid var(--border);
            margin: 22px 0;
        }

        /* Pair selector */

        .control-group {
            display: flex;
            gap: 10px;
        }

        select {
            flex: 1;
            min-width: 0;
            padding: 12px 14px;
            background: #080f1d;
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 9px;
            font-size: .9rem;
            outline: none;
            cursor: pointer;
        }

        select:focus {
            border-color: var(--cyan);
            box-shadow: 0 0 0 3px rgba(0, 229, 255, .08);
        }

        button {
            padding: 12px 20px;
            border: 0;
            border-radius: 9px;
            background: linear-gradient(135deg, #00bcd4, #3975ee);
            color: white;
            font-size: .85rem;
            font-weight: 750;
            cursor: pointer;
            transition: all .25s ease;
            white-space: nowrap;
        }

        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(0, 229, 255, .2);
        }

        button:active {
            transform: scale(.97);
        }

        /* Scanner activity waveform */

        .activity-box {
            background: rgba(5, 10, 19, .6);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 14px;
            margin-top: 17px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }

        .activity-label {
            color: var(--muted);
            font-size: .72rem;
            letter-spacing: 1px;
        }

        .activity-value {
            color: var(--green);
            font-size: .78rem;
            font-weight: 750;
            margin-top: 5px;
        }

        .market-wave {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 4px;
            height: 45px;
            flex-shrink: 0;
        }

        .market-wave span {
            display: block;
            width: 4px;
            height: 12px;
            border-radius: 8px;
            background: linear-gradient(
                180deg,
                var(--cyan),
                var(--purple)
            );
            box-shadow: 0 0 8px rgba(0, 229, 255, .35);
            animation: waveMove .9s ease-in-out infinite alternate;
        }

        .market-wave span:nth-child(2n) {
            animation-delay: -.3s;
        }

        .market-wave span:nth-child(3n) {
            animation-delay: -.6s;
        }

        .market-wave span:nth-child(4n) {
            animation-delay: -.45s;
        }

        @keyframes waveMove {
            from {
                height: 7px;
                opacity: .5;
            }
            to {
                height: 40px;
                opacity: 1;
            }
        }

        /* Pair status cards */

        #pair-status-container {
            display: grid;
            grid-template-columns: 1fr;
            gap: 10px;
        }

        .pair-card {
            background: rgba(5, 12, 24, .72);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 15px;
            transition: all .25s ease;
            animation: cardEnter .5s ease both;
        }

        .pair-card:hover {
            border-color: rgba(0, 229, 255, .35);
            transform: translateY(-3px);
            background: var(--panel-hover);
        }

        .pair-card-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin-bottom: 10px;
        }

        .pair-name {
            font-size: 1rem;
            font-weight: 800;
            letter-spacing: .7px;
        }

        .pair-health {
            font-size: .72rem;
            font-weight: 700;
        }

        .pair-info {
            color: var(--muted);
            font-size: .78rem;
            line-height: 1.8;
        }

        .pair-last-alert {
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid var(--border);
            color: #b8c6d8;
            font-size: .72rem;
        }

        @keyframes cardEnter {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        /* Health status rows */

        .status-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            padding: 12px 0;
            border-bottom: 1px solid var(--border);
        }

        .status-row:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }

        .status-label {
            color: var(--muted);
            font-size: .82rem;
        }

        .status-val {
            font-size: .82rem;
            font-weight: 750;
            text-align: right;
            overflow-wrap: anywhere;
        }

        .status-value-wrap {
            display: flex;
            align-items: center;
            gap: 8px;
            text-align: right;
        }

        /* Scanner task */

        .task-value {
            color: var(--yellow);
        }

        /* News cards */

        #news-container {
            display: flex;
            flex-direction: column;
            gap: 9px;
        }

        .news-card {
            background: rgba(5, 12, 24, .72);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 13px;
            transition: border-color .2s ease;
        }

        .news-card:hover {
            border-color: rgba(0, 229, 255, .3);
        }

        .news-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            margin-bottom: 8px;
            flex-wrap: wrap;
        }

        .news-impact {
            font-size: .7rem;
            font-weight: 800;
            letter-spacing: .7px;
        }

        .news-status {
            font-size: .7rem;
            font-weight: 700;
        }

        .news-title {
            font-size: .83rem;
            font-weight: 650;
            margin-bottom: 8px;
        }

        .news-meta {
            display: flex;
            justify-content: space-between;
            gap: 8px;
            flex-wrap: wrap;
            color: var(--muted);
            font-size: .72rem;
        }

        .empty-news {
            color: var(--green);
            font-size: .82rem;
            padding: 12px 0;
        }

        /* Logs panel */

        .logs-panel {
            height: 100%;
            display: flex;
            flex-direction: column;
            min-height: 600px;
        }

        .logs-heading-right {
            display: flex;
            align-items: center;
            gap: 9px;
        }

        .terminal-label {
            color: var(--green);
            font-size: .67rem;
            font-weight: 750;
            letter-spacing: 1px;
        }

        #log-container {
            position: relative;
            overflow: auto;
            flex: 1;
            min-height: 450px;
            max-height: 75vh;
            padding: 18px;
            border: 1px solid rgba(0, 229, 255, .12);
            border-radius: 12px;
            background: var(--log-bg);
            color: #a3e6b5;
            font-family: 'Consolas', 'Monaco', monospace;
            font-size: .79rem;
            line-height: 1.9;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            box-shadow: inset 0 0 30px rgba(0, 0, 0, .35);
        }

        /* Scanner sweep over logs */

        .logs-panel #log-container::after {
            content: "";
            position: absolute;
            top: -100%;
            left: 0;
            width: 100%;
            height: 75%;
            pointer-events: none;
            background: linear-gradient(
                180deg,
                transparent,
                rgba(0, 229, 255, .055),
                transparent
            );
            animation: scannerSweep 6s linear infinite;
        }

        @keyframes scannerSweep {
            0% {
                top: -100%;
            }
            100% {
                top: 150%;
            }
        }

        /* Live Revisit Report Panel */

        .revisit-panel {
            margin-top: 22px;
        }

        .revisit-actions {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }

        .download-btn {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 8px 14px;
            border-radius: 8px;
            background: rgba(0, 229, 255, .1);
            border: 1px solid rgba(0, 229, 255, .28);
            color: var(--cyan);
            text-decoration: none;
            font-size: .74rem;
            font-weight: 700;
            letter-spacing: .5px;
            transition: all .2s ease;
        }

        .download-btn:hover {
            background: rgba(0, 229, 255, .18);
            transform: translateY(-1px);
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(120px, 1fr));
            gap: 12px;
            margin-bottom: 18px;
        }

        .kpi-card {
            background: rgba(5, 12, 24, .72);
            border: 1px solid var(--border);
            border-radius: 11px;
            padding: 13px 15px;
        }

        .kpi-label {
            color: var(--muted);
            font-size: .68rem;
            letter-spacing: .9px;
            text-transform: uppercase;
            margin-bottom: 6px;
        }

        .kpi-value {
            font-size: 1.25rem;
            font-weight: 800;
            font-variant-numeric: tabular-nums;
        }

        .revisit-table-wrap {
            overflow-x: auto;
            border: 1px solid var(--border);
            border-radius: 12px;
            background: rgba(5, 10, 19, .65);
        }

        .revisit-table {
            width: 100%;
            border-collapse: collapse;
            font-size: .78rem;
            min-width: 780px;
        }

        .revisit-table th {
            text-align: left;
            padding: 12px 14px;
            color: var(--muted);
            font-size: .69rem;
            font-weight: 750;
            letter-spacing: .9px;
            text-transform: uppercase;
            border-bottom: 1px solid var(--border);
            background: rgba(8, 15, 29, .85);
        }

        .revisit-table td {
            padding: 12px 14px;
            border-bottom: 1px solid var(--border);
            color: #dbe4f0;
            font-variant-numeric: tabular-nums;
        }

        .revisit-table tr:last-child td {
            border-bottom: none;
        }

        .revisit-table tbody tr:hover {
            background: rgba(0, 229, 255, .04);
        }

        .outcome-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: .7rem;
            font-weight: 800;
            letter-spacing: .5px;
            white-space: nowrap;
        }

        .outcome-revisited {
            background: rgba(0, 245, 160, .12);
            color: var(--green);
            border: 1px solid rgba(0, 245, 160, .3);
        }

        .outcome-missed {
            background: rgba(255, 77, 109, .12);
            color: var(--red);
            border: 1px solid rgba(255, 77, 109, .3);
        }

        .outcome-tracking {
            background: rgba(255, 189, 74, .12);
            color: var(--yellow);
            border: 1px solid rgba(255, 189, 74, .3);
        }

        .empty-report {
            padding: 26px 16px;
            text-align: center;
            color: var(--muted);
            font-size: .82rem;
        }

        /* Scrollbars */

        ::-webkit-scrollbar {
            width: 7px;
            height: 7px;
        }

        ::-webkit-scrollbar-track {
            background: #080f1d;
            border-radius: 5px;
        }

        ::-webkit-scrollbar-thumb {
            background: #263c55;
            border-radius: 5px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: var(--cyan);
        }

        /* Footer */

        .footer {
            display: flex;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
            padding: 20px 4px 5px;
            color: #65758b;
            font-size: .7rem;
            letter-spacing: .5px;
        }

        /* Responsive layout */

        @media (max-width: 1050px) {
            .main-grid {
                grid-template-columns: 1fr;
            }

            .logs-panel {
                min-height: 480px;
            }

            #log-container {
                min-height: 380px;
                max-height: 55vh;
            }

            .kpi-grid {
                grid-template-columns: repeat(3, minmax(110px, 1fr));
            }
        }

        @media (max-width: 600px) {
            body {
                padding: 15px;
            }

            .header {
                align-items: flex-start;
                margin-bottom: 20px;
            }

            .brand-name {
                font-size: 1.35rem;
            }

            .brand-icon {
                width: 42px;
                height: 42px;
                font-size: 20px;
            }

            .header-right {
                width: 100%;
                justify-content: space-between;
            }

            .panel {
                padding: 17px;
                border-radius: 14px;
            }

            .main-grid {
                gap: 16px;
            }

            .left-column {
                gap: 16px;
            }

            .control-group {
                flex-direction: column;
            }

            .control-group button {
                width: 100%;
            }

            .status-row {
                align-items: flex-start;
            }

            .status-val {
                max-width: 58%;
            }

            .logs-panel {
                min-height: 430px;
            }

            #log-container {
                min-height: 330px;
                max-height: 55vh;
                font-size: .72rem;
                padding: 13px;
            }

            .kpi-grid {
                grid-template-columns: repeat(2, minmax(110px, 1fr));
            }

            .footer {
                flex-direction: column;
            }
        }

        /* Accessibility */

        @media (prefers-reduced-motion: reduce) {
            *,
            *::before,
            *::after {
                animation-duration: .01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: .01ms !important;
                scroll-behavior: auto !important;
            }
        }
    </style>
</head>

<body>

    <div class="fx-glow cyan"></div>
    <div class="fx-glow purple"></div>

    <div class="dashboard">

        <!-- HEADER -->

        <header class="header">

            <div class="brand">
                <div class="brand-icon">FX</div>

                <div>
                    <div class="brand-name">FX PULSE</div>
                    <div class="brand-subtitle">
                        INTELLIGENT TRADING ALERT SYSTEM
                    </div>
                </div>
            </div>

            <div class="header-right">

                <div class="live-indicator">
                    <span class="status-dot"></span>
                    SYSTEM MONITOR
                </div>

                <div class="clock" id="uk-clock">
                    UK TIME --:--:--
                </div>

            </div>

        </header>


        <!-- MAIN DASHBOARD -->

        <main class="main-grid">

            <!-- LEFT COLUMN -->

            <div class="left-column">

                <!-- SCANNER CONTROL PANEL -->

                <section class="panel">

                    <div class="panel-heading">
                        <h2 class="panel-title">Dashboard View</h2>
                        <span class="panel-tag">DUAL PAIR</span>
                    </div>

                    <p style="color:var(--muted);font-size:.8rem;margin-bottom:15px;">
                        Both currency pairs are scanned independently.
                        Select a pair to change the dashboard view.
                    </p>

                    <div class="control-group">

                        <select id="symbol-select">
                            {% for pair in pairs %}
                            <option value="{{ pair }}"
                                {% if pair == current_symbol %}selected{% endif %}>
                                {{ pair }}
                            </option>
                            {% endfor %}
                        </select>

                        <button id="apply-button" onclick="updateSymbol()">
                            Apply
                        </button>

                    </div>

                    <div class="activity-box">

                        <div>
                            <div class="activity-label">SCANNER ACTIVITY</div>
                            <div class="activity-value">
                                MONITORING MARKETS
                            </div>
                        </div>

                        <div class="market-wave" aria-label="Animated visual activity indicator">
                            <span></span><span></span><span></span><span></span>
                            <span></span><span></span><span></span><span></span>
                            <span></span><span></span><span></span><span></span>
                            <span></span><span></span><span></span><span></span>
                        </div>

                    </div>

                    <hr class="section-divider">

                    <!-- BOTH PAIR SCANNERS -->

                    <div class="panel-heading">
                        <h2 class="panel-title">Pair Scanners</h2>
                        <span class="panel-tag">LIVE STATUS</span>
                    </div>

                    <div id="pair-status-container">
                        <div style="color:var(--muted);font-size:.8rem;">
                            Loading pair status...
                        </div>
                    </div>

                </section>


                <!-- API AND ML HEALTH -->

                <section class="panel">

                    <div class="panel-heading">
                        <h2 class="panel-title">API & ML Health</h2>
                        <span class="panel-tag">SELECTED PAIR</span>
                    </div>

                    <div class="status-row">
                        <span class="status-label">OANDA API</span>
                        <div class="status-value-wrap">
                            <span class="status-dot" id="oanda-dot"></span>
                            <span class="status-val" id="oanda-health">...</span>
                        </div>
                    </div>

                    <div class="status-row">
                        <span class="status-label">Telegram API</span>
                        <div class="status-value-wrap">
                            <span class="status-dot" id="tele-dot"></span>
                            <span class="status-val" id="tele-health">...</span>
                        </div>
                    </div>

                    <div class="status-row">
                        <span class="status-label">ML Revisit Engine</span>
                        <div class="status-value-wrap">
                            <span class="status-dot" id="ml-dot"></span>
                            <span class="status-val" id="ml-health">...</span>
                        </div>
                    </div>

                    <hr class="section-divider">

                    <div class="panel-heading">
                        <h2 class="panel-title">Scanner Activity</h2>
                        <span class="panel-tag">ENGINE</span>
                    </div>

                    <div class="status-row">
                        <span class="status-label">Current Task</span>
                        <span class="status-val task-value" id="scan-task">...</span>
                    </div>

                    <div class="status-row">
                        <span class="status-label">M5 Trend Filter</span>
                        <span class="status-val" id="m5-trend">...</span>
                    </div>

                </section>


                <!-- ECONOMIC CALENDAR -->

                <section class="panel">

                    <div class="panel-heading">
                        <h2 class="panel-title">Economic Calendar</h2>
                        <span class="panel-tag">UK TIME</span>
                    </div>

                    <div id="news-container">
                        <div style="color:var(--muted);font-size:.8rem;">
                            Checking calendar...
                        </div>
                    </div>

                </section>

            </div>


            <!-- RIGHT COLUMN: SYSTEM LOGS -->

            <div class="right-column">

                <section class="panel logs-panel">

                    <div class="panel-heading">

                        <div>
                            <h2 class="panel-title">System Logs</h2>
                            <p style="color:var(--muted);font-size:.75rem;margin-top:5px;">
                                Real-time scanner activity and system events
                            </p>
                        </div>

                        <div class="logs-heading-right">
                            <span class="status-dot"></span>
                            <span class="terminal-label">LIVE TERMINAL</span>
                        </div>

                    </div>

                    <div id="log-container">
                        Loading logs...
                    </div>

                </section>

            </div>

        </main>


        <!-- LIVE FVG REVISIT REPORT -->

        <section class="panel revisit-panel">

            <div class="panel-heading">
                <div>
                    <h2 class="panel-title">Live FVG Revisit Report</h2>
                    <p style="color:var(--muted);font-size:.75rem;margin-top:5px;">
                        60-minute M1 verification of sent alerts (live tracking + completed CSV log)
                    </p>
                </div>

                <div class="revisit-actions">
                    <span class="panel-tag">60M TRACKER</span>
                    <a class="download-btn" href="/api/revisit-log/download">
                        ⬇ Download CSV
                    </a>
                </div>
            </div>

            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Tracking Now</div>
                    <div class="kpi-value" id="kpi-active" style="color:var(--yellow);">0</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Completed</div>
                    <div class="kpi-value" id="kpi-total">0</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Revisited</div>
                    <div class="kpi-value" id="kpi-revisited" style="color:var(--green);">0</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Missed</div>
                    <div class="kpi-value" id="kpi-missed" style="color:var(--red);">0</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Live Hit Rate</div>
                    <div class="kpi-value" id="kpi-winrate" style="color:var(--cyan);">--</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Avg ML Prob</div>
                    <div class="kpi-value" id="kpi-avgprob" style="color:var(--purple);">--</div>
                </div>
            </div>

            <div class="revisit-table-wrap">
                <table class="revisit-table">
                    <thead>
                        <tr>
                            <th>Alert Time (UTC)</th>
                            <th>Pair</th>
                            <th>Setup</th>
                            <th>FVG Zone</th>
                            <th>ML Prob</th>
                            <th>Signal Tier</th>
                            <th>Outcome</th>
                            <th>Time Taken</th>
                        </tr>
                    </thead>
                    <tbody id="revisit-table-body">
                        <tr>
                            <td colspan="8" class="empty-report">
                                No tracked or completed alerts yet. Outcomes will appear here automatically.
                            </td>
                        </tr>
                    </tbody>
                </table>
            </div>

        </section>


        <!-- FOOTER -->

        <footer class="footer">
            <span>FX PULSE · TRADING INTELLIGENCE SYSTEM</span>
            <span>EUR/JPY & GBP/JPY MONITORING</span>
        </footer>

    </div>


    <!-- JAVASCRIPT -->

    <script>

        // UK CLOCK

        function updateClock() {
            const now = new Date();

            const time = now.toLocaleTimeString('en-GB', {
                timeZone: 'Europe/London',
                hour: '2-digit',
                minute: '2-digit',
                second: '2-digit'
            });

            document.getElementById('uk-clock').innerText =
                'UK TIME ' + time;
        }

        updateClock();
        setInterval(updateClock, 1000);


        // UPDATE SELECTED PAIR

        function updateSymbol() {

            const newSymbol =
                document.getElementById("symbol-select").value;

            const btn = document.getElementById("apply-button");
            const originalText = btn.innerText;

            btn.innerText = "Applying...";
            btn.disabled = true;

            fetch('/api/settings', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    symbol: newSymbol
                })
            })

            .then(res => {
                if (!res.ok) {
                    throw new Error("Unable to update symbol");
                }
                return res.json();
            })

            .then(data => {

                btn.innerText = "Updated";

                const taskRow = document.getElementById('scan-task');

                taskRow.style.color = '#00f5a0';

                setTimeout(() => {
                    taskRow.style.color = '';
                    btn.innerText = originalText;
                    btn.disabled = false;
                }, 1500);

                fetchData();

            })

            .catch(error => {

                console.error("Symbol update error:", error);

                btn.innerText = "Error";

                setTimeout(() => {
                    btn.innerText = originalText;
                    btn.disabled = false;
                }, 2000);

            });

        }


        // RENDER ECONOMIC NEWS

        function renderNews(newsList, symbol) {

            const container =
                document.getElementById('news-container');

            if (!newsList || newsList.length === 0) {

                container.innerHTML = `
                    <div class="empty-news">
                        🟢 No High/Medium news today for ${symbol}
                    </div>
                `;

                return;
            }

            container.innerHTML = newsList.map(item => {

                const badgeColor =
                    item.impact === 'High' ? '#ff4d6d' : '#ffbd4a';

                const statusColor =
                    item.status === 'ACTIVE NOW'
                        ? '#ff4d6d'
                        : (item.status === 'Passed'
                            ? '#8493a8'
                            : '#ffbd4a');

                return `

                    <div class="news-card">

                        <div class="news-top">

                            <span class="news-impact"
                                style="color:${badgeColor};">
                                ${item.currency} • ${item.impact.toUpperCase()}
                            </span>

                            <span class="news-status"
                                style="color:${statusColor};">
                                ${item.status}
                            </span>

                        </div>

                        <div class="news-title">
                            ${item.title}
                        </div>

                        <div class="news-meta">

                            <span>
                                Time: <strong>${item.time_uk}</strong>
                            </span>

                            <span>
                                Avoid (±5m):
                                <strong>${item.window_uk}</strong>
                            </span>

                        </div>

                    </div>

                `;

            }).join('');

        }


        // RENDER BOTH PAIR STATUSES

        function renderPairStatuses(pairData) {

            const container =
                document.getElementById('pair-status-container');

            if (!pairData || Object.keys(pairData).length === 0) {

                container.innerHTML = `
                    <div style="color:var(--muted);font-size:.8rem;">
                        Pair status unavailable.
                    </div>
                `;

                return;
            }

            container.innerHTML = Object.entries(pairData).map(
                ([pair, info]) => {

                    const healthy =
                        info.oanda_health &&
                        info.oanda_health.includes('Healthy');

                    const healthColor =
                        healthy ? '#00f5a0' : '#ffbd4a';

                    const dotClass =
                        healthy ? 'status-dot' : 'status-dot warning';

                    return `

                        <div class="pair-card">

                            <div class="pair-card-top">

                                <span class="pair-name">
                                    ${pair}
                                </span>

                                <span class="pair-health"
                                    style="color:${healthColor};">
                                    <span class="${dotClass}"
                                        style="width:7px;height:7px;margin-right:5px;">
                                    </span>
                                    ${info.oanda_health || 'Unknown'}
                                </span>

                            </div>

                            <div class="pair-info">
                                Scanner: ${info.scanner_status || 'Unknown'}
                            </div>

                            <div class="pair-info">
                                M5 Trend: ${info.m5_trend || 'Unknown'}
                                · ML: ${info.ml_status || 'Unknown'}
                            </div>

                            <div class="pair-last-alert">
                                Last alert: ${info.last_alert || 'None yet'}
                            </div>

                        </div>

                    `;

                }

            ).join('');

        }


        // RENDER LIVE REVISIT REPORT

        function renderRevisitReport(report) {

            if (!report || !report.summary) return;

            const s = report.summary;
            document.getElementById('kpi-active').innerText = s.active_count ?? 0;
            document.getElementById('kpi-total').innerText = s.total ?? 0;
            document.getElementById('kpi-revisited').innerText = s.revisited ?? 0;
            document.getElementById('kpi-missed').innerText = s.missed ?? 0;
            document.getElementById('kpi-winrate').innerText =
                s.win_rate !== null && s.win_rate !== undefined ? `${s.win_rate}%` : '--';
            document.getElementById('kpi-avgprob').innerText =
                s.avg_ml_prob !== null && s.avg_ml_prob !== undefined ? `${s.avg_ml_prob}%` : '--';

            const tbody = document.getElementById('revisit-table-body');
            const rows = [...(report.active || []), ...(report.history || [])];

            if (rows.length === 0) {
                tbody.innerHTML = `
                    <tr>
                        <td colspan="8" class="empty-report">
                            No tracked or completed alerts yet. Outcomes will appear here automatically.
                        </td>
                    </tr>
                `;
                return;
            }

            tbody.innerHTML = rows.map(row => {
                const probText =
                    row.ml_prob !== null && row.ml_prob !== undefined
                        ? `${row.ml_prob}%`
                        : 'N/A';

                let badgeHtml = '';
                let timeText = '--';

                if (row.status === 'TRACKING') {
                    badgeHtml = `
                        <span class="outcome-badge outcome-tracking">
                            <span class="status-dot warning" style="width:6px;height:6px;"></span>
                            TRACKING (${row.mins_left}m left)
                        </span>
                    `;
                    timeText = 'In progress';
                } else if (row.status === 'REVISITED') {
                    badgeHtml = `
                        <span class="outcome-badge outcome-revisited">
                            ✅ REVISITED
                        </span>
                    `;
                    timeText = row.time_taken ? `${row.time_taken} min` : '--';
                } else {
                    badgeHtml = `
                        <span class="outcome-badge outcome-missed">
                            ❌ MISSED
                        </span>
                    `;
                    timeText = '60m+';
                }

                return `
                    <tr>
                        <td>${row.alert_time || '--'}</td>
                        <td><strong>${row.symbol || '--'}</strong></td>
                        <td>${row.direction || '--'}</td>
                        <td>${row.fvg_type || '--'}<br><span style="color:var(--muted);font-size:.72rem;">${row.fvg_zone || '--'}</span></td>
                        <td><strong>${probText}</strong></td>
                        <td>${row.tier || '--'}</td>
                        <td>${badgeHtml}</td>
                        <td>${timeText}</td>
                    </tr>
                `;
            }).join('');
        }


        // UPDATE STATUS INDICATORS

        function updateStatusDot(dotId, status, isHealthy) {

            const dot = document.getElementById(dotId);

            if (!dot) return;

            dot.className = 'status-dot';

            if (!isHealthy) {
                dot.classList.add('warning');
            }

            if (
                status &&
                (
                    status.includes('Error') ||
                    status.includes('Disconnected') ||
                    status.includes('Failed')
                )
            ) {
                dot.className = 'status-dot offline';
            }

        }


        // FETCH DASHBOARD DATA

        function fetchData() {

            fetch('/api/data')

                .then(res => {
                    if (!res.ok) {
                        throw new Error("Dashboard API unavailable");
                    }
                    return res.json();
                })

                .then(data => {

                    if (!data.state) return;

                    // Health values

                    document.getElementById('oanda-health').innerText =
                        data.state.oanda_health || 'Unknown';

                    document.getElementById('tele-health').innerText =
                        data.state.telegram_health || 'Unknown';

                    document.getElementById('ml-health').innerText =
                        data.state.ml_status || 'Unknown';

                    document.getElementById('scan-task').innerText =
                        data.state.scanner_status || 'Unknown';

                    document.getElementById('m5-trend').innerText =
                        data.state.m5_trend || 'Unknown';


                    // Health colours

                    const oandaHealthy =
                        data.state.oanda_health &&
                        !data.state.oanda_health.includes('Error');

                    const telegramHealthy =
                        data.state.telegram_health &&
                        !data.state.telegram_health.includes('Error');

                    const mlHealthy =
                        data.state.ml_status &&
                        data.state.ml_status.includes('Loaded');

                    document.getElementById('oanda-health').style.color =
                        oandaHealthy ? '#00f5a0' : '#ff4d6d';

                    document.getElementById('tele-health').style.color =
                        telegramHealthy ? '#00f5a0' : '#ff4d6d';

                    document.getElementById('ml-health').style.color =
                        mlHealthy ? '#00f5a0' : '#ffbd4a';


                    // Animated health indicators

                    updateStatusDot(
                        'oanda-dot',
                        data.state.oanda_health,
                        oandaHealthy
                    );

                    updateStatusDot(
                        'tele-dot',
                        data.state.telegram_health,
                        telegramHealthy
                    );

                    updateStatusDot(
                        'ml-dot',
                        data.state.ml_status,
                        mlHealthy
                    );
                    renderPairStatuses(data.pairs);

                    // Calendar

                    renderNews(
                        data.state.todays_news,
                        data.state.symbol
                    );

                    // Live Revisit Report

                    renderRevisitReport(data.revisit_report);


                    // Logs - preserve user's scroll position

                    const logBox =
                        document.getElementById('log-container');

                    const isScrolledToBottom =
                        logBox.scrollHeight -
                        logBox.clientHeight <=
                        logBox.scrollTop + 5;

                    if (Array.isArray(data.logs)) {
                        logBox.innerHTML =
                            data.logs.join('<br>');
                    }

                    if (isScrolledToBottom) {
                        logBox.scrollTop = logBox.scrollHeight;
                    }

                })

                .catch(error => {
                    console.error("Dashboard refresh error:", error);
                });

        }


        // INITIAL LOAD AND AUTOMATIC REFRESH

        fetchData();

        setInterval(fetchData, 3000);

    </script>

</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, pairs=AVAILABLE_PAIRS, current_symbol=app_state["symbol"])

@app.route('/api/data')
def api_data():
    selected = app_state["symbol"]
    selected_status = pair_status[selected]
    app_state["oanda_health"] = selected_status["oanda_health"]
    app_state["scanner_status"] = selected_status["scanner_status"]
    app_state["m5_trend"] = selected_status["m5_trend"]
    app_state["ml_status"] = selected_status["ml_status"]
    app_state["todays_news"] = get_todays_pair_news(selected, buffer_minutes=5)
    return jsonify({
        "state": app_state,
        "pairs": pair_status,
        "logs": list(system_logs),
        "revisit_report": get_revisit_report()
    })

@app.route('/api/revisit-log/download')
def download_revisit_log():
    if not os.path.exists(REVISIT_LOG_FILE):
        return "No revisit outcomes logged yet.", 404
    return send_file(
        REVISIT_LOG_FILE,
        mimetype="text/csv",
        as_attachment=True,
        download_name="live_revisit_log.csv"
    )

@app.route('/api/settings', methods=['POST'])
def api_settings():
    data = request.get_json(silent=True) or {}
    new_symbol = data.get("symbol")
    if new_symbol in AVAILABLE_PAIRS:
        app_state["symbol"] = new_symbol
        log_msg(f"Dashboard view changed to {new_symbol}; both pairs remain active.")
        return jsonify({"status": "success", "symbol": new_symbol})
    return jsonify({"status": "error",
                    "message": "Invalid symbol. Only EUR_JPY and GBP_JPY are enabled."}), 400

if __name__ == '__main__':
    scanner_thread = threading.Thread(target=run_fvg_scanner, name="fvg-scanner", daemon=True)
    scanner_thread.start()
    app.run(host='0.0.0.0', port=8001, debug=False, use_reloader=False)
