"""
chart_viewer_app.py - Unified Fused Application (Core + Updater + Tkinter + Streamlit)

Features:
  * Pickle binary cache acceleration for instant Streamlit & Tkinter loads
  * 30-Minute (30m) intraday historical data + Daily, Weekly, Monthly timeframes
  * Anti-overfitting ML pipeline (Purged Walk-Forward, Correlation Pruning,
    Feature Subsampling, Early Stopping, Train vs. OOS AUC Overfit Diagnostics)
  * Modernized Tkinter desktop GUI & Streamlit web dashboard

Usage:
  Desktop (Tkinter):   python chart_viewer_app.py
  Web (Streamlit):     streamlit run chart_viewer_app.py
  Headless Updater:    python chart_viewer_app.py --updater
"""

import os
import re
import sys
import math
import time
import json
import shutil
import pickle
import argparse
import sqlite3
import threading
import traceback
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    ARABIC_OK = True
except ImportError:
    ARABIC_OK = False


# ============================================================
# RUNTIME DETECTION (Streamlit vs Tkinter vs Updater)
# ============================================================

def _is_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return "streamlit" in sys.modules and any(
            "streamlit" in arg.lower() for arg in sys.argv
        )


# ============================================================
# SETTINGS & CONSTANTS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__)
)
DB_FILE = os.path.join(BASE_DIR, "chart_viewer.db")
PICKLE_DIR = os.path.join(BASE_DIR, "pickle_cache")
os.makedirs(PICKLE_DIR, exist_ok=True)

ARGAAM_URL = "https://www.argaam.com/ar/company/companies-prices"
ARGAAM_URL_EN = "https://www.argaam.com/en/company/companies-prices"

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

US_INCLUDE_ETFS = False
DOW_URL = "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average"
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NASDAQ100_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"

US_INDEX_LABELS = ("Dow Jones 30", "S&P 500", "Nasdaq 100")
US_ALL_LISTED = False
US_MIN_COMPANIES = 300

PRICE_COLS = ["Open", "High", "Low", "Close"]
ALL_COLS = PRICE_COLS + ["Volume"]

MAX_RETRIES = 3
CANDLES = 150

# Added 30m timeframe across the entire pipeline
TIMEFRAMES = ["30m", "Daily", "Weekly", "Monthly"]
TF_SHORT = {"30m": "30m", "Daily": "D", "Weekly": "W", "Monthly": "M"}

QUOTE_WORKERS = 5
QUOTE_BATCH = 100
DOWNLOAD_WORKERS = 4
CACHE_LIMIT = 400
ACTIVE_DAYS = 20
INACTIVE_RECHECK_DAYS = 7

LIVE_BATCH = 100
DEFAULT_LIVE_INTERVAL = 300
DEFAULT_AI_THRESHOLD = 0.55

LINE_COLOR = "#f59e0b"
SNAP_PIXELS = 50


# ============================================================
# PICKLE ACCELERATION ENGINE
# ============================================================

class PickleAccelerator:
    """High-speed binary cache layer using pickle to eliminate SQLite
    deserialization overhead on Streamlit reruns and Tkinter chart switches."""

    def __init__(self, cache_dir=PICKLE_DIR):
        self.cache_dir = cache_dir
        self.lock = threading.RLock()
        self._mem = {}  # L1 RAM cache -> L2 Pickle disk -> L3 SQLite

    def _path(self, namespace, key):
        safe_key = re.sub(r"[^A-Za-z0-9_.-]", "_", str(key))
        sub = os.path.join(self.cache_dir, namespace)
        os.makedirs(sub, exist_ok=True)
        return os.path.join(sub, f"{safe_key}.pkl")

    def get(self, namespace, key, version=None):
        mem_key = (namespace, key)
        with self.lock:
            if mem_key in self._mem:
                ver, val = self._mem[mem_key]
                if version is None or ver == version:
                    return val

            path = self._path(namespace, key)
            if not os.path.exists(path):
                return None
            try:
                with open(path, "rb") as fh:
                    payload = pickle.load(fh)
                if version is not None and payload.get("v") != version:
                    return None
                val = payload.get("data")
                if len(self._mem) > 1200:
                    self._mem.clear()
                self._mem[mem_key] = (payload.get("v"), val)
                return val
            except Exception:
                return None

    def set(self, namespace, key, data, version=None):
        mem_key = (namespace, key)
        with self.lock:
            self._mem[mem_key] = (version, data)
            path = self._path(namespace, key)
            tmp = f"{path}.{os.getpid()}.tmp"
            try:
                with open(tmp, "wb") as fh:
                    pickle.dump({"v": version, "data": data}, fh, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, path)
            except Exception:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass

    def invalidate(self, namespace, key=None):
        with self.lock:
            if key is not None:
                self._mem.pop((namespace, key), None)
                path = self._path(namespace, key)
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
            else:
                keys = [k for k in self._mem if k[0] == namespace]
                for k in keys:
                    self._mem.pop(k, None)
                sub = os.path.join(self.cache_dir, namespace)
                if os.path.isdir(sub):
                    shutil.rmtree(sub, ignore_errors=True)


PKL = PickleAccelerator()


# ============================================================
# MARKETS
# ============================================================

MARKETS = ["Saudi", "Egypt", "USA", "Metals"]

MARKET_LABELS = {
    "Saudi": "Saudi Market",
    "Egypt": "Egyptian Market",
    "USA": "US Market",
    "Metals": "Gold & Silver",
}

MARKET_FOLDERS = {
    "Saudi": "Saudi Market",
    "Egypt": "Egyptian Market",
    "USA": "US Market",
    "Metals": "Gold and Silver",
}

EGYPT_URL = "https://egksco-online.com/etrade/Sectors.aspx"

METALS = {
    "GC=F": "Gold (futures, USD/oz)",
    "SI=F": "Silver (futures, USD/oz)",
}

INDICES = {
    "Saudi": {
        "^TASI.SR": "TASI - Tadawul All Share Index",
    },
    "USA": {
        "^GSPC": "S&P 500 Index (SPX)",
        "^DJI": "Dow Jones Industrial Average",
        "^IXIC": "Nasdaq Composite",
        "^NDX": "Nasdaq 100",
    },
}

US_MARKET_INDEX = "^GSPC"

EGYPT_FALLBACK = {
    "COMI.CA": "Commercial International Bank (CIB)",
    "HRHO.CA": "EFG Holding",
    "TMGH.CA": "Talaat Moustafa Group",
    "EAST.CA": "Eastern Company",
    "SWDY.CA": "Elsewedy Electric",
    "ORWE.CA": "Oriental Weavers",
    "ABUK.CA": "Abou Kir Fertilizers",
    "MFPC.CA": "Misr Fertilizers (MOPCO)",
    "ETEL.CA": "Telecom Egypt",
    "PHDC.CA": "Palm Hills Developments",
    "ESRS.CA": "Ezz Steel",
    "FWRY.CA": "Fawry",
    "ORAS.CA": "Orascom Construction",
    "SKPC.CA": "Sidi Kerir Petrochemicals",
    "EFID.CA": "Edita Food Industries",
    "JUFO.CA": "Juhayna Food Industries",
    "EGAL.CA": "Egypt Aluminium",
    "EMFD.CA": "Emaar Misr for Development",
    "HELI.CA": "Heliopolis Housing",
    "AMOC.CA": "Alexandria Mineral Oils",
    "EKHO.CA": "Egyptian Kuwaiti Holding",
    "ISPH.CA": "Ibnsina Pharma",
    "CLHO.CA": "Cleopatra Hospital",
    "ORHD.CA": "Orascom Development Egypt",
    "MNHD.CA": "Madinet Masr",
    "ADIB.CA": "Abu Dhabi Islamic Bank - Egypt",
    "CIEB.CA": "Credit Agricole Egypt",
    "QNBE.CA": "QNB Alahli",
    "FAIT.CA": "Faisal Islamic Bank of Egypt",
    "HDBK.CA": "Housing and Development Bank",
}

US_DOW_FALLBACK = {
    "AAPL": "Apple Inc.",
    "AMGN": "Amgen Inc.",
    "AMZN": "Amazon.com, Inc.",
    "AXP": "American Express Company",
    "BA": "The Boeing Company",
    "CAT": "Caterpillar Inc.",
    "CRM": "Salesforce, Inc.",
    "CSCO": "Cisco Systems, Inc.",
    "CVX": "Chevron Corporation",
    "DIS": "The Walt Disney Company",
    "GS": "The Goldman Sachs Group, Inc.",
    "HD": "The Home Depot, Inc.",
    "HON": "Honeywell International Inc.",
    "IBM": "International Business Machines Corporation",
    "JNJ": "Johnson & Johnson",
    "JPM": "JPMorgan Chase & Co.",
    "KO": "The Coca-Cola Company",
    "MCD": "McDonald's Corporation",
    "MMM": "3M Company",
    "MRK": "Merck & Co., Inc.",
    "MSFT": "Microsoft Corporation",
    "NKE": "NIKE, Inc.",
    "NVDA": "NVIDIA Corporation",
    "PG": "The Procter & Gamble Company",
    "SHW": "The Sherwin-Williams Company",
    "TRV": "The Travelers Companies, Inc.",
    "UNH": "UnitedHealth Group Incorporated",
    "V": "Visa Inc.",
    "VZ": "Verizon Communications Inc.",
    "WMT": "Walmart Inc.",
}


def market_of(symbol):
    if symbol in METALS:
        return "Metals"
    if symbol.endswith(".SR"):
        return "Saudi"
    if symbol.endswith(".CA"):
        return "Egypt"
    return "USA"


def short_symbol(symbol):
    if symbol.endswith((".SR", ".CA")):
        return symbol[:-3]
    return symbol


ARABIC_CHARS = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
ARABIC_DIGITS = str.maketrans(
    "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
    "\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9",
    "01234567890123456789"
)


def fix_arabic(text):
    if not text or not ARABIC_OK or not ARABIC_CHARS.search(text):
        return text
    try:
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


AGG = {
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Volume": "sum",
}


def is_english_name(name):
    return (
        bool(name)
        and not ARABIC_CHARS.search(name)
        and re.search(r"[A-Za-z]", name) is not None
    )


def english_fallback(market, companies):
    if market != "Egypt":
        return companies
    return {
        s: (EGYPT_FALLBACK[s] if not is_english_name(n) and s in EGYPT_FALLBACK else n)
        for s, n in companies.items()
    }


def english_name(symbol):
    try:
        info = yf.Ticker(symbol).info or {}
    except Exception:
        return None
    for key in ("longName", "shortName"):
        name = str(info.get(key) or "").strip()
        if is_english_name(name):
            return name
    return None


def inactive_status(last_bar, checked, nodata):
    if not checked:
        return False
    try:
        checked_day = pd.Timestamp(checked)
    except (ValueError, TypeError):
        return False
    if pd.isna(checked_day):
        return False
    if (pd.Timestamp.now().normalize() - checked_day).days > INACTIVE_RECHECK_DAYS:
        return False
    if nodata:
        return True
    if not last_bar:
        return False
    return (checked_day - pd.Timestamp(last_bar)).days > ACTIVE_DAYS


# ============================================================
# DATABASE (SQLite + Pickle Cache Acceleration)
# ============================================================

class Database:
    """Thread-safe SQLite wrapper accelerated with Pickle binary caches."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(
            path,
            check_same_thread=False,
            timeout=30
        )
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.create_tables()

    def create_tables(self):
        with self.lock, self.conn:
            self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS companies (
                symbol TEXT PRIMARY KEY,
                name TEXT,
                updated TEXT
            );

            CREATE TABLE IF NOT EXISTS prices (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL, volume REAL,
                PRIMARY KEY (symbol, date)
            );

            CREATE TABLE IF NOT EXISTS prices_30m (
                symbol TEXT NOT NULL,
                ts TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL, volume REAL,
                PRIMARY KEY (symbol, ts)
            );

            CREATE TABLE IF NOT EXISTS quotes (
                symbol TEXT NOT NULL,
                ts TEXT NOT NULL,
                price REAL,
                pe REAL,
                PRIMARY KEY (symbol, ts)
            );

            CREATE TABLE IF NOT EXISTS market_returns (
                market TEXT NOT NULL,
                date TEXT NOT NULL,
                ret REAL,
                n INTEGER,
                PRIMARY KEY (market, date)
            );

            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trained TEXT,
                horizon INTEGER,
                n_samples INTEGER,
                metrics TEXT,
                blob BLOB,
                market TEXT DEFAULT 'Saudi'
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER,
                symbol TEXT,
                tf TEXT,
                direction INTEGER,
                bar_date TEXT,
                prob REAL,
                horizon INTEGER,
                logged TEXT,
                fwd REAL,
                hit INTEGER,
                UNIQUE (model_id, symbol, tf, direction, bar_date)
            );

            CREATE TABLE IF NOT EXISTS drawings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                tf TEXT NOT NULL,
                bar_date TEXT NOT NULL,
                kind TEXT NOT NULL,
                UNIQUE (symbol, tf, bar_date, kind)
            );

            CREATE TABLE IF NOT EXISTS symbol_status (
                symbol TEXT PRIMARY KEY,
                last_bar TEXT,
                checked TEXT,
                nodata INTEGER
            );

            CREATE TABLE IF NOT EXISTS index_members (
                symbol TEXT NOT NULL,
                index_name TEXT NOT NULL,
                PRIMARY KEY (symbol, index_name)
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT
            );

            CREATE TABLE IF NOT EXISTS signals (
                symbol TEXT NOT NULL,
                tf TEXT NOT NULL,
                bar_date TEXT,
                price REAL,
                chg REAL,
                buy INTEGER,
                sell INTEGER,
                buy_prob REAL,
                sell_prob REAL,
                updated TEXT,
                PRIMARY KEY (symbol, tf)
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                market TEXT,
                symbol TEXT,
                tf TEXT,
                kind TEXT,
                bar_date TEXT,
                price REAL,
                prob REAL,
                seen INTEGER DEFAULT 0,
                sent INTEGER DEFAULT 0,
                UNIQUE (symbol, tf, kind, bar_date)
            );
            """)

            columns = [row[1] for row in self.conn.execute("PRAGMA table_info(models)")]
            if "market" not in columns:
                self.conn.execute("ALTER TABLE models ADD COLUMN market TEXT DEFAULT 'Saudi'")

            columns = [row[1] for row in self.conn.execute("PRAGMA table_info(companies)")]
            if "name_en" not in columns:
                self.conn.execute("ALTER TABLE companies ADD COLUMN name_en TEXT")

    def close(self):
        with self.lock:
            try:
                self.conn.close()
            except Exception:
                pass

    # ---------------- companies ----------------

    def save_companies(self, companies):
        now = time.strftime("%Y-%m-%d %H:%M")
        rows = [(s, n, now) for s, n in companies.items()]
        with self.lock, self.conn:
            self.conn.executemany(
                "INSERT INTO companies (symbol, name, updated) VALUES (?,?,?) "
                "ON CONFLICT(symbol) DO UPDATE SET "
                "name = excluded.name, updated = excluded.updated",
                rows
            )
        PKL.invalidate("companies")

    def load_companies(self, market=None):
        cached = PKL.get("companies", f"list_{market or 'ALL'}")
        if cached is not None:
            return cached
        with self.lock:
            rows = self.conn.execute(
                "SELECT symbol, name FROM companies ORDER BY symbol"
            ).fetchall()
        out = {
            s: n for s, n in rows
            if market is None or market_of(s) == market
        }
        PKL.set("companies", f"list_{market or 'ALL'}", out)
        return out

    def replace_companies(self, market, companies, min_ratio=0.7):
        old = self.load_companies(market)
        stale = [s for s in old if s not in companies]
        if old and len(companies) < min_ratio * len(old):
            stale = []
        with self.lock, self.conn:
            self.conn.executemany("DELETE FROM companies WHERE symbol=?", [(s,) for s in stale])
        self.save_companies(companies)

    def companies_updated(self, market):
        with self.lock:
            rows = self.conn.execute("SELECT symbol, updated FROM companies").fetchall()
        stamps = [u for s, u in rows if u and market_of(s) == market]
        return max(stamps) if stamps else None

    def save_members(self, index_name, symbols):
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM index_members WHERE index_name=?", (index_name,))
            self.conn.executemany(
                "INSERT OR IGNORE INTO index_members VALUES (?,?)",
                [(s, index_name) for s in symbols]
            )
        PKL.invalidate("companies")

    def load_members(self, index_name):
        with self.lock:
            rows = self.conn.execute(
                "SELECT symbol FROM index_members WHERE index_name=?", (index_name,)
            ).fetchall()
        return {r[0] for r in rows}

    # ---------------- daily prices ----------------

    def save_prices(self, symbol, df):
        if df is None or df.empty:
            return
        rows = list(zip(
            [symbol] * len(df),
            df.index.strftime("%Y-%m-%d").tolist(),
            df["Open"].astype(float).tolist(),
            df["High"].astype(float).tolist(),
            df["Low"].astype(float).tolist(),
            df["Close"].astype(float).tolist(),
            df["Volume"].astype(float).tolist(),
        ))
        with self.lock, self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?)", rows)
        PKL.invalidate("prices_1d", symbol)

    def replace_prices(self, symbol, df):
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM prices WHERE symbol=?", (symbol,))
        self.save_prices(symbol, df)

    def last_price_date(self, symbol):
        with self.lock:
            row = self.conn.execute(
                "SELECT MAX(date) FROM prices WHERE symbol=?", (symbol,)
            ).fetchone()
        return row[0] if row and row[0] else None

    def load_prices(self, symbol):
        cached = PKL.get("prices_1d", symbol)
        if cached is not None:
            return cached
        with self.lock:
            rows = self.conn.execute(
                "SELECT date, open, high, low, close, volume "
                "FROM prices WHERE symbol=? ORDER BY date",
                (symbol,)
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=ALL_COLS)
        df = pd.DataFrame(rows, columns=["date"] + ALL_COLS)
        df.index = pd.to_datetime(df.pop("date"))
        PKL.set("prices_1d", symbol, df)
        return df

    # ---------------- 30-minute intraday prices ----------------

    def save_prices_30m(self, symbol, df):
        if df is None or df.empty:
            return
        rows = list(zip(
            [symbol] * len(df),
            df.index.strftime("%Y-%m-%d %H:%M").tolist(),
            df["Open"].astype(float).tolist(),
            df["High"].astype(float).tolist(),
            df["Low"].astype(float).tolist(),
            df["Close"].astype(float).tolist(),
            df["Volume"].astype(float).tolist(),
        ))
        with self.lock, self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO prices_30m VALUES (?,?,?,?,?,?,?)", rows)
        PKL.invalidate("prices_30m", symbol)

    def last_price_30m_ts(self, symbol):
        with self.lock:
            row = self.conn.execute(
                "SELECT MAX(ts) FROM prices_30m WHERE symbol=?", (symbol,)
            ).fetchone()
        return row[0] if row and row[0] else None

    def load_prices_30m(self, symbol):
        cached = PKL.get("prices_30m", symbol)
        if cached is not None:
            return cached
        with self.lock:
            rows = self.conn.execute(
                "SELECT ts, open, high, low, close, volume "
                "FROM prices_30m WHERE symbol=? ORDER BY ts",
                (symbol,)
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=ALL_COLS)
        df = pd.DataFrame(rows, columns=["ts"] + ALL_COLS)
        df.index = pd.to_datetime(df.pop("ts"))
        PKL.set("prices_30m", symbol, df)
        return df

    def load_prices_for_tf(self, symbol, tf):
        """Returns 30m DataFrame if tf == '30m', else Daily DataFrame."""
        if tf == "30m":
            return self.load_prices_30m(symbol)
        return self.load_prices(symbol)

    def last_dates_for(self, symbols):
        out = {}
        with self.lock:
            for symbol in symbols:
                row = self.conn.execute(
                    "SELECT MAX(date) FROM prices WHERE symbol=?", (symbol,)
                ).fetchone()
                if row and row[0]:
                    out[symbol] = row[0]
        return out

    def quotes_updated(self, symbols):
        newest = None
        with self.lock:
            for symbol in symbols:
                row = self.conn.execute(
                    "SELECT MAX(ts) FROM quotes WHERE symbol=?", (symbol,)
                ).fetchone()
                if row and row[0] and (newest is None or row[0] > newest):
                    newest = row[0]
        return newest

    def price_rows(self):
        with self.lock:
            d_cnt = self.conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
            m_cnt = self.conn.execute("SELECT COUNT(*) FROM prices_30m").fetchone()[0]
        return d_cnt + m_cnt

    # ---------------- quotes ----------------

    def save_quotes(self, rows):
        if not rows:
            return
        with self.lock, self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO quotes VALUES (?,?,?,?)", rows)

    def load_latest_quotes(self):
        with self.lock:
            rows = self.conn.execute(
                "SELECT q.symbol, q.price, q.pe FROM quotes q "
                "JOIN (SELECT symbol, MAX(ts) AS m FROM quotes GROUP BY symbol) t "
                "ON q.symbol = t.symbol AND q.ts = t.m"
            ).fetchall()
        return {s: (p, pe) for s, p, pe in rows}

    # ---------------- market index ----------------

    @staticmethod
    def _market_where(market):
        if market == "Saudi":
            return "symbol LIKE '%.SR' AND symbol NOT LIKE '^%'"
        if market == "Egypt":
            return "symbol LIKE '%.CA' AND symbol NOT LIKE '^%'"
        return "symbol IN ('GC=F', 'SI=F')"

    def rebuild_market(self, market):
        if market == "USA":
            with self.lock:
                rows = self.conn.execute(
                    "SELECT date, close FROM prices WHERE symbol=? ORDER BY date",
                    (US_MARKET_INDEX,)
                ).fetchall()
            if len(rows) < 3:
                return
            level = pd.Series([r[1] for r in rows], index=pd.to_datetime([r[0] for r in rows]))
            change = level.pct_change().dropna().clip(-0.11, 0.11)
            out = [(market, day.strftime("%Y-%m-%d"), float(r), 1) for day, r in change.items()]
        else:
            with self.lock:
                rows = self.conn.execute(
                    "SELECT symbol, date, close FROM prices WHERE " + self._market_where(market)
                ).fetchall()
            if not rows:
                return
            df = pd.DataFrame(rows, columns=["symbol", "date", "close"])
            wide = df.pivot(index="date", columns="symbol", values="close")
            wide.index = pd.to_datetime(wide.index)
            wide = wide.sort_index()
            returns = (wide / wide.shift(1) - 1).clip(-0.11, 0.11)
            minimum = {"Saudi": 20, "Egypt": 10}.get(market, 2)
            count = returns.notna().sum(axis=1)
            median = returns.median(axis=1).where(count >= minimum)
            out = [
                (market, day.strftime("%Y-%m-%d"), float(r), int(n))
                for day, r, n in zip(median.index, median.values, count.values)
                if pd.notna(r)
            ]

        with self.lock, self.conn:
            self.conn.execute("DELETE FROM market_returns WHERE market=?", (market,))
            self.conn.executemany("INSERT INTO market_returns VALUES (?,?,?,?)", out)
        PKL.invalidate("market_ret", market)

    def load_market(self, market):
        cached = PKL.get("market_ret", market)
        if cached is not None:
            return cached
        with self.lock:
            rows = self.conn.execute(
                "SELECT date, ret FROM market_returns WHERE market=? ORDER BY date",
                (market,)
            ).fetchall()
        if not rows:
            return None
        s = pd.Series([r[1] for r in rows], index=pd.to_datetime([r[0] for r in rows]))
        PKL.set("market_ret", market, s)
        return s

    # ---------------- chart lines (line tool) ----------------

    def add_line(self, symbol, tf, bar_date, kind):
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO drawings (symbol, tf, bar_date, kind) VALUES (?,?,?,?)",
                (symbol, tf, bar_date, kind)
            )

    def load_lines(self, symbol, tf):
        with self.lock:
            return self.conn.execute(
                "SELECT id, bar_date, kind FROM drawings WHERE symbol=? AND tf=? ORDER BY id",
                (symbol, tf)
            ).fetchall()

    def delete_line(self, line_id):
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM drawings WHERE id=?", (line_id,))

    def delete_last_line(self, symbol, tf):
        with self.lock, self.conn:
            self.conn.execute(
                "DELETE FROM drawings WHERE id = (SELECT MAX(id) FROM drawings WHERE symbol=? AND tf=?)",
                (symbol, tf)
            )

    def clear_lines(self, symbol, tf):
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM drawings WHERE symbol=? AND tf=?", (symbol, tf))

    # ---------------- active / inactive stocks ----------------

    def update_status(self, symbol, df):
        last = None
        if df is not None and not df.empty:
            last = df.index[-1].strftime("%Y-%m-%d")
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO symbol_status VALUES (?,?,?,?)",
                (symbol, last, time.strftime("%Y-%m-%d"), 0 if last else 1)
            )

    @staticmethod
    def _always_active(symbol):
        return symbol.startswith("^") or symbol in METALS

    def is_inactive(self, symbol):
        if self._always_active(symbol):
            return False
        with self.lock:
            row = self.conn.execute(
                "SELECT last_bar, checked, nodata FROM symbol_status WHERE symbol=?",
                (symbol,)
            ).fetchone()
        return bool(row) and inactive_status(*row)

    def inactive_symbols(self, market):
        with self.lock:
            rows = self.conn.execute(
                "SELECT symbol, last_bar, checked, nodata FROM symbol_status"
            ).fetchall()
        return {
            symbol
            for symbol, last_bar, checked, nodata in rows
            if market_of(symbol) == market
            and not self._always_active(symbol)
            and inactive_status(last_bar, checked, nodata)
        }

    # ---------------- settings / versions ----------------

    def get_setting(self, key, default=None):
        with self.lock:
            row = self.conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        if not row:
            return default
        try:
            value = json.loads(row[0])
        except (ValueError, TypeError):
            return default
        return default if value is None else value

    def set_setting(self, key, value):
        with self.lock, self.conn:
            self.conn.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, json.dumps(value)))

    def bump_version(self):
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO settings VALUES ('data_version', '1') "
                "ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1"
            )
        PKL.invalidate("signals")

    def data_version(self):
        with self.lock:
            version = self.conn.execute("SELECT value FROM settings WHERE key='data_version'").fetchone()
            alert = self.conn.execute("SELECT MAX(id) FROM alerts").fetchone()
        return (int(version[0]) if version else 0, alert[0] or 0)

    def selected_us_indices(self):
        chosen = self.get_setting("us_indices", list(US_INDEX_LABELS))
        return [x for x in US_INDEX_LABELS if x in chosen]

    # ---------------- English names / company lists ----------------

    def save_english_names(self, names):
        now = time.strftime("%Y-%m-%d %H:%M")
        rows = [(s, n, now, n) for s, n in names.items()]
        with self.lock, self.conn:
            self.conn.executemany(
                "INSERT INTO companies (symbol, name, updated, name_en) VALUES (?,?,?,?) "
                "ON CONFLICT(symbol) DO UPDATE SET name_en = excluded.name_en",
                rows
            )

    def load_english_names(self):
        with self.lock:
            rows = self.conn.execute(
                "SELECT symbol, name_en FROM companies WHERE name_en IS NOT NULL"
            ).fetchall()
        return {s: n for s, n in rows}

    def member_map(self):
        with self.lock:
            rows = self.conn.execute("SELECT symbol, index_name FROM index_members").fetchall()
        out = {}
        for symbol, label in rows:
            out.setdefault(symbol, []).append(label)
        return out

    def company_list(self, market):
        companies, _ = stored_company_list(self, market)
        if not companies and market == "Egypt":
            companies = {**INDICES.get(market, {}), **EGYPT_FALLBACK}
        if not companies and market == "USA":
            companies = {**INDICES.get(market, {}), **US_DOW_FALLBACK}
        indices = dict(INDICES.get(market, {}))
        rest = {s: n for s, n in sorted(companies.items()) if s not in indices}
        return {**indices, **rest}

    # ---------------- newest prices ----------------

    def last_dates(self):
        with self.lock:
            rows = self.conn.execute("SELECT symbol, MAX(date) FROM prices GROUP BY symbol").fetchall()
        return {s: d for s, d in rows if d}

    def latest_prices(self, days=25):
        cutoff = (pd.Timestamp.now().normalize() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        with self.lock:
            rows = self.conn.execute(
                "SELECT symbol, date, close FROM prices WHERE date >= ? ORDER BY symbol, date",
                (cutoff,)
            ).fetchall()
        out = {}
        for symbol, date, close in rows:
            old = out.get(symbol)
            out[symbol] = (date, close, old[1] if old else None)
        return out

    # ---------------- signals and alerts ----------------

    def save_signals(self, rows):
        if not rows:
            return
        with self.lock, self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO signals VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        PKL.invalidate("signals")

    def load_signals(self, market=None):
        cached = PKL.get("signals", market or "ALL")
        if cached is not None:
            return cached
        with self.lock:
            rows = self.conn.execute(
                "SELECT symbol, tf, bar_date, price, chg, buy, sell, "
                "buy_prob, sell_prob, updated FROM signals"
            ).fetchall()
        out = [r for r in rows if market is None or market_of(r[0]) == market]
        PKL.set("signals", market or "ALL", out)
        return out

    def signal_count(self, market):
        return len({r[0] for r in self.load_signals(market)})

    def add_alerts(self, rows, seen=False):
        added = []
        flag = 1 if seen else 0
        with self.lock, self.conn:
            for r in rows:
                cursor = self.conn.execute(
                    "INSERT OR IGNORE INTO alerts "
                    "(ts, market, symbol, tf, kind, bar_date, price, prob, seen, sent) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    tuple(r) + (flag, flag)
                )
                if cursor.rowcount == 1:
                    added.append({
                        "id": cursor.lastrowid,
                        "ts": r[0], "market": r[1], "symbol": r[2],
                        "tf": r[3], "kind": r[4], "bar_date": r[5],
                        "price": r[6], "prob": r[7],
                    })
        return added

    @staticmethod
    def _alert_dict(row):
        keys = ("id", "ts", "market", "symbol", "tf", "kind", "bar_date",
                "price", "prob", "seen", "sent")
        return dict(zip(keys, row))

    def recent_alerts(self, limit=300, market=None, only_unseen=False):
        sql = (
            "SELECT id, ts, market, symbol, tf, kind, bar_date, price, prob, "
            "seen, sent FROM alerts"
        )
        where, args = [], []
        if market:
            where.append("market=?")
            args.append(market)
        if only_unseen:
            where.append("seen=0")
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self.lock:
            rows = self.conn.execute(sql, args).fetchall()
        return [self._alert_dict(r) for r in rows]

    def alerts_after(self, last_id):
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, ts, market, symbol, tf, kind, bar_date, price, prob, "
                "seen, sent FROM alerts WHERE id > ? AND seen = 0 ORDER BY id",
                (last_id,)
            ).fetchall()
        return [self._alert_dict(r) for r in rows]

    def mark_alerts_seen(self, ids=None):
        with self.lock, self.conn:
            if ids is None:
                self.conn.execute("UPDATE alerts SET seen=1")
            else:
                self.conn.executemany("UPDATE alerts SET seen=1 WHERE id=?", [(i,) for i in ids])

    def unseen_count(self, market=None):
        with self.lock:
            if market:
                return self.conn.execute(
                    "SELECT COUNT(*) FROM alerts WHERE seen=0 AND market=?", (market,)
                ).fetchone()[0]
            return self.conn.execute("SELECT COUNT(*) FROM alerts WHERE seen=0").fetchone()[0]

    def unsent_alerts(self):
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, ts, market, symbol, tf, kind, bar_date, price, prob, "
                "seen, sent FROM alerts WHERE sent=0 ORDER BY id"
            ).fetchall()
        return [self._alert_dict(r) for r in rows]

    def mark_alerts_sent(self, ids):
        with self.lock, self.conn:
            self.conn.executemany("UPDATE alerts SET sent=1 WHERE id=?", [(i,) for i in ids])

    # ---------------- AI models (Pickle accelerated) ----------------

    def save_model(self, bundle, market):
        blob = pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)
        metrics = json.dumps(bundle.get("summary", {}))
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO models (trained, horizon, n_samples, metrics, blob, market) "
                "VALUES (?,?,?,?,?,?)",
                (
                    bundle["trained"],
                    bundle["horizon"],
                    bundle.get("n_samples", 0),
                    metrics,
                    blob,
                    market
                )
            )
            model_id = cursor.lastrowid
            self.conn.execute(
                "DELETE FROM models WHERE market=? AND id NOT IN "
                "(SELECT id FROM models WHERE market=? ORDER BY id DESC LIMIT 5)",
                (market, market)
            )
        bundle["id"] = model_id
        bundle["market"] = market
        PKL.set("ai_models", market, bundle, version=model_id)
        return model_id

    def load_latest_model(self, market):
        latest_id = self.latest_model_id(market)
        if latest_id is None:
            return None
        cached = PKL.get("ai_models", market, version=latest_id)
        if cached is not None:
            return cached
        with self.lock:
            row = self.conn.execute(
                "SELECT id, blob FROM models WHERE market=? ORDER BY id DESC LIMIT 1",
                (market,)
            ).fetchone()
        if not row:
            return None
        try:
            bundle = pickle.loads(row[1])
            bundle["id"] = row[0]
            bundle["market"] = market
            PKL.set("ai_models", market, bundle, version=row[0])
            return bundle
        except Exception:
            traceback.print_exc()
            return None

    def latest_model_id(self, market):
        with self.lock:
            row = self.conn.execute(
                "SELECT MAX(id) FROM models WHERE market=?", (market,)
            ).fetchone()
        return row[0] if row and row[0] else None

    # ---------------- prediction log ----------------

    def log_predictions(self, rows):
        if not rows:
            return
        now = time.strftime("%Y-%m-%d %H:%M")
        with self.lock, self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO predictions "
                "(model_id, symbol, tf, direction, bar_date, prob, horizon, logged) "
                "VALUES (?,?,?,?,?,?,?,?)",
                [tuple(r) + (now,) for r in rows]
            )

    def unresolved_predictions(self):
        with self.lock:
            return self.conn.execute(
                "SELECT id, symbol, tf, direction, bar_date, horizon "
                "FROM predictions WHERE hit IS NULL"
            ).fetchall()

    def set_outcomes(self, updates):
        if not updates:
            return
        with self.lock, self.conn:
            self.conn.executemany("UPDATE predictions SET fwd=?, hit=? WHERE id=?", updates)

    def live_record(self, model_id, threshold):
        if model_id is None:
            return {}, 0
        sql = (
            "SELECT tf, direction, COUNT(*), AVG(hit), AVG(fwd) "
            "FROM predictions WHERE model_id=? AND hit IS NOT NULL {} "
            "GROUP BY tf, direction"
        )
        with self.lock:
            all_rows = self.conn.execute(sql.format(""), (model_id,)).fetchall()
            kept_rows = self.conn.execute(sql.format("AND prob >= ?"), (model_id, threshold)).fetchall()
            pending = self.conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE model_id=? AND hit IS NULL",
                (model_id,)
            ).fetchone()[0]

        out = {}
        for tf, d, n, hit, avg in all_rows:
            out[(tf, d)] = {
                "n_all": n, "hit_all": hit * 100,
                "n": 0, "hit": 0.0, "avg": 0.0,
            }
        for tf, d, n, hit, avg in kept_rows:
            if (tf, d) in out:
                out[(tf, d)].update(n=n, hit=hit * 100, avg=avg * 100)
        return out, pending


# ============================================================
# COMPANY LISTS (SAUDI, US, EGYPT)
# ============================================================

def get_saudi_companies(url=ARGAAM_URL):
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    companies = {}

    for row in soup.find_all("tr"):
        ticker = None
        for cell in row.find_all(["td", "th"]):
            text = cell.get_text(strip=True).translate(ARABIC_DIGITS)
            if re.fullmatch(r"\d{4}", text):
                ticker = text
                break
        if ticker is None:
            match = re.search(
                r"\b(\d{4})\b",
                row.get_text(" ", strip=True).translate(ARABIC_DIGITS)
            )
            if not match:
                continue
            ticker = match.group(1)

        company_name = None
        for link in row.find_all("a"):
            text = link.get_text(strip=True)
            if text and not text.isdigit() and len(text) > 1:
                company_name = text
                break
        if company_name:
            companies[ticker + ".SR"] = company_name

    return dict(sorted(companies.items()))


US_JUNK_NAMES = re.compile(
    r"warrant|\brights?\b|preferred|\bnotes?\b|debenture|\bunits?,? each|\bunit\b",
    re.I
)
US_TICKER = re.compile(r"[A-Z]{1,5}(?:[.\-][A-Z])?")


def get_us_listed_companies():
    headers = {"User-Agent": "Mozilla/5.0"}
    companies = {}
    sources = (
        (NASDAQ_LISTED_URL, "Symbol"),
        (OTHER_LISTED_URL, "ACT Symbol"),
    )
    for url, symbol_column in sources:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        lines = response.text.splitlines()
        if not lines:
            continue
        header = lines[0].split("|")
        index = {name: i for i, name in enumerate(header)}
        if symbol_column not in index or "Security Name" not in index:
            raise ValueError(f"unexpected format of {url}")
        for line in lines[1:]:
            if line.startswith("File Creation Time"):
                continue
            parts = line.split("|")
            if len(parts) < len(header):
                continue
            symbol = parts[index[symbol_column]].strip()
            name = parts[index["Security Name"]].strip()
            if not symbol:
                continue
            if "Test Issue" in index and parts[index["Test Issue"]].strip() == "Y":
                continue
            if not US_INCLUDE_ETFS and "ETF" in index and parts[index["ETF"]].strip() == "Y":
                continue
            if not US_TICKER.fullmatch(symbol) or US_JUNK_NAMES.search(name):
                continue
            companies[symbol.replace(".", "-")] = name

    if len(companies) < 500:
        raise ValueError("the US symbol directory looks incomplete")
    return dict(sorted(companies.items()))


def _wiki_constituents(url):
    headers = {"User-Agent": "Mozilla/5.0 (ChartViewer; personal use)"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    tables = soup.find_all("table", id="constituents") or soup.find_all("table", class_="wikitable")
    found = {}

    for table in tables:
        rows = table.find_all("tr")
        if len(rows) < 10:
            continue
        header = [c.get_text(" ", strip=True).lower() for c in rows[0].find_all(["th", "td"])]
        ticker_col = next((i for i, h in enumerate(header) if h.startswith(("symbol", "ticker"))), None)
        name_col = next((i for i, h in enumerate(header) if h.startswith(("security", "company", "name"))), None)
        if ticker_col is None:
            continue

        for row in rows[1:]:
            cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
            if len(cells) <= ticker_col:
                continue
            raw = re.sub(r"\[.*?\]", "", cells[ticker_col]).strip()
            if not raw:
                continue
            ticker = re.split(r"[\s:]+", raw)[-1].upper()
            if not US_TICKER.fullmatch(ticker):
                continue
            name = re.sub(r"\[.*?\]", "", cells[name_col]).strip() if (name_col is not None and len(cells) > name_col) else ""
            found[ticker.replace(".", "-")] = name or ticker
        if found:
            break
    return found


def get_us_index_members():
    sources = (
        ("S&P 500", SP500_URL),
        ("Dow Jones 30", DOW_URL),
        ("Nasdaq 100", NASDAQ100_URL),
    )
    companies, members, errors = {}, {}, []
    for label, url in sources:
        try:
            found = _wiki_constituents(url)
        except Exception as error:
            errors.append(f"{label}: {error}")
            continue
        if not found:
            errors.append(f"{label}: no member table found")
            continue
        members[label] = set(found)
        for symbol, name in found.items():
            companies.setdefault(symbol, name)

    if len(companies) < US_MIN_COMPANIES:
        raise ValueError(
            "the index member lists look incomplete ("
            + "; ".join(errors or ["too few companies"])
            + ")"
        )
    return dict(sorted(companies.items())), members


def get_us_companies():
    if US_ALL_LISTED:
        return get_us_listed_companies()
    return get_us_index_members()[0]


EGYPT_NOT_CODES = {
    "EGP", "USD", "SAR", "EUR", "TOTAL", "SECTOR", "SECTORS", "VOLUME",
    "PRICE", "CHANGE", "HIGH", "LOW", "OPEN", "CLOSE", "LAST", "BUY",
    "SELL", "NAME", "CODE", "VALUE", "MORE", "HOME", "LOGIN", "NEWS",
    "MENU", "BANKS", "ALL",
}
EGYPT_CODE = re.compile(r"^[A-Z]{3,6}(?:\.CA)?$")
EGYPT_LINK_CODE = re.compile(r"(?:symbol|code|ticker|sym|stock|reuters)=([A-Za-z]{3,6})", re.I)


def _egypt_rows(soup):
    found = {}
    for row in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        code = None
        for link in row.find_all("a", href=True):
            match = EGYPT_LINK_CODE.search(link["href"])
            if match and match.group(1).upper() not in EGYPT_NOT_CODES:
                code = match.group(1).upper()
                break
        if code is None:
            for text in cells:
                if EGYPT_CODE.match(text):
                    candidate = text.split(".")[0]
                    if candidate not in EGYPT_NOT_CODES:
                        code = candidate
                        break
        if code is None:
            continue

        name = None
        for link in row.find_all("a"):
            text = link.get_text(" ", strip=True)
            if len(text) > 2 and text.upper() != code and not text.replace(".", "").replace(",", "").isdigit():
                name = text
                break
        if name is None:
            texts = [t for t in cells if len(t) > 2 and t.upper() != code and any(ch.isalpha() for ch in t)]
            name = max(texts, key=len) if texts else code
        found[code + ".CA"] = name
    return found


def _egypt_postback_pass(session, soup, headers, found):
    def hidden_fields(page):
        return {
            i.get("name"): i.get("value", "")
            for i in page.find_all("input", type="hidden")
            if i.get("name")
        }

    targets = []
    for link in soup.find_all("a", href=True):
        match = re.search(r"__doPostBack\('([^']+)'", link["href"])
        if match and match.group(1) not in targets:
            targets.append(match.group(1))

    hidden = hidden_fields(soup)
    for target in targets[:60]:
        data = dict(hidden)
        data["__EVENTTARGET"] = target
        data["__EVENTARGUMENT"] = ""
        response = session.post(EGYPT_URL, data=data, headers=headers, timeout=30)
        if not response.ok:
            continue
        page = BeautifulSoup(response.text, "html.parser")
        found.update(_egypt_rows(page))
        hidden = hidden_fields(page) or hidden


def get_egypt_companies():
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
    }
    session = requests.Session()
    response = session.get(EGYPT_URL, headers=headers, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    found = _egypt_rows(soup)

    if len(found) < 15:
        try:
            _egypt_postback_pass(session, soup, headers, found)
        except Exception:
            traceback.print_exc()

    if len(found) < 5:
        try:
            with open(os.path.join(BASE_DIR, "egypt_page_debug.html"), "w", encoding="utf-8") as fh:
                fh.write(response.text)
        except OSError:
            pass
        raise ValueError("no company codes found on the Egyptian page (saved as egypt_page_debug.html)")

    return dict(sorted(found.items()))


# ============================================================
# DATA NORMALIZATION (Daily & 30-Minute Intraday)
# ============================================================

def _normalize(df, intraday=False):
    if df is None or df.empty:
        return pd.DataFrame(columns=ALL_COLS)

    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    df = df.loc[:, ~df.columns.duplicated()]
    for col in ALL_COLS:
        if col not in df.columns:
            df[col] = np.nan

    df = df[ALL_COLS].copy()
    index = pd.to_datetime(df.index)
    if index.tz is not None:
        index = index.tz_localize(None)

    df.index = index if intraday else index.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def clean_dataframe(df):
    if df is None or df.empty:
        return pd.DataFrame(columns=ALL_COLS)

    df = df.copy()
    for col in ALL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df["Volume"] = df["Volume"].fillna(0)
    df = df.dropna(subset=PRICE_COLS)
    df = df[(df[PRICE_COLS] > 0).all(axis=1)]
    df = df[df["High"] >= df["Low"]]
    df = df[df["High"] >= df[["Open", "Close"]].max(axis=1) - 1e-9]
    df = df[df["Low"] <= df[["Open", "Close"]].min(axis=1) + 1e-9]
    return df.sort_index()


# ============================================================
# HISTORY DOWNLOAD (Daily + 30-Minute Intraday)
# ============================================================

def fetch_history(symbol, start=None):
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            ticker = yf.Ticker(symbol)
            options = dict(interval="1d", auto_adjust=False, actions=False)
            raw = ticker.history(start=start, **options) if start else ticker.history(period="max", **options)
            df = _normalize(raw, intraday=False)

            if not df.empty:
                last_date = df.index[-1]
                if df.loc[last_date, PRICE_COLS].isna().any():
                    recent = _normalize(ticker.history(period="5d", **options), intraday=False)
                    if last_date in recent.index:
                        fresh = recent.loc[last_date]
                        if not fresh[PRICE_COLS].isna().any():
                            df.loc[last_date, ALL_COLS] = fresh[ALL_COLS].values

            return clean_dataframe(df)
        except Exception as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"Could not download {symbol}: {last_error}")


def fetch_history_30m(symbol):
    """Download up to 60 days of 30-minute historical bars from Yahoo Finance."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            ticker = yf.Ticker(symbol)
            raw = ticker.history(period="60d", interval="30m", auto_adjust=False, actions=False)
            df = _normalize(raw, intraday=True)
            return clean_dataframe(df)
        except Exception:
            if attempt < MAX_RETRIES:
                time.sleep(1.0 * attempt)
    return pd.DataFrame(columns=ALL_COLS)


def get_history(db, symbol):
    last = db.last_price_date(symbol)
    start = None
    if last is not None:
        start = (pd.Timestamp(last) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")

    downloaded = False
    try:
        fresh = fetch_history(symbol, start=start)
        downloaded = True

        if last is not None and not fresh.empty:
            stored = db.load_prices(symbol)
            overlap = stored.index.intersection(fresh.index)[:-2]
            if len(overlap) >= 2:
                ratio = fresh.loc[overlap, "Close"] / stored.loc[overlap, "Close"]
                if ((ratio - 1).abs() > 0.01).any():
                    full = fetch_history(symbol)
                    db.replace_prices(symbol, full)
                    df = db.load_prices(symbol)
                    db.update_status(symbol, df)
                    # Also sync 30m history if not inactive
                    if not db.is_inactive(symbol):
                        df_30m = fetch_history_30m(symbol)
                        if not df_30m.empty:
                            db.save_prices_30m(symbol, df_30m)
                    return df

        db.save_prices(symbol, fresh)
    except Exception:
        if last is None:
            raise

    df = db.load_prices(symbol)
    if downloaded:
        db.update_status(symbol, df)
        if not db.is_inactive(symbol):
            try:
                df_30m = fetch_history_30m(symbol)
                if not df_30m.empty:
                    db.save_prices_30m(symbol, df_30m)
            except Exception:
                pass
    return df


# ============================================================
# PRICE AND P/E
# ============================================================

def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fetch_quote(symbol):
    price = None
    pe = None
    ticker = yf.Ticker(symbol)
    try:
        info = ticker.info or {}
        price = _num(info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose"))
        pe = _num(info.get("trailingPE"))
    except Exception:
        pass
    if price is None:
        try:
            price = _num(ticker.fast_info["lastPrice"])
        except Exception:
            pass
    return price, pe


def fetch_quotes_batch(symbols):
    out = {}
    if not symbols:
        return out
    try:
        raw = yf.download(
            list(symbols), period="5d", interval="1d",
            auto_adjust=False, progress=False, group_by="column", threads=True
        )
    except Exception:
        return out
    if raw is None or raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw[["Close"]].rename(columns={"Close": symbols[0]})
    for symbol in close.columns:
        series = close[symbol].dropna()
        if len(series):
            out[str(symbol)] = (float(series.iloc[-1]), None)
    return out


# ============================================================
# BUY / SELL SIGNALS & BACKTESTING
# ============================================================

def stop_signal(df):
    close = df["Close"]
    low = df["Low"]
    return (close > low.shift(1)) & (close.shift(1) < low.shift(2))


def exit_signal(df):
    close = df["Close"]
    high = df["High"]
    return (close < high.shift(1)) & (close.shift(1) > high.shift(2))


def signal_score(data, signal, horizon, direction):
    close = data["Close"]
    forward_move = close.shift(-horizon) / close - 1
    valid = forward_move.notna()
    selected = signal.astype(bool) & valid
    count = int(selected.sum())
    all_moves = forward_move[valid] * direction
    base = float((all_moves > 0).mean() * 100) if len(all_moves) else 0.0
    if count == 0:
        return {"n": 0, "hit": 0.0, "avg": 0.0, "base": base}
    moves = forward_move[selected] * direction
    return {
        "n": count,
        "hit": float((moves > 0).mean() * 100),
        "avg": float(moves.mean() * 100),
        "base": base,
    }


# ============================================================
# TIMEFRAME CONVERSION (Includes 30m Support)
# ============================================================

def week_rule(index):
    if len(index) == 0:
        return "W-THU"
    friday_share = float((index.dayofweek == 4).mean())
    return "W-FRI" if friday_share > 0.15 else "W-THU"


def resample_ohlc(df, timeframe):
    if timeframe in ("Daily", "30m"):
        return df.copy()

    if df is None or df.empty:
        return pd.DataFrame(columns=ALL_COLS)

    if timeframe == "Weekly":
        rule = week_rule(df.index)
    elif timeframe == "Monthly":
        rule = "ME"
        try:
            return df.resample(rule).agg(AGG).dropna(subset=PRICE_COLS)
        except ValueError:
            rule = "M"
    else:
        return df.copy()

    try:
        return df.resample(rule).agg(AGG).dropna(subset=PRICE_COLS)
    except Exception:
        return pd.DataFrame(columns=ALL_COLS)


def resample_last(series, timeframe):
    if timeframe in ("Daily", "30m"):
        return series
    rule = week_rule(series.index) if timeframe == "Weekly" else "ME"
    try:
        return series.resample(rule).last().dropna()
    except ValueError:
        return series.resample("M").last().dropna()


def last_bar_signal(df, timeframe):
    data = resample_ohlc(df, timeframe)
    if len(data) < 3:
        return False
    return bool(stop_signal(data).iloc[-1])


# ============================================================
# AI CONFIGURATION & ANTI-OVERFITTING ENGINE
# ============================================================

BAR_DAYS = {"30m": 0.05, "Daily": 1, "Weekly": 7, "Monthly": 31}
MIN_SAMPLES = 250
FOLD_EDGES = (0.40, 0.55, 0.70, 0.85, 1.00)

FEATURES = [
    "ret1", "ret2", "ret5", "ret10", "ret20", "ret60",
    "body", "upper_wick", "lower_wick", "close_pos",
    "range_atr", "atr_pct", "atr_ratio",
    "rsi", "rsi_slope", "macd_hist", "bb_pos", "stoch_k",
    "dist_sma10", "dist_sma20", "dist_sma50", "sma20_slope",
    "dist_high50", "dist_low50",
    "vol_ratio", "vol_ratio5", "log_turnover",
    "gap", "down_run", "up_run", "dow",
    "buy_gap", "sell_gap", "prev_vs_low2", "prev_vs_high2",
    "mkt_ret1", "mkt_ret5", "mkt_ret20", "mkt_vol20", "rel_ret5",
]


def _pct(series, n):
    return series / series.shift(n) - 1


def market_features(market, timeframe, index):
    cols = ["mkt_ret1", "mkt_ret5", "mkt_ret20", "mkt_vol20"]
    empty = pd.DataFrame(np.nan, index=index, columns=cols)
    if market is None or len(market) < 60:
        return empty

    level = resample_last((1 + market).cumprod(), timeframe)
    m = pd.DataFrame(index=level.index)
    m["mkt_ret1"] = _pct(level, 1)
    m["mkt_ret5"] = _pct(level, 5)
    m["mkt_ret20"] = _pct(level, 20)
    m["mkt_vol20"] = _pct(level, 1).rolling(20).std()

    try:
        if timeframe == "30m":
            norm_idx = pd.to_datetime(index).normalize()
            aligned = m.reindex(norm_idx, method="ffill")
            aligned.index = index
            return aligned
        return m.reindex(index, method="ffill")
    except Exception:
        return empty


def make_features(data, market=None, timeframe="Daily"):
    o = data["Open"]
    h = data["High"]
    l = data["Low"]
    c = data["Close"]
    v = data["Volume"]

    prev_c = c.shift(1)
    candle_range = (h - l).replace(0, np.nan)

    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)

    f = pd.DataFrame(index=data.index)

    for n in (1, 2, 5, 10, 20, 60):
        f[f"ret{n}"] = _pct(c, n)

    f["body"] = (c - o) / candle_range
    f["upper_wick"] = (h - np.maximum(o, c)) / candle_range
    f["lower_wick"] = (np.minimum(o, c) - l) / candle_range
    f["close_pos"] = (c - l) / candle_range

    f["range_atr"] = (h - l) / atr.replace(0, np.nan)
    f["atr_pct"] = atr / c
    f["atr_ratio"] = atr / tr.rolling(50).mean().replace(0, np.nan)

    f["rsi"] = rsi
    f["rsi_slope"] = rsi - rsi.shift(3)

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c

    ma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    f["bb_pos"] = (c - ma20) / (2 * sd20.replace(0, np.nan))

    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    f["stoch_k"] = (c - low14) / (high14 - low14).replace(0, np.nan)

    for n in (10, 20, 50):
        f[f"dist_sma{n}"] = c / c.rolling(n).mean() - 1

    f["sma20_slope"] = _pct(ma20, 5)
    f["dist_high50"] = c / h.rolling(50).max() - 1
    f["dist_low50"] = c / l.rolling(50).min() - 1

    avg_volume = v.rolling(20).mean().replace(0, np.nan)
    f["vol_ratio"] = v / avg_volume
    f["vol_ratio5"] = v.rolling(5).mean() / avg_volume
    f["log_turnover"] = np.log1p((v * c).rolling(20).mean())

    f["gap"] = o / prev_c - 1
    down = c < prev_c
    up = c > prev_c
    f["down_run"] = down.astype(int).groupby((~down).cumsum()).cumsum()
    f["up_run"] = up.astype(int).groupby((~up).cumsum()).cumsum()

    if timeframe in ("Daily", "30m"):
        f["dow"] = data.index.dayofweek.values.astype(float)
    else:
        f["dow"] = np.nan

    f["buy_gap"] = c / l.shift(1) - 1
    f["sell_gap"] = c / h.shift(1) - 1
    f["prev_vs_low2"] = prev_c / l.shift(2) - 1
    f["prev_vs_high2"] = prev_c / h.shift(2) - 1

    f = pd.concat([f, market_features(market, timeframe, data.index)], axis=1)
    f["rel_ret5"] = f["ret5"] - f["mkt_ret5"]

    return f.replace([np.inf, -np.inf], np.nan)


def forward_label(data, horizon, direction):
    close = data["Close"]
    fwd = (close.shift(-horizon) / close - 1) * direction
    y = (fwd > 0).astype(float).where(fwd.notna())
    return y, fwd


def collect_samples(df, timeframe, horizon, market):
    data = resample_ohlc(df, timeframe)
    out = {}
    if len(data) < 80:
        return out

    features = make_features(data, market, timeframe)[FEATURES]
    for direction, signal_fn in ((+1, stop_signal), (-1, exit_signal)):
        y, fwd = forward_label(data, horizon, direction)
        mask = signal_fn(data) & y.notna()
        if not mask.any():
            continue
        rows = features.loc[mask].copy()
        rows["y"] = y[mask]
        rows["fwd"] = fwd[mask]
        out[direction] = rows
    return out


# ============================================================
# ANTI-OVERFITTING REGULARIZED MODELING
# ============================================================

def _prune_collinear_features(train_df, candidate_cols, corr_threshold=0.92):
    """Anti-overfitting step 1: Remove redundant / highly correlated features
    using only the training slice so trees don't memorize noise splits."""
    valid = [c for c in candidate_cols if train_df[c].nunique() >= 2]
    if len(valid) <= 5:
        return valid
    try:
        corr = train_df[valid].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = {col for col in upper.columns if any(upper[col] > corr_threshold)}
        kept = [c for c in valid if c not in to_drop]
        return kept if len(kept) >= 4 else valid
    except Exception:
        return valid


def _new_model():
    if not SKLEARN_OK:
        raise ImportError("scikit-learn is required for AI training.")

    # Anti-overfitting step 2: Heavy L2 regularization, shallow leaf-constrained trees,
    # feature subsampling (max_features=0.7), and internal early stopping.
    kwargs = dict(
        max_depth=3,
        max_leaf_nodes=12,
        learning_rate=0.04,
        max_iter=250,
        min_samples_leaf=80,
        l2_regularization=5.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=42,
    )
    try:
        return HistGradientBoostingClassifier(max_features=0.7, **kwargs)
    except TypeError:
        return HistGradientBoostingClassifier(**kwargs)


def _fit_model(train):
    columns = _prune_collinear_features(train, FEATURES, corr_threshold=0.92)
    return _new_model().fit(train[columns], train["y"].astype(int))


def _predict(model, rows):
    return model.predict_proba(rows[list(model.feature_names_in_)])[:, 1]


def train_models(frames, horizon, log=None):
    """Purged & Embargoed Walk-Forward Validation + Anti-Overfitting Diagnostics."""
    bundle = {
        "horizon": horizon,
        "features": list(FEATURES),
        "models": {},
        "test": {},
        "summary": {},
        "n_samples": 0,
        "trained": time.strftime("%Y-%m-%d %H:%M"),
        "anti_overfit": "Purged Embargo + Corr-Pruning + L2=5.0 + Subsample=0.7 + EarlyStop",
    }

    for (timeframe, direction), parts in frames.items():
        if not parts:
            continue

        name = f"{timeframe} {'Buy' if direction > 0 else 'Sell'}"
        data = (
            pd.concat(parts)
            .replace([np.inf, -np.inf], np.nan)
            .dropna(subset=["y", "fwd"])
            .sort_index()
        )

        if len(data) < MIN_SAMPLES:
            continue

        total = len(data)
        edges = [int(total * e) for e in FOLD_EDGES]
        embargo = pd.Timedelta(days=max(0.25, horizon * BAR_DAYS[timeframe] * 2.0))

        probs, ys, fwds, firsts, train_aucs = [], [], [], [], []

        for k in range(len(edges) - 1):
            if log:
                log(f"Purged walk-forward {name}: fold {k + 1}/{len(edges) - 1}")

            low, high = edges[k], edges[k + 1]
            if high <= low:
                continue

            test = data.iloc[low:high]
            train = data[data.index < test.index[0] - embargo]

            if len(train) < MIN_SAMPLES // 2 or train["y"].nunique() < 2:
                continue

            model = _fit_model(train)
            probs.append(_predict(model, test))
            ys.append(test["y"].values.astype(int))
            fwds.append(test["fwd"].values)
            firsts.append(test.index[0])

            try:
                tr_p = _predict(model, train)
                train_aucs.append(float(roc_auc_score(train["y"].values.astype(int), tr_p)))
            except Exception:
                pass

        if not probs:
            continue

        p = np.concatenate(probs)
        y = np.concatenate(ys)
        fwd = np.concatenate(fwds)

        try:
            auc = float(roc_auc_score(y, p))
        except Exception:
            auc = float("nan")

        mean_train_auc = float(np.mean(train_aucs)) if train_aucs else float("nan")
        overfit_gap = (
            round(mean_train_auc - auc, 4)
            if (np.isfinite(mean_train_auc) and np.isfinite(auc))
            else None
        )

        if log:
            log(f"Fitting regularized final model {name}...")

        final = _fit_model(data)
        key = (timeframe, direction)

        bundle["models"][key] = final
        bundle["test"][key] = {
            "p": p,
            "y": y,
            "fwd": fwd,
            "auc": auc,
            "train_auc": mean_train_auc,
            "overfit_gap": overfit_gap,
            "n_features_kept": len(final.feature_names_in_),
            "n_train": total,
            "from": str(firsts[0].date()),
            "folds": len(probs),
        }

        bundle["summary"][name] = {
            "signals": total,
            "tested": int(len(y)),
            "oos_auc": None if math.isnan(auc) else round(auc, 4),
            "overfit_gap": overfit_gap,
        }

        bundle["n_samples"] += total

    if not bundle["models"]:
        raise ValueError("Not enough historical Buy/Sell signals to train the AI model.")

    return bundle


def ai_probs(bundle, data, flags, timeframe, direction, market=None):
    if not bundle:
        return None
    model = bundle.get("models", {}).get((timeframe, direction))
    if model is None:
        return None

    probabilities = pd.Series(np.nan, index=data.index)
    selected = flags[flags.astype(bool)].index
    if len(selected) == 0:
        return probabilities

    columns = bundle.get("features", FEATURES)
    features = make_features(data, market, timeframe).reindex(columns=columns)
    probabilities.loc[selected] = _predict(model, features.loc[selected])
    return probabilities


def ai_report(bundle, key, threshold):
    if not bundle:
        return None
    test = bundle.get("test", {}).get(key)
    if not test:
        return None

    y = test["y"]
    p = test["p"]
    fwd = test["fwd"]
    keep = p >= threshold

    result = {
        "n_all": len(y),
        "hit_all": float(y.mean() * 100),
        "n": int(keep.sum()),
        "hit": 0.0,
        "avg": 0.0,
        "auc": float(test.get("auc", float("nan"))),
        "overfit_gap": test.get("overfit_gap"),
        "n_features_kept": test.get("n_features_kept", len(FEATURES)),
    }
    if result["n"]:
        result["hit"] = float(y[keep].mean() * 100)
        result["avg"] = float(fwd[keep].mean() * 100)
    return result


def resolve_predictions(db):
    rows = db.unresolved_predictions()
    if not rows:
        return
    groups = {}
    for pid, symbol, tf, direction, bar_date, horizon in rows:
        groups.setdefault((symbol, tf), []).append((pid, direction, bar_date, horizon))

    updates = []
    for (symbol, tf), items in groups.items():
        data = resample_ohlc(db.load_prices_for_tf(symbol, tf), tf)
        if data.empty:
            continue
        close = data["Close"]
        for pid, direction, bar_date, horizon in items:
            stamp = pd.Timestamp(bar_date)
            if stamp not in close.index:
                continue
            pos = close.index.get_loc(stamp)
            if pos + horizon >= len(close):
                continue
            fwd = (close.iloc[pos + horizon] / close.iloc[pos] - 1) * direction
            updates.append((float(fwd), int(fwd > 0), pid))
    db.set_outcomes(updates)


# ============================================================
# METASTOCK EXPORT
# ============================================================

METASTOCK_HEADER = "<TICKER>,<PER>,<DTYYYYMMDD>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>,<OPENINT>"


def safe_file_name(name, fallback):
    safe = "".join(c for c in name if c not in r'\/:*?"<>|,').strip()
    safe = safe[:100].rstrip(". ")
    return safe or fallback


def write_metastock_file(df, path, ticker, safe_name):
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(METASTOCK_HEADER + "\n")
        for date, o, h, l, c, v in zip(df.index, df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]):
            f.write(
                f"{ticker}  {safe_name},D,{date.strftime('%Y%m%d')},000000,"
                f"{o:.4f},{h:.4f},{l:.4f},{c:.4f},{int(v)},0\n"
            )
            count += 1
    return count


# ============================================================
# COMPANY LISTS, FILTERS AND EXPORT HELPERS
# ============================================================

def stored_company_list(db, market):
    companies = db.load_companies(market)
    if market == "USA" and not US_ALL_LISTED:
        members = set()
        for label in db.selected_us_indices():
            members |= db.load_members(label)
        if not members:
            return {}, ""
        companies = {s: n for s, n in companies.items() if s in members}
    if not companies:
        return {}, ""
    return {**INDICES.get(market, {}), **companies}, ""


def load_company_list(db, market):
    note = ""
    members = None
    try:
        if market == "Saudi":
            companies = get_saudi_companies()
        elif market == "Egypt":
            companies = get_egypt_companies()
        elif market == "USA":
            if US_ALL_LISTED:
                companies = get_us_listed_companies()
            else:
                companies, members = get_us_index_members()
        else:
            companies = dict(METALS)

        if not companies:
            raise ValueError("empty company list")

        companies = {**INDICES.get(market, {}), **companies}
        db.replace_companies(market, companies, 0.0 if market == "USA" else 0.7)
        for label, symbols in (members or {}).items():
            db.save_members(label, symbols)

    except Exception as error:
        companies, _ = stored_company_list(db, market)
        note = " (offline: saved list)"
        if not companies and market == "Egypt":
            companies = dict(EGYPT_FALLBACK)
            note = " (built-in list: the Egyptian page could not be read)"
        if not companies and market == "USA":
            companies = dict(US_DOW_FALLBACK)
            note = " (built-in Dow Jones list: the index pages could not be read)"
        if not companies:
            return {}, "", str(error)
        companies = {**INDICES.get(market, {}), **companies}

    return companies, note, ""


def visible_companies(db, market, companies, hide=True, keep=None):
    if not hide:
        return companies, 0
    try:
        inactive = db.inactive_symbols(market)
    except Exception:
        traceback.print_exc()
        inactive = set()
    hidden = {s for s in companies if s in inactive and s != keep}
    return {s: n for s, n in companies.items() if s not in hidden}, len(hidden)


def export_names(market, items, status=None, db=None):
    names = {}
    if db is not None:
        names = {s: n for s, n in db.load_english_names().items() if is_english_name(n)}
    todo = [s for s, n in items if not is_english_name(names.get(s, n))]
    if todo and market == "Saudi":
        try:
            for symbol, name in get_saudi_companies(ARGAAM_URL_EN).items():
                names.setdefault(symbol, name)
        except Exception:
            traceback.print_exc()
    elif todo and market == "Egypt":
        for symbol, name in EGYPT_FALLBACK.items():
            names.setdefault(symbol, name)

    todo = [s for s, n in items if not is_english_name(names.get(s, n))]
    if todo:
        if status:
            status("Looking up English company names...")
        with ThreadPoolExecutor(max_workers=QUOTE_WORKERS) as executor:
            for symbol, found in zip(todo, executor.map(english_name, todo)):
                if found:
                    names[symbol] = found
    return names


def export_stem(symbol, name, names, used):
    ticker = short_symbol(symbol)
    english = names.get(symbol, name)
    if not is_english_name(english):
        english = ticker
    safe = safe_file_name(english, ticker)
    if safe.lower() in used:
        safe = f"{safe} ({ticker})"
    used.add(safe.lower())
    return ticker, safe


def iter_histories(db, items, workers=DOWNLOAD_WORKERS, stop=None):
    def fetch(item):
        if stop is not None and stop():
            return "stop", None
        try:
            return "ok", get_history(db, item[0])
        except Exception:
            return "error", None

    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [executor.submit(fetch, item) for item in items]
        for item, future in zip(items, futures):
            state, df = future.result()
            if stop is not None and stop():
                break
            yield item, state, df
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def export_market(db, market, items, folder, hide=True, progress=None, stop=None, status=None):
    os.makedirs(folder, exist_ok=True)
    names = export_names(market, items, status, db)
    saved = nodata = inactive = errors = 0
    used = set()
    total = len(items)

    for count, (symbol, name) in enumerate(items, start=1):
        if stop is not None and stop():
            break
        if progress:
            progress(count, total, name)
        if hide and db.is_inactive(symbol):
            inactive += 1
            continue
        try:
            df = db.load_prices(symbol)
            if df.empty:
                nodata += 1
                continue
            ticker, safe = export_stem(symbol, name, names, used)
            write_metastock_file(df, os.path.join(folder, safe + ".txt"), ticker, safe)
            saved += 1
        except Exception:
            traceback.print_exc()
            errors += 1

    return {
        "saved": saved, "nodata": nodata, "inactive": inactive,
        "errors": errors, "folder": folder,
    }


def train_market_ai(db, market, items, horizon, progress=None, stop=None, update=False):
    def report(fraction, text):
        if progress:
            progress(min(1.0, max(0.0, fraction)), text)

    def check():
        if stop is not None and stop():
            raise InterruptedError()

    total = max(1, len(items))
    base, span = 0.0, 0.7

    if update:
        for count, ((symbol, name), state, df) in enumerate(
            iter_histories(db, items, stop=stop), start=1
        ):
            report(0.4 * count / total, f"Updating database {count}/{total}: {name}")
        check()
        base, span = 0.4, 0.3

    report(base, "Building market index...")
    db.rebuild_market(market)
    market_ret = db.load_market(market)

    frames = {(tf, d): [] for tf in TIMEFRAMES for d in (+1, -1)}

    for count, (symbol, name) in enumerate(items, start=1):
        check()
        if symbol.startswith("^"):
            continue

        for tf in TIMEFRAMES:
            df = db.load_prices_for_tf(symbol, tf)
            if df is None or df.empty:
                continue
            samples = collect_samples(df, tf, horizon, market_ret)
            for direction, rows in samples.items():
                frames[(tf, direction)].append(rows)

        if count % 5 == 0 or count == total:
            report(base + span * count / total, f"Extracting features {count}/{total}: {name}")

    def log(text):
        check()
        report(base + span + 0.05, text)

    bundle = train_models(frames, horizon, log)
    bundle["market"] = market
    bundle["id"] = db.save_model(bundle, market)
    report(1.0, "Training finished")
    return bundle


def _safe_quote(symbol):
    try:
        return fetch_quote(symbol)
    except Exception:
        return None


def refresh_quotes(db, market, symbols, progress=None, stop=None):
    total = len(symbols)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    saved = []
    done = 0

    if market == "USA":
        for k in range(0, total, QUOTE_BATCH):
            if stop is not None and stop():
                break
            group = symbols[k:k + QUOTE_BATCH]
            prices = fetch_quotes_batch(group)
            for symbol in group:
                done += 1
                result = prices.get(symbol)
                if result is not None:
                    saved.append((symbol, stamp, result[0], result[1]))
            if progress:
                progress(done, total)
    else:
        executor = ThreadPoolExecutor(max_workers=QUOTE_WORKERS)
        try:
            futures = [executor.submit(_safe_quote, s) for s in symbols]
            for symbol, future in zip(symbols, futures):
                if stop is not None and stop():
                    break
                done += 1
                result = future.result()
                if result is not None and result[0] is not None:
                    saved.append((symbol, stamp, result[0], result[1]))
                if progress:
                    progress(done, total)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    db.save_quotes(saved)
    return len(saved)


def data_status(db, market, companies):
    symbols = list(companies)
    last = db.last_dates_for(symbols)
    newest = max(last.values()) if last else None
    days_old = None
    if newest:
        days_old = (pd.Timestamp.now().normalize() - pd.Timestamp(newest)).days
    return {
        "companies": len(symbols),
        "with_prices": len(last),
        "newest": newest,
        "days_old": days_old,
        "list_updated": db.companies_updated(market),
        "quotes_updated": db.quotes_updated(symbols),
    }


# ============================================================
# REAL TIME: live bars (Daily + 30m), signals, alerts & Updater
# ============================================================

MARKET_HOURS = {
    "Saudi": ("Asia/Riyadh", (6, 0, 1, 2, 3), (10, 0), (15, 0)),
    "Egypt": ("Africa/Cairo", (6, 0, 1, 2, 3), (10, 0), (14, 30)),
    "USA": ("America/New_York", (0, 1, 2, 3, 4), (9, 30), (16, 0)),
}


def market_is_open(market, now=None, after_minutes=0):
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        return True

    now = now or datetime.now(timezone.utc)
    try:
        if market == "Metals":
            local = now.astimezone(ZoneInfo("America/New_York"))
            minutes = local.hour * 60 + local.minute
            weekday = local.weekday()
            if weekday == 5 or (weekday == 4 and minutes >= 17 * 60) or (weekday == 6 and minutes < 18 * 60):
                return False
            return True

        config = MARKET_HOURS.get(market)
        if config is None:
            return True
        zone, days, (open_h, open_m), (close_h, close_m) = config
        local = now.astimezone(ZoneInfo(zone))
    except Exception:
        return True

    if local.weekday() not in days:
        return False
    minutes = local.hour * 60 + local.minute
    return open_h * 60 + open_m <= minutes <= close_h * 60 + close_m + after_minutes


def market_is_active(market):
    return market_is_open(market, after_minutes=30)


def store_english_names(db, market, companies):
    known = db.load_english_names()
    names = {}
    if market == "Saudi":
        try:
            names.update(get_saudi_companies(ARGAAM_URL_EN))
        except Exception:
            traceback.print_exc()

    todo = []
    for symbol, name in companies.items():
        if (symbol in names and is_english_name(names[symbol])) or (symbol in known and is_english_name(known[symbol])):
            continue
        if is_english_name(name):
            names[symbol] = name
        elif symbol in EGYPT_FALLBACK:
            names[symbol] = EGYPT_FALLBACK[symbol]
        else:
            todo.append(symbol)

    if todo and len(todo) <= 400:
        with ThreadPoolExecutor(max_workers=QUOTE_WORKERS) as executor:
            for symbol, found in zip(todo, executor.map(english_name, todo)):
                if found:
                    names[symbol] = found

    if names:
        db.save_english_names(names)


def fetch_recent_bars(symbols, interval="1d", period="5d"):
    out = {}
    if not symbols:
        return out
    intraday = interval != "1d"
    try:
        raw = yf.download(
            list(symbols), period=period, interval=interval,
            auto_adjust=False, progress=False, group_by="ticker", threads=True
        )
    except Exception:
        return out
    if raw is None or raw.empty:
        return out

    if isinstance(raw.columns, pd.MultiIndex):
        ticker_level = 1 if "Close" in set(raw.columns.get_level_values(0)) else 0
        for symbol in symbols:
            try:
                part = raw.xs(symbol, axis=1, level=ticker_level)
            except KeyError:
                continue
            df = clean_dataframe(_normalize(part, intraday=intraday))
            if not df.empty:
                out[symbol] = df
    elif len(symbols) == 1:
        df = clean_dataframe(_normalize(raw, intraday=intraday))
        if not df.empty:
            out[symbols[0]] = df

    return out


def live_update(db, symbols, progress=None, stop=None):
    updated = 0
    total = len(symbols)
    for k in range(0, total, LIVE_BATCH):
        if stop is not None and stop():
            break
        group = symbols[k:k + LIVE_BATCH]
        # 1. Daily live bars
        for symbol, df in fetch_recent_bars(group, interval="1d", period="5d").items():
            try:
                db.save_prices(symbol, df)
                db.update_status(symbol, df)
                updated += 1
            except Exception:
                traceback.print_exc()

        # 2. 30-Minute intraday live bars (5d window for fast live updates, 60d on first load)
        need_60d = [s for s in group if db.last_price_30m_ts(s) is None]
        have_30m = [s for s in group if s not in need_60d]
        for sub, per in ((need_60d, "60d"), (have_30m, "5d")):
            if not sub:
                continue
            for symbol, df30 in fetch_recent_bars(sub, interval="30m", period=per).items():
                try:
                    db.save_prices_30m(symbol, df30)
                except Exception:
                    traceback.print_exc()

        if progress:
            progress(min(total, k + len(group)), total)
    return updated


SIGNAL_FRESH_DAYS = {"30m": 4, "Daily": 10, "Weekly": 21, "Monthly": 62}


def evaluate_signals(db, market, symbols, ai=None, market_ret=None,
                     ai_threshold=DEFAULT_AI_THRESHOLD, stop=None):
    baseline = db.signal_count(market) == 0
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    today = pd.Timestamp.now().normalize()
    inactive = db.inactive_symbols(market)

    rows = []
    alerts = []
    judged = 0

    for symbol in symbols:
        if stop is not None and stop():
            break
        if symbol in inactive:
            continue

        df_daily = db.load_prices(symbol)
        df_30m = db.load_prices_30m(symbol)
        if df_daily.empty and df_30m.empty:
            continue

        judged += 1

        for tf in TIMEFRAMES:
            src_df = df_30m if tf == "30m" else df_daily
            data = resample_ohlc(src_df, tf)
            if len(data) < 3:
                continue

            bar = data.index[-1]
            bar_text = bar.strftime("%Y-%m-%d %H:%M") if tf == "30m" else bar.strftime("%Y-%m-%d")

            buy = bool(stop_signal(data).iloc[-1])
            sell = bool(exit_signal(data).iloc[-1])

            price = float(data["Close"].iloc[-1])
            previous = float(data["Close"].iloc[-2])
            change = (price / previous - 1) * 100 if previous else None

            buy_prob = sell_prob = None
            if ai is not None and (buy or sell):
                for direction, flag in ((+1, buy), (-1, sell)):
                    if not flag:
                        continue
                    flags = pd.Series(False, index=data.index)
                    flags.iloc[-1] = True
                    probs = ai_probs(ai, data, flags, tf, direction, market_ret)
                    if probs is not None and np.isfinite(probs.iloc[-1]):
                        if direction > 0:
                            buy_prob = float(probs.iloc[-1])
                        else:
                            sell_prob = float(probs.iloc[-1])

            rows.append((
                symbol, tf, bar_text, price, change,
                int(buy), int(sell), buy_prob, sell_prob, stamp
            ))

            fresh = (today - bar.normalize()).days <= SIGNAL_FRESH_DAYS[tf]
            if buy and fresh:
                alerts.append((stamp, market, symbol, tf, "BUY", bar_text, price, None))
                if buy_prob is not None and buy_prob >= ai_threshold:
                    alerts.append((stamp, market, symbol, tf, "AI_BUY", bar_text, price, buy_prob))

    db.save_signals(rows)
    new = db.add_alerts(alerts, seen=baseline)
    return judged, new


def signals_table(db, market, companies):
    by_symbol = {}
    for (symbol, tf, bar, price, change, buy, sell, buy_prob, sell_prob, updated) in db.load_signals(market):
        by_symbol.setdefault(symbol, {})[tf] = (bar, price, change, bool(buy), buy_prob)

    columns = [
        "Symbol", "Ticker", "Company", "Price", "Chg %", "Bar",
        "Buy 30m", "Buy D", "Buy W", "Buy M",
        "AI 30m", "AI D", "AI W", "AI M",
    ]
    data = []
    for symbol, name in companies.items():
        entry = by_symbol.get(symbol)
        if not entry:
            continue
        daily = entry.get("Daily") or next(iter(entry.values()))
        row = {
            "Symbol": symbol,
            "Ticker": short_symbol(symbol),
            "Company": name,
            "Price": daily[1],
            "Chg %": daily[2],
            "Bar": daily[0],
        }
        for tf, letter in (("30m", "30m"), ("Daily", "D"), ("Weekly", "W"), ("Monthly", "M")):
            e = entry.get(tf)
            row[f"Buy {letter}"] = bool(e and e[3])
            row[f"AI {letter}"] = e[4] if e and e[3] else None
        data.append(row)
    return pd.DataFrame(data, columns=columns)


def alert_text(alert, names=None):
    name = (names or {}).get(alert["symbol"], "")
    kind = "AI BUY" if alert["kind"] == "AI_BUY" else "BUY"
    icon = "🤖🟢" if alert["kind"] == "AI_BUY" else "🟢"
    ai = f"  AI {alert['prob'] * 100:.0f}%" if alert.get("prob") is not None else ""
    return f"{icon} {kind}  {short_symbol(alert['symbol'])} {name} [{alert['tf']}]  {alert['price']:,.2f}{ai}"


def send_telegram(db, text):
    token = db.get_setting("telegram_token", "")
    chat = db.get_setting("telegram_chat", "")
    if not token or not chat:
        return False
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat, "text": text},
            timeout=15
        )
        return response.ok
    except Exception:
        return False


def notify_alerts(db, alerts, names=None):
    if not alerts:
        return
    sent = []
    for alert in alerts:
        if send_telegram(db, alert_text(alert, names)):
            sent.append(alert["id"])
    if sent:
        db.mark_alerts_sent(sent)


class Updater:
    def __init__(self, db):
        self.db = db
        self.thread = None
        self.stop_flag = threading.Event()
        self.wake = threading.Event()
        self.owner = f"{os.getpid()}-{id(self)}"
        self.ai_cache = {}
        self.persisted = 0.0
        self.state = {
            "busy": False, "message": "Not started", "market": "",
            "progress": 0.0, "cycle": 0, "last_ok": None, "error": "",
        }

    def interval(self):
        try:
            return max(30, int(self.db.get_setting("live_interval", DEFAULT_LIVE_INTERVAL)))
        except (TypeError, ValueError):
            return DEFAULT_LIVE_INTERVAL

    def enabled_markets(self):
        chosen = self.db.get_setting("markets", list(MARKETS))
        return [m for m in MARKETS if m in chosen]

    def other_running(self):
        owner = self.db.get_setting("updater_owner", None)
        if not owner or owner.get("owner") == self.owner:
            return False
        return time.time() - owner.get("ts", 0) < max(120, 2 * self.interval())

    def heartbeat(self):
        self.db.set_setting("updater_owner", {"owner": self.owner, "ts": time.time()})

    def say(self, message, progress=None, market=None):
        self.state["message"] = message
        if progress is not None:
            self.state["progress"] = progress
        if market is not None:
            self.state["market"] = market
        if time.time() - self.persisted > 1.0:
            self.persisted = time.time()
            try:
                self.db.set_setting("updater_state", self.state)
                self.heartbeat()
            except Exception:
                pass

    def public_state(self):
        alive = bool(self.thread and self.thread.is_alive())
        state = dict(self.state)
        other = self.other_running()
        if other and not alive:
            shared = self.db.get_setting("updater_state", {}) or {}
            state.update(shared)
        state["running"] = alive or other
        state["own"] = alive
        state["interval"] = self.interval()
        return state

    def start(self):
        if self.thread and self.thread.is_alive():
            return True
        if self.other_running():
            return False
        self.stop_flag.clear()
        self.heartbeat()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        self.stop_flag.set()
        self.wake.set()

    def request(self, markets=None, mode="live"):
        self.db.set_setting("update_request", {
            "markets": list(markets) if markets else ["*"],
            "mode": mode,
            "ts": time.time(),
        })
        self.wake.set()

    def _wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end and not self.stop_flag.is_set():
            if self.wake.wait(timeout=2):
                self.wake.clear()
                return
            if self.db.get_setting("update_request"):
                return
            self.heartbeat()

    def _loop(self):
        while not self.stop_flag.is_set():
            try:
                self.cycle()
            except Exception as error:
                traceback.print_exc()
                self.state["error"] = str(error)
            self.say("Waiting for the next update", 0.0, "")
            self._wait(self.interval())
        self.say("Stopped", 0.0, "")

    def cycle(self):
        db = self.db
        request = db.get_setting("update_request")
        if request:
            db.set_setting("update_request", None)
        forced = {}
        if request:
            for market in request.get("markets", []):
                forced[market] = request.get("mode", "live")

        enabled = self.enabled_markets()
        self.state["busy"] = True
        changed = False

        for market in MARKETS:
            mode = forced.get(market) or forced.get("*")
            if mode is None:
                if market not in enabled:
                    continue
                if not (market_is_active(market) or db.signal_count(market) == 0):
                    continue
                mode = "auto"
            if self.stop_flag.is_set():
                break
            self.update_market(market, mode)
            changed = True

        self.state["busy"] = False
        if changed:
            self.state["cycle"] += 1
            self.state["last_ok"] = time.time()
            db.bump_version()

    def _ai(self, market):
        model_id = self.db.latest_model_id(market)
        if model_id is None:
            return None
        cached = self.ai_cache.get(market)
        if cached and cached.get("id") == model_id:
            return cached
        bundle = self.db.load_latest_model(market)
        self.ai_cache[market] = bundle
        return bundle

    def _companies(self, market, force):
        db = self.db
        stamp = db.get_setting(f"companies_ts_{market}", 0)
        saved, _ = stored_company_list(db, market)
        if force or not saved or time.time() - stamp > 12 * 3600:
            companies, note, error = load_company_list(db, market)
            if companies and not error and "offline" not in note:
                db.set_setting(f"companies_ts_{market}", time.time())
                try:
                    store_english_names(db, market, companies)
                except Exception:
                    traceback.print_exc()
        return db.company_list(market)

    def update_market(self, market, mode="auto"):
        db = self.db
        label = MARKET_LABELS[market]
        stop = self.stop_flag.is_set
        try:
            self.say(f"{label}: company list", 0.0, market)
            companies = self._companies(market, mode == "full")
            symbols = list(companies)
            if not symbols:
                return

            if mode != "evaluate":
                today = time.strftime("%Y-%m-%d")
                done_day = db.get_setting(f"history_day_{market}", "")
                history_all = (
                    mode == "full"
                    or done_day == ""
                    or (done_day != today and not market_is_open(market))
                )
                last = db.last_dates_for(symbols)
                targets = symbols if history_all else [s for s in symbols if s not in last]

                if targets:
                    items = [(s, companies[s]) for s in targets]
                    total = len(items)
                    for count, ((symbol, name), state, df) in enumerate(
                        iter_histories(db, items, stop=stop), start=1
                    ):
                        self.say(f"{label}: history {count}/{total}", count / total, market)

                if history_all and not stop():
                    db.set_setting(f"history_day_{market}", today)
                    try:
                        self.say(f"{label}: prices / P/E", 0.0, market)
                        refresh_quotes(db, market, symbols, stop=stop)
                        db.rebuild_market(market)
                        resolve_predictions(db)
                    except Exception:
                        traceback.print_exc()

                inactive = db.inactive_symbols(market)
                active = [s for s in symbols if s not in inactive]
                self.say(f"{label}: live prices (Daily + 30m)", 0.0, market)
                live_update(
                    db, active,
                    progress=lambda c, t: self.say(f"{label}: live {c}/{t}", c / max(1, t), market),
                    stop=stop
                )

            self.say(f"{label}: signals", 0.0, market)
            ai = self._ai(market)
            threshold = float(db.get_setting("ai_threshold", DEFAULT_AI_THRESHOLD))
            judged, new = evaluate_signals(
                db, market, symbols, ai, db.load_market(market), threshold, stop=stop
            )
            notify_alerts(db, new, companies)
            db.set_setting(f"last_update_{market}", time.time())
            if new:
                self.say(f"{label}: {len(new)} new alert(s)", 1.0, market)
        except Exception as error:
            traceback.print_exc()
            self.state["error"] = f"{label}: {error}"
            self.say(f"{label}: error - {error}", 0.0, market)


# ============================================================
# ACCURACY & ANTI-OVERFIT REPORT TEXTS
# ============================================================

def score_lines(df, current_tf, horizon, df_30m=None):
    lines = [
        f"Accuracy judged {horizon} bar(s) after each signal.",
        "Format: Signals | Accuracy | Baseline | Average move",
    ]
    for tf in TIMEFRAMES:
        marker = "▶" if tf == current_tf else " "
        src = df_30m if (tf == "30m" and df_30m is not None) else df
        data = resample_ohlc(src, tf)
        if len(data) < 3:
            lines.append(f"{marker} {tf:<7}: Not enough data")
            continue
        parts = []
        for label, signal_fn, direction in (("Buy ▲", stop_signal, +1), ("Sell ▼", exit_signal, -1)):
            result = signal_score(data, signal_fn(data), horizon, direction)
            if result["n"] == 0:
                parts.append(f"{label}: No signals")
            else:
                parts.append(
                    f"{label}: {result['n']} sig | {result['hit']:.1f}% "
                    f"(base {result['base']:.1f}%) | {result['avg']:+.2f}%"
                )
        lines.append(f"{marker} {tf:<7}: " + "   ".join(parts))
    return lines


def ai_lines(db, ai, threshold, horizon):
    lines = [
        f"Purged Walk-Forward Validation (horizon {ai['horizon']} bar(s), min conf {threshold * 100:.0f}%):",
        f"Anti-Overfit: {ai.get('anti_overfit', 'L2 + Embargo + EarlyStop')}",
    ]
    if horizon != ai["horizon"]:
        lines.append(f"NOTE: Horizon ({horizon}) differs from trained ({ai['horizon']}) - train again.")

    for tf in TIMEFRAMES:
        parts = []
        for label, direction in (("Buy ▲", +1), ("Sell ▼", -1)):
            r = ai_report(ai, (tf, direction), threshold)
            if r is None:
                parts.append(f"{label}: not trained")
                continue
            auc = f"OOS AUC {r['auc']:.2f}" if np.isfinite(r["auc"]) else "AUC n/a"
            gap = f"Gap {r['overfit_gap']:+.2f}" if r.get("overfit_gap") is not None else ""
            if r["n"] == 0:
                parts.append(f"{label}: {r['n_all']} | {r['hit_all']:.1f}% -> 0 pass ({auc} {gap})")
            else:
                parts.append(
                    f"{label}: {r['n_all']}->{r['n']} | {r['hit']:.1f}% | "
                    f"{r['avg']:+.2f}% ({auc} {gap}, {r['n_features_kept']} feats)"
                )
        lines.append(f"  {tf:<7}: " + "   ".join(parts))

    try:
        live, pending = db.live_record(ai.get("id"), threshold)
    except Exception:
        live, pending = {}, 0

    if live or pending:
        lines.append(f"Live forward record ({pending} signals awaiting outcome):")
        for tf in TIMEFRAMES:
            parts = []
            for label, direction in (("Buy ▲", +1), ("Sell ▼", -1)):
                r = live.get((tf, direction))
                if r is not None:
                    parts.append(f"{label}: {r['n_all']}->{r['n']} | {r['hit']:.1f}%")
            if parts:
                lines.append(f"  {tf:<7}: " + "   ".join(parts))
    return lines


# ============================================================
# INTERFACE 1: ENHANCED STREAMLIT WEB DASHBOARD
# ============================================================

def run_streamlit_ui():
    import plotly.graph_objects as go
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(
        page_title="Chart Viewer Pro - Live AI Signals",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    ss = st.session_state
    DEFAULT_EXPORT_DIR = os.path.join(BASE_DIR, "exports")
    MAX_OPTIONS = 2000
    PLOT_CONFIG = {"scrollZoom": True, "displaylogo": False}

    PAGES = [
        "📊 Dashboard",
        "📈 Chart",
        "🎯 Signals",
        "🔔 Alerts",
        "🤖 AI",
        "🗄 Data & Export",
    ]

    # Enhanced Modern Financial UI Styling
    st.markdown(
        """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 96%;}
    /* Modern Gradient Header Banner */
    .cv-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #1d4ed8 100%);
        color: #f8fafc;
        padding: 14px 22px;
        border-radius: 14px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
    }
    .cv-banner h2 {margin: 0; font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em; color: #ffffff;}
    .cv-sub {font-size: 0.82rem; color: #cbd5e1; margin-top: 2px;}
    .pill {display:inline-block; padding:4px 13px; border-radius:999px;
           font-size:0.78rem; font-weight:700; white-space:nowrap; letter-spacing: 0.03em;}
    .pill-live  {background:rgba(16,185,129,0.2); color:#34d399; border: 1px solid rgba(52,211,153,0.4);}
    .pill-wait  {background:rgba(59,130,246,0.22); color:#93c5fd; border: 1px solid rgba(147,197,253,0.4);}
    .pill-stale {background:rgba(245,158,11,0.22); color:#fcd34d; border: 1px solid rgba(252,211,77,0.4);}
    .pill-off   {background:rgba(239,68,68,0.22); color:#fca5a5; border: 1px solid rgba(252,165,165,0.4);}
    /* Signal Cards */
    .sig {
        border: 1px solid rgba(148, 163, 184, 0.35);
        background: linear-gradient(180deg, rgba(248,250,252,0.06) 0%, rgba(148,163,184,0.04) 100%);
        border-radius: 12px;
        padding: 10px 14px;
        margin-bottom: 6px;
        line-height: 1.55;
        transition: transform 0.15s ease;
    }
    .sig b {font-size: 0.98rem; letter-spacing: 0.01em;}
    .buy  {color:#10b981; font-weight:800;}
    .ai   {color:#3b82f6; font-weight:800;}
    .none {opacity:.58;}
    /* Metric Cards */
    div[data-testid="stMetric"] {
        border: 1px solid rgba(148, 163, 184, 0.3);
        border-radius: 12px;
        padding: 12px 16px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    </style>
    """,
        unsafe_allow_html=True,
    )

    @st.cache_resource
    def get_db():
        return Database(DB_FILE)

    @st.cache_resource
    def get_updater():
        updater = Updater(get_db())
        if get_db().get_setting("auto_update", True):
            updater.start()
        return updater

    db = get_db()
    updater = get_updater()

    def read_prices_pkl(symbol, tf, version):
        """Accelerated via PickleAccelerator (L1 RAM + L2 Pickle disk)."""
        if tf == "30m":
            return db.load_prices_30m(symbol)
        return db.load_prices(symbol)

    def load_ai_pkl(market):
        return db.load_latest_model(market)

    def read_market_return_pkl(market, version):
        return db.load_market(market)

    def beep():
        components.html(
            "<script>try{const c=new (window.AudioContext||window.webkitAudioContext)();"
            "const o=c.createOscillator();const g=c.createGain();o.connect(g);"
            "g.connect(c.destination);o.frequency.value=880;g.gain.value=0.15;"
            "o.start();setTimeout(()=>{o.stop();c.close()},350);}catch(e){}</script>",
            height=0,
        )

    def age_text(seconds):
        if seconds is None:
            return "never"
        if seconds < 90:
            return "just now"
        if seconds < 5400:
            return f"{seconds / 60:.0f} min ago"
        if seconds < 172800:
            return f"{seconds / 3600:.0f} h ago"
        return f"{seconds / 86400:.0f} days ago"

    def go_to(symbol):
        ss["_goto"] = symbol
        st.rerun()

    def pick_row(table, state_key):
        state = ss.get(state_key)
        if state is None or table is None or table.empty:
            return None
        try:
            rows = list(state["selection"]["rows"])
        except Exception:
            return None
        if not rows or rows[0] >= len(table):
            return None
        return table.iloc[rows[0]]["Symbol"]

    def table_with_pick(table, key, **kwargs):
        try:
            st.dataframe(
                table, hide_index=True, use_container_width=True,
                on_select="rerun", selection_mode="single-row", key=key, **kwargs
            )
            return pick_row(table, key)
        except TypeError:
            st.dataframe(table, hide_index=True, use_container_width=True, **kwargs)
            return None

    if ss.pop("_enable_ai", False):
        ss["ai_on"] = True
        st.toast("Regularized AI trained - AI filter & alerts are active.", icon="🤖")

    if "_goto" in ss:
        target = ss.pop("_goto")
        ss["page"] = PAGES[1]
        ss["market"] = market_of(target)
        ss["symbol"] = target
        ss["_pending_symbol"] = target
        ss["search"] = ""

    def build_chart(symbol, name, tf, df, ai, market_ret, threshold, db_lines, tool_on):
        data = resample_ohlc(df, tf)
        if len(data) < 3:
            return None

        full = data.assign(stop=stop_signal(data), exit=exit_signal(data))
        full["buy_p"] = np.nan
        full["sell_p"] = np.nan

        use_ai = ai is not None
        if use_ai:
            for col, flag, direction in (("buy_p", "stop", +1), ("sell_p", "exit", -1)):
                probs = ai_probs(ai, full, full[flag], tf, direction, market_ret)
                if probs is not None:
                    full[col] = probs

        tail = full.tail(CANDLES)
        n = len(tail)
        opens = tail["Open"].values
        highs = tail["High"].values
        lows = tail["Low"].values
        closes = tail["Close"].values
        stops = tail["stop"].values
        exits = tail["exit"].values
        buy_p = tail["buy_p"].values
        sell_p = tail["sell_p"].values

        y_min = float(lows.min())
        y_max = float(highs.max())
        price_range = max(y_max - y_min, abs(y_max) * 0.01, 1.0)

        if tf == "Monthly":
            date_format = "%Y-%m"
        elif tf == "30m":
            date_format = "%m-%d %H:%M"
        else:
            date_format = "%Y-%m-%d"

        dates = [d.strftime(date_format) for d in tail.index]
        x = list(range(n))

        hover = [
            f"<b>{dates[i]}</b><br>Open: {opens[i]:,.2f} | High: {highs[i]:,.2f}"
            f"<br>Low: {lows[i]:,.2f} | Close: {closes[i]:,.2f}"
            for i in range(n)
        ]

        buy_all = [i for i in range(n) if stops[i]]
        sell_all = [i for i in range(n) if exits[i]]

        if use_ai:
            buy_idx = [i for i in buy_all if not np.isfinite(buy_p[i]) or buy_p[i] >= threshold]
            sell_idx = [i for i in sell_all if not np.isfinite(sell_p[i]) or sell_p[i] >= threshold]
        else:
            buy_idx = buy_all
            sell_idx = sell_all

        dropped_buy = [i for i in buy_all if i not in set(buy_idx)]
        dropped_sell = [i for i in sell_all if i not in set(sell_idx)]

        fig = go.Figure()

        # Modern Emerald & Crimson Candlesticks
        fig.add_trace(go.Candlestick(
            x=x, open=opens, high=highs, low=lows, close=closes,
            name="Price", text=hover, hoverinfo="text", showlegend=False,
            increasing=dict(line=dict(color="#10b981", width=1.2), fillcolor="#10b981"),
            decreasing=dict(line=dict(color="#ef4444", width=1.2), fillcolor="#ef4444"),
        ))

        gap = price_range * 0.038

        def add_marks(idx, ys, symbol_name, color, label, size, texts=None, text_position=None, outline=None):
            if not idx:
                return
            fig.add_trace(go.Scatter(
                x=idx, y=ys,
                mode="markers+text" if texts else "markers",
                name=label,
                marker=dict(symbol=symbol_name, size=size, color=color, line=outline or dict(width=0)),
                text=texts, textposition=text_position,
                textfont=dict(size=10, color=color, family="Segoe UI, sans-serif"),
                hoverinfo="skip" if not texts else "text",
            ))

        buy_text = [f"{buy_p[i] * 100:.0f}%" if np.isfinite(buy_p[i]) else "" for i in buy_idx] if use_ai else None
        sell_text = [f"{sell_p[i] * 100:.0f}%" if np.isfinite(sell_p[i]) else "" for i in sell_idx] if use_ai else None

        add_marks(buy_idx, [lows[i] - gap for i in buy_idx], "triangle-up", "#059669", "Buy", 13, buy_text, "bottom center")
        add_marks(sell_idx, [highs[i] + gap for i in sell_idx], "triangle-down", "#2563eb", "Sell", 13, sell_text, "top center")
        add_marks(dropped_buy, [lows[i] - gap for i in dropped_buy], "triangle-up", "#cbd5e1", "Buy rejected by AI", 9, outline=dict(color="#64748b", width=1))
        add_marks(dropped_sell, [highs[i] + gap for i in dropped_sell], "triangle-down", "#cbd5e1", "Sell rejected by AI", 9, outline=dict(color="#64748b", width=1))

        offset = len(full) - n
        shown = []
        for line_id, bar_date, kind in db_lines:
            stamp = pd.Timestamp(bar_date)
            if stamp not in full.index:
                continue
            price = float(full.at[stamp, "High" if kind == "high" else "Low"])
            pos = int(full.index.get_loc(stamp)) - offset
            shown.append({
                "id": line_id, "kind": kind, "price": price,
                "pos": pos, "start": max(pos, 0), "date": bar_date,
            })

        right = n + 7 if shown else n
        for ln in shown:
            fig.add_shape(
                type="line", x0=ln["start"], x1=right, y0=ln["price"], y1=ln["price"],
                line=dict(color=LINE_COLOR, width=1.8, dash="solid"), layer="above",
            )
            fig.add_annotation(
                x=right, y=ln["price"], text=f"{ln['price']:,.2f}",
                showarrow=False, xanchor="right", yanchor="bottom",
                font=dict(size=11, color="#92400e"), bgcolor="#fef3c7",
                bordercolor=LINE_COLOR, borderwidth=1, borderpad=3,
            )
            if ln["pos"] >= 0:
                fig.add_trace(go.Scatter(
                    x=[ln["pos"]], y=[ln["price"]], mode="markers",
                    marker=dict(size=7, color=LINE_COLOR), hoverinfo="skip", showlegend=False,
                ))

        if tool_on:
            for label, ys in (("High", highs), ("Low", lows)):
                fig.add_trace(go.Scatter(
                    x=x, y=ys, mode="markers", name=f"{label} points", showlegend=False,
                    marker=dict(size=8, color="rgba(245,158,11,0.45)", line=dict(color=LINE_COLOR, width=1)),
                    hovertemplate=f"{label} %{{y:,.2f}}<extra></extra>",
                ))

        ticks = list(range(0, n, max(1, n // 10)))
        fig.update_layout(
            template="plotly_white",
            height=690,
            margin=dict(l=12, r=12, t=54, b=12),
            title=dict(
                text=f"<b>{short_symbol(symbol)}</b> — {name}  <span style='color:#64748b;font-size:13px'>({tf} · last {n} bars)</span>",
                font=dict(size=16)
            ),
            xaxis=dict(
                range=[-1, right], tickmode="array", tickvals=ticks,
                ticktext=[dates[i] for i in ticks], rangeslider=dict(visible=False),
                showgrid=True, gridcolor="rgba(148,163,184,0.16)",
            ),
            yaxis=dict(
                range=[y_min - price_range * 0.13, y_max + price_range * 0.13],
                showgrid=True, gridcolor="rgba(148,163,184,0.16)",
            ),
            legend=dict(orientation="h", y=1.05, x=0),
            hovermode="closest",
            clickmode="event+select",
        )

        return {
            "fig": fig, "tail": tail, "highs": highs, "lows": lows,
            "n": n, "dates": dates, "shown": shown,
            "buys": len(buy_idx), "sells": len(sell_idx), "use_ai": use_ai,
        }

    def clicked_point(event, n, highs, lows):
        try:
            points = list(event["selection"]["points"])
        except Exception:
            return None
        for pt in reversed(points):
            try:
                idx = int(round(float(pt["x"])))
                y = float(pt["y"])
            except Exception:
                continue
            if 0 <= idx < n:
                kind = "high" if abs(y - highs[idx]) <= abs(y - lows[idx]) else "low"
                return idx, kind
        return None

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.markdown("### 📈 Chart Viewer Pro")
        st.caption("Pickle-Accelerated · 30m + Multi-TF AI")
        page = st.radio("Screen", PAGES, key="page", label_visibility="collapsed")
        st.divider()

        market = st.radio("Market", MARKETS, format_func=lambda m: MARKET_LABELS[m], key="market")

        if market == "USA":
            def save_us_indices():
                chosen = ss.get("us_indices_choice") or list(US_INDEX_LABELS)
                db.set_setting("us_indices", list(chosen))
                updater.request(["USA"], "evaluate")

            st.multiselect(
                "US market = members of", list(US_INDEX_LABELS),
                default=db.selected_us_indices(), key="us_indices_choice",
                on_change=save_us_indices,
            )

        hide = st.checkbox("Hide inactive stocks", value=True, key="hide_inactive")
        st.divider()

        unseen = db.unseen_count(market)
        st.metric("New Alerts", unseen)
        if st.button("Mark all as seen", use_container_width=True, disabled=unseen == 0, key="seen_sidebar"):
            db.mark_alerts_seen()
            st.rerun()

        ss.setdefault("sound", bool(db.get_setting("sound", True)))
        sound = st.checkbox("Sound on new alert", key="sound")
        if sound != bool(db.get_setting("sound", True)):
            db.set_setting("sound", sound)

    # ---------------- LOAD DATA ----------------
    version = db.data_version()
    companies_all = db.company_list(market)
    visible, hidden = visible_companies(db, market, companies_all, hide, ss.get("symbol"))
    ordered = sorted(visible, key=lambda s: (not s.startswith("^"), s))
    ai = load_ai_pkl(market)
    ai_threshold = float(db.get_setting("ai_threshold", DEFAULT_AI_THRESHOLD))
    frame = signals_table(db, market, visible)
    names_all = db.load_companies()
    ss["last_symbol"] = ss.get("last_symbol", {})

    # ---------------- ALERTS TOAST ----------------
    ss.setdefault("toast_id", version[1])
    fresh_alerts = db.alerts_after(ss["toast_id"])
    if fresh_alerts:
        ss["toast_id"] = max(a["id"] for a in fresh_alerts)
        for alert in fresh_alerts[-8:]:
            st.toast(alert_text(alert, names_all), icon="🤖" if alert["kind"] == "AI_BUY" else "🟢")
        if db.get_setting("sound", True):
            beep()

    # ---------------- LIVE HEADER ----------------
    def status_block():
        state = updater.public_state()
        current = db.data_version()
        if ss.get("_ver") is None:
            ss["_ver"] = current
        elif ss["_ver"] != current:
            ss["_ver"] = current
            st.rerun()

        last = db.get_setting(f"last_update_{market}")
        age = None if not last else time.time() - last
        open_now = market_is_open(market)

        if state.get("busy") and state.get("running"):
            pill = '<span class="pill pill-wait">⟳ UPDATING</span>'
        elif state.get("running") and (age is not None and (age < 3 * state.get("interval", 300) or not open_now)):
            pill = '<span class="pill pill-live">● LIVE · PICKLE FAST-CACHE</span>'
        elif state.get("running"):
            pill = '<span class="pill pill-stale">● WAITING FOR DATA</span>'
        else:
            pill = '<span class="pill pill-off">● UPDATER OFF</span>'

        st.markdown(
            f"""
            <div class="cv-banner">
                <div>
                    <h2>{MARKET_LABELS[market]} &nbsp; {pill}</h2>
                    <div class="cv-sub">
                        Market {'Open' if open_now else 'Closed'} · Last sync {age_text(age)} ·
                        Timeframes: 30m, Daily, Weekly, Monthly · {state.get('message', '')}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if state.get("busy") and state.get("running"):
            st.progress(min(1.0, max(0.0, float(state.get("progress") or 0.0))))

    if hasattr(st, "fragment"):
        status_block = st.fragment(run_every=3)(status_block)
    status_block()

    def percent(value):
        return None if value is None or pd.isna(value) else round(float(value) * 100)

    def signal_views(frame, threshold):
        if frame.empty:
            return frame, frame
        ai_cols = ["AI 30m", "AI D", "AI W", "AI M"]
        buy_cols = ["Buy 30m", "Buy D", "Buy W", "Buy M"]
        best = frame[ai_cols].astype(float).max(axis=1)

        buy = frame[frame[buy_cols].any(axis=1)].copy()
        buy["Timeframes"] = buy.apply(
            lambda r: ", ".join(tf for tf, c in (("30m", "Buy 30m"), ("D", "Buy D"), ("W", "Buy W"), ("M", "Buy M")) if r[c]),
            axis=1,
        )

        ai_rows = frame[best >= threshold].copy()
        ai_rows["AI %"] = (best[best >= threshold] * 100).round(0)
        ai_rows["Timeframes"] = ai_rows.apply(
            lambda r: ", ".join(
                tf for tf, c in (("30m", "AI 30m"), ("D", "AI D"), ("W", "AI W"), ("M", "AI M"))
                if pd.notna(r[c]) and r[c] >= threshold
            ),
            axis=1,
        )
        return buy, ai_rows.sort_values("AI %", ascending=False)

    PRICE_CFG = {
        "Price": st.column_config.NumberColumn("Price", format="%.2f"),
        "Chg %": st.column_config.NumberColumn("Chg %", format="%+.2f%%"),
    }

    # ---------------- SCREENS ----------------
    def screen_dashboard():
        buy, ai_rows = signal_views(frame, ai_threshold)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Active Symbols", f"{len(visible):,}")
        c2.metric("Rule Buy Signals", f"{len(buy):,}")
        c3.metric(f"AI Buy (≥ {ai_threshold * 100:.0f}%)", f"{len(ai_rows):,}")
        c4.metric("Unseen Alerts", db.unseen_count(market))

        if frame.empty:
            st.info("Building market database in background (Daily + 30m bars)...")
        if ai is None:
            st.warning("Regularized AI not trained for this market yet — open the 🤖 AI tab to train.")

        left, right = st.columns(2)
        clicked = None
        with left:
            st.subheader("🤖 AI Buy Signals (30m / D / W / M)")
            if ai_rows.empty:
                st.caption("No current Buy signal reaches the AI confidence threshold.")
            else:
                clicked = table_with_pick(
                    ai_rows[["Symbol", "Ticker", "Company", "Price", "Chg %", "Timeframes", "AI %"]],
                    "dash_ai",
                    column_order=["Ticker", "Company", "Price", "Chg %", "Timeframes", "AI %"],
                    column_config={**PRICE_CFG, "AI %": st.column_config.NumberColumn("AI %", format="%.0f%%")},
                    height=340,
                ) or clicked

        with right:
            st.subheader("🟢 Rule Buy Signals (30m / D / W / M)")
            if buy.empty:
                st.caption("No active rule Buy signals.")
            else:
                clicked = table_with_pick(
                    buy[["Symbol", "Ticker", "Company", "Price", "Chg %", "Timeframes"]],
                    "dash_buy",
                    column_order=["Ticker", "Company", "Price", "Chg %", "Timeframes"],
                    column_config=PRICE_CFG,
                    height=340,
                ) or clicked

        st.subheader("🔔 Latest Alerts")
        alerts = db.recent_alerts(12, market)
        if not alerts:
            st.caption("No alerts recorded yet.")
        for alert in alerts:
            st.markdown(
                f"{'🟡' if not alert['seen'] else '⚪'} `{alert['ts'][5:16]}` &nbsp; {alert_text(alert, names_all)}"
            )
        if clicked:
            go_to(clicked)

    def screen_chart():
        if not ordered:
            st.info("Downloading company list...")
            return

        wanted = ss.pop("_pending_symbol", None)
        if wanted:
            ss["symbol"] = wanted
            ss["_market_seen"] = market
        elif ss.get("_market_seen") != market:
            ss["_market_seen"] = market
            last = ss["last_symbol"].get(market)
            ss["symbol"] = last if last in visible else ordered[0]
        elif ss.get("symbol") not in companies_all:
            ss["symbol"] = ordered[0]

        c_search, c_pick, c_prev, c_next = st.columns([2, 5, 1, 1])
        term = c_search.text_input("Search", key="search", placeholder="ticker or name").strip().lower()
        options = [s for s in ordered if not term or term in s.lower() or term in companies_all[s].lower()]
        current = ss.get("symbol")
        if current in companies_all and current not in options:
            options = [current] + options
        if not options:
            st.warning("No company matches the search.")
            return
        options = options[:MAX_OPTIONS]
        if current not in options:
            ss["symbol"] = options[0]

        def step(delta):
            cur = ss.get("symbol")
            i = options.index(cur) if cur in options else 0
            ss["symbol"] = options[(i + delta) % len(options)]

        c_prev.write("")
        c_next.write("")
        c_prev.button("◀", on_click=step, args=(-1,), use_container_width=True)
        c_next.button("▶", on_click=step, args=(1,), use_container_width=True)

        symbol = c_pick.selectbox(
            "Company", options, key="symbol",
            format_func=lambda s: f"{short_symbol(s)} - {companies_all.get(s, '')}",
        )
        ss["last_symbol"][market] = symbol
        name = companies_all.get(symbol, "")

        t1, t2, t3, t4 = st.columns([3.5, 1.2, 2.5, 2.5])
        tf = t1.radio("Timeframe", TIMEFRAMES, horizontal=True, key="tf", index=1)
        horizon = int(t2.number_input("Horizon", min_value=1, max_value=60, value=5, step=1, key="horizon"))
        use_ai = t3.checkbox("AI filter on marks", key="ai_on", disabled=ai is None) and ai is not None
        threshold = t3.slider("Min confidence %", 40, 100, 40, key="conf") / 100.0
        tool_on = t4.checkbox("Line tool (magnet)", key="tool")
        t4.caption("Pickle cache active · Saved per timeframe")

        # 4 Timeframe Signal Cards (30m, Daily, Weekly, Monthly)
        mine = {row[1]: row for row in db.load_signals(market) if row[0] == symbol}
        cols = st.columns(len(TIMEFRAMES))
        for col, tf_name in zip(cols, TIMEFRAMES):
            row = mine.get(tf_name)
            if row is None:
                col.markdown(f'<div class="sig none"><b>{tf_name}</b><br>no data</div>', unsafe_allow_html=True)
                continue
            _, _, bar, price, change, buy, sell, buy_p, sell_p, _ = row
            parts = []
            if buy:
                parts.append('<span class="buy">BUY</span>')
                if buy_p is not None:
                    tag = "ai" if buy_p >= ai_threshold else "none"
                    parts.append(f'<span class="{tag}">AI {buy_p * 100:.0f}%</span>')
            if sell:
                parts.append('<span class="none">SELL rule</span>')
            if not parts:
                parts.append('<span class="none">no signal</span>')
            chg = f" ({change:+.2f}%)" if change is not None else ""
            col.markdown(
                f'<div class="sig"><b>{tf_name}</b> · {bar}<br>{price:,.2f}{chg}<br>{" &nbsp; ".join(parts)}</div>',
                unsafe_allow_html=True,
            )

        df = read_prices_pkl(symbol, tf, version)
        if df is None or df.empty:
            if tf == "30m":
                with st.spinner("Fetching 30-minute intraday history (last 60 days)..."):
                    df = fetch_history_30m(symbol)
                    if not df.empty:
                        db.save_prices_30m(symbol, df)
            if df is None or df.empty:
                st.warning(f"No {tf} prices available for {symbol} yet.")
                return

        built = build_chart(
            symbol, name, tf, df, ai if use_ai else None,
            read_market_return_pkl(market, version), threshold,
            db.load_lines(symbol, tf), tool_on,
        )
        if built is None:
            st.warning("Not enough data for this timeframe.")
            return

        chart_key = f"chart_{symbol}_{tf}_{ss.get('chart_ver', 0)}_{int(tool_on)}"
        if tool_on:
            try:
                event = st.plotly_chart(
                    built["fig"], use_container_width=True, key=chart_key,
                    on_select="rerun", selection_mode="points", config=PLOT_CONFIG,
                )
                hit = clicked_point(event, built["n"], built["highs"], built["lows"])
                if hit is not None:
                    idx, kind = hit
                    fmt = "%Y-%m-%d %H:%M" if tf == "30m" else "%Y-%m-%d"
                    db.add_line(symbol, tf, built["tail"].index[idx].strftime(fmt), kind)
                    ss["chart_ver"] = ss.get("chart_ver", 0) + 1
                    st.rerun()
            except TypeError:
                st.plotly_chart(built["fig"], use_container_width=True, key=chart_key, config=PLOT_CONFIG)
        else:
            st.plotly_chart(built["fig"], use_container_width=True, key=chart_key, config=PLOT_CONFIG)

        def bump():
            ss["chart_ver"] = ss.get("chart_ver", 0) + 1

        shown_lines = built["shown"]
        l1, l2, _ = st.columns([1, 1, 4])
        l1.button("Undo line", on_click=lambda: (db.delete_last_line(symbol, tf), bump()), disabled=not shown_lines, use_container_width=True)
        l2.button("Clear lines", on_click=lambda: (db.clear_lines(symbol, tf), bump()), disabled=not shown_lines, use_container_width=True)

        df_daily = db.load_prices(symbol)
        df_30m = db.load_prices_30m(symbol)
        text = score_lines(df_daily, tf, horizon, df_30m=df_30m)
        if ai is not None:
            text += [""] + ai_lines(db, ai, threshold, horizon)
        with st.expander("Accuracy & Anti-Overfit Out-of-Sample Report", expanded=True):
            st.code("\n".join(text), language=None)

    def screen_signals():
        if frame.empty:
            st.info("No signals in the database yet.")
            return

        f1, f2, f3, f4 = st.columns([3, 2.5, 2, 2])
        term = f1.text_input("Search", key="sig_search", placeholder="ticker or name").strip().lower()
        shown = f2.multiselect("Timeframes", ["30m", "D", "W", "M"], default=["30m", "D", "W", "M"], key="sig_tf")
        only = f3.radio("Show", ["All", "Buy rule", "AI Buy"], horizontal=True, key="sig_only")
        minimum = f4.slider("Min AI %", 0, 100, int(ai_threshold * 100), key="sig_min") / 100.0

        table = frame.copy()
        if term:
            mask = table["Company"].str.lower().str.contains(term, regex=False) | table["Ticker"].str.lower().str.contains(term, regex=False)
            table = table[mask]

        buy_cols = [f"Buy {x}" for x in shown]
        ai_cols = [f"AI {x}" for x in shown]

        if only == "Buy rule":
            table = table[table[buy_cols].any(axis=1)] if buy_cols else table.iloc[0:0]
        elif only == "AI Buy":
            best = table[ai_cols].astype(float).max(axis=1) if ai_cols else None
            table = table[best >= minimum] if best is not None else table.iloc[0:0]

        for col in ("AI 30m", "AI D", "AI W", "AI M"):
            table[col] = table[col].map(percent)

        st.caption(f"{len(table):,} of {len(frame):,} companies · click a row to open chart")
        clicked = table_with_pick(
            table, "sig_table",
            column_order=["Ticker", "Company", "Price", "Chg %"] + buy_cols + ai_cols,
            column_config={
                **PRICE_CFG,
                **{c: st.column_config.CheckboxColumn(c) for c in buy_cols},
                **{c: st.column_config.NumberColumn(c, format="%d%%") for c in ai_cols},
            },
            height=620,
        )
        if clicked:
            go_to(clicked)

    def screen_alerts():
        left, right = st.columns([3, 2])
        with right:
            st.subheader("Alert Settings")
            threshold = st.slider("AI Buy min confidence (%)", 40, 100, int(ai_threshold * 100), key="alert_threshold") / 100.0
            if abs(threshold - ai_threshold) > 1e-9:
                db.set_setting("ai_threshold", threshold)
                updater.request([market], "evaluate")

            token = st.text_input("Telegram Bot token", value=db.get_setting("telegram_token", ""), type="password", key="tg_token")
            chat = st.text_input("Telegram Chat id", value=db.get_setting("telegram_chat", ""), key="tg_chat")
            b1, b2 = st.columns(2)
            if b1.button("Save", use_container_width=True, key="tg_save"):
                db.set_setting("telegram_token", token.strip())
                db.set_setting("telegram_chat", chat.strip())
                st.success("Saved")
            if b2.button("Send test", use_container_width=True, key="tg_test"):
                db.set_setting("telegram_token", token.strip())
                db.set_setting("telegram_chat", chat.strip())
                ok = send_telegram(db, "✅ Chart Viewer Pro: test alert")
                st.success("Sent") if ok else st.error("Failed")

        with left:
            st.subheader("Alert History")
            scope = st.radio("Market", ["This market", "All markets"], horizontal=True, key="alert_scope")
            kind = st.radio("Type", ["All", "AI Buy", "Buy"], horizontal=True, key="alert_kind")
            alerts = db.recent_alerts(500, market if scope == "This market" else None)
            if kind == "AI Buy":
                alerts = [a for a in alerts if a["kind"] == "AI_BUY"]
            elif kind == "Buy":
                alerts = [a for a in alerts if a["kind"] == "BUY"]

            if not alerts:
                st.info("No alerts recorded yet.")
            else:
                table = pd.DataFrame([
                    {
                        "Symbol": a["symbol"], "New": "●" if not a["seen"] else "",
                        "Time": a["ts"][5:16], "Market": MARKET_LABELS.get(a["market"], a["market"]),
                        "Ticker": short_symbol(a["symbol"]), "Company": names_all.get(a["symbol"], ""),
                        "TF": a["tf"], "Type": "AI Buy" if a["kind"] == "AI_BUY" else "Buy",
                        "Price": a["price"], "AI %": percent(a["prob"]),
                    }
                    for a in alerts
                ])
                clicked = table_with_pick(
                    table, "alert_table",
                    column_order=["New", "Time", "Market", "Ticker", "Company", "TF", "Type", "Price", "AI %"],
                    column_config={"Price": st.column_config.NumberColumn("Price", format="%.2f"),
                                   "AI %": st.column_config.NumberColumn("AI %", format="%d%%")},
                    height=520,
                )
                if st.button("Mark all as seen", key="seen_page"):
                    db.mark_alerts_seen()
                    st.rerun()
                if clicked:
                    go_to(clicked)

    def screen_ai():
        items = [(s, companies_all[s]) for s in ordered]
        st.subheader("🛡️ Anti-Overfitting Regularized AI Engine")
        st.caption(
            "Combines Purged Embargo Walk-Forward Validation, Pairwise Collinearity Pruning (|r|>0.92), "
            "L2=5.0 Regularization, Feature Subsampling (70%), and Early Stopping across 30m, Daily, Weekly & Monthly."
        )

        if ai is None:
            st.info("The AI is not trained for this market yet.")
        else:
            st.success(
                f"Active Model Trained: **{ai.get('trained', '?')}** · "
                f"{len(ai.get('models', {}))} TF/Direction models · Horizon: {ai['horizon']} bar(s)"
            )
            st.code("\n".join(ai_lines(db, ai, ai_threshold, int(ss.get("horizon", 5)))), language=None)

        horizon = int(ss.get("horizon", 5))
        if st.button("Train Regularized AI (30m + D + W + M)", type="primary", key="train_btn"):
            bar = st.progress(0.0, text="Preparing training data...")
            try:
                train_market_ai(
                    db, market, items, horizon,
                    progress=lambda fraction, text: bar.progress(fraction, text=text),
                )
                ss["_enable_ai"] = True
                updater.request([market], "evaluate")
                bar.empty()
                st.rerun()
            except Exception as error:
                bar.empty()
                st.error(f"Training error: {error}")

    def screen_data():
        state = updater.public_state()
        st.subheader("Real-Time Updater & Pickle Cache")
        u1, u2, u3 = st.columns([2, 2, 3])
        with u1:
            running_own = bool(state.get("own"))
            want = st.toggle("Auto-update in background", value=running_own, key="auto_update_toggle")
            if want and not running_own:
                db.set_setting("auto_update", True)
                updater.start()
            elif not want and running_own:
                db.set_setting("auto_update", False)
                updater.stop()

        with u2:
            interval = int(st.number_input("Update every (sec)", min_value=30, max_value=3600, step=30, value=updater.interval()))
            if interval != updater.interval():
                db.set_setting("live_interval", interval)

        with u3:
            chosen = st.multiselect("Enabled Markets", MARKETS, default=updater.enabled_markets(), format_func=lambda m: MARKET_LABELS[m])
            if chosen and chosen != updater.enabled_markets():
                db.set_setting("markets", chosen)

        b1, b2, b3, b4 = st.columns(4)
        if b1.button("⟳ Update Live (1d + 30m)", use_container_width=True):
            updater.request([market], "live")
            st.toast("Live update requested")
        if b2.button("Recompute Signals", use_container_width=True):
            updater.request([market], "evaluate")
            st.toast("Recomputing signals")
        if b3.button("Full History Refresh", use_container_width=True):
            updater.request([market], "full")
            st.toast("Full refresh requested")
        if b4.button("Flush Pickle Cache", use_container_width=True):
            PKL.invalidate("prices_1d")
            PKL.invalidate("prices_30m")
            PKL.invalidate("signals")
            st.toast("Pickle cache flushed & rebuilt on next access")

        st.subheader("Database Status")
        rows = []
        for m in MARKETS:
            comp = db.company_list(m)
            info = data_status(db, m, comp)
            last = db.get_setting(f"last_update_{m}")
            rows.append({
                "Market": MARKET_LABELS[m],
                "Companies": info["companies"],
                "With prices": info["with_prices"],
                "Newest bar": info["newest"] or "-",
                "Signals": db.signal_count(m),
                "Last update": age_text(None if not last else time.time() - last),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"SQLite DB: `{DB_FILE}` · {db.price_rows():,} total rows · Pickle Dir: `{PICKLE_DIR}`")

        st.subheader("MetaStock ASCII Export")
        items = [(s, companies_all[s]) for s in ordered]
        parent = st.text_input("Export parent folder", value=DEFAULT_EXPORT_DIR).strip() or DEFAULT_EXPORT_DIR
        folder = os.path.join(parent, f"{MARKET_FOLDERS[market]} {time.strftime('%Y-%m-%d')}")
        if st.button("Save Market History (MetaStock)", type="primary"):
            bar = st.progress(0.0, text="Exporting...")
            info = export_market(
                db, market, items, folder, hide=hide,
                progress=lambda c, t, n: bar.progress(min(1.0, c / max(1, t)), text=f"Saving [{c}/{t}] {n}"),
            )
            bar.empty()
            st.success(f"Saved {info['saved']:,} files in `{info['folder']}`")

    {
        PAGES[0]: screen_dashboard,
        PAGES[1]: screen_chart,
        PAGES[2]: screen_signals,
        PAGES[3]: screen_alerts,
        PAGES[4]: screen_ai,
        PAGES[5]: screen_data,
    }[page]()


# ============================================================
# INTERFACE 2: ENHANCED TKINTER DESKTOP WINDOW
# ============================================================

def run_tkinter_ui():
    import queue
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    try:
        import winsound
    except ImportError:
        winsound = None

    # Modern Slate-Indigo Palette
    NAVY = "#0f172a"
    NAVY_LIGHT = "#1e293b"
    ACCENT = "#2563eb"
    ACCENT_HOVER = "#1d4ed8"
    GOOD = "#059669"
    WARN = "#d97706"
    BAD = "#dc2626"
    SOFT = "#f1f5f9"
    CARD_BG = "#ffffff"
    BORDER = "#cbd5e1"

    class Toast:
        def __init__(self, root, text, color=GOOD, ms=8000, slot=0):
            self.win = tk.Toplevel(root)
            self.win.overrideredirect(True)
            self.win.attributes("-topmost", True)
            frame = tk.Frame(self.win, bg=color, padx=18, pady=12, highlightbackground="#ffffff", highlightthickness=1)
            frame.pack()
            label = tk.Label(
                frame, text=text, bg=color, fg="white",
                font=("Segoe UI", 10, "bold"), justify="left", wraplength=460
            )
            label.pack()
            self.win.update_idletasks()
            w, h = self.win.winfo_width(), self.win.winfo_height()
            x = root.winfo_screenwidth() - w - 24
            y = root.winfo_screenheight() - h - 70 - slot * (h + 10)
            self.win.geometry(f"+{x}+{y}")
            for widget in (self.win, frame, label):
                widget.bind("<Button-1>", lambda e: self.close())
            self.win.after(ms, self.close)

        def close(self):
            try:
                self.win.destroy()
            except tk.TclError:
                pass

    class ChartViewer:
        TABS = ["Dashboard", "Chart", "Signals", "Alerts", "AI", "Data & Export"]

        def ai_for(self, symbol):
            return self.ai_by_market.get(market_of(symbol))

        def current_symbol(self):
            return self.symbol

        def __init__(self, root):
            self.root = root
            self.root.title("Chart Viewer Pro - Live Multi-Timeframe AI Signals")
            self.root.geometry("1620x920")
            self.root.configure(bg=SOFT)
            self.maximize_window()

            self.db = Database(DB_FILE)
            self.updater = Updater(self.db)
            self.q = queue.Queue()

            self.current_market = "Saudi"
            self.symbol = None
            self.companies_all = {}
            self.companies = {}
            self.latest = {}
            self.frame = pd.DataFrame()
            self.last_symbol = {}
            self.ai_by_market = {}
            self.market_ret = {}
            self.ai_ids = {}

            self.view_state = None
            self.hover_artists = None
            self.hover_key = None

            self.stop_event = threading.Event()
            self.task_thread = None

            self.version = self.db.data_version()
            self.toast_id = self.version[1]
            self.toasts = []
            self.export_dir = os.path.join(BASE_DIR, "exports")

            self.setup_style()
            self.build_variables()
            self.build_header()
            self.build_notebook()
            self.build_statusbar()
            self.bind_keys()

            self.root.protocol("WM_DELETE_WINDOW", self.close_application)
            if self.db.get_setting("auto_update", True):
                self.updater.start()

            self.load_market()
            self.root.after(100, self.process_queue)
            self.root.after(1500, self.poll)

        def maximize_window(self):
            try:
                self.root.state("zoomed")
            except tk.TclError:
                try:
                    self.root.attributes("-zoomed", True)
                except tk.TclError:
                    self.root.geometry(f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0")

        def setup_style(self):
            style = ttk.Style()
            try:
                style.theme_use("clam")
            except tk.TclError:
                pass

            base = ("Segoe UI", 10)
            style.configure(".", font=base, background=CARD_BG)
            style.configure("TNotebook", background=SOFT, borderwidth=0)
            style.configure("TNotebook.Tab", padding=(20, 9), font=("Segoe UI", 10, "bold"),
                            background="#e2e8f0", foreground="#334155")
            style.map("TNotebook.Tab",
                      background=[("selected", CARD_BG), ("!selected", "#e2e8f0")],
                      foreground=[("selected", ACCENT)])
            style.configure("Treeview", rowheight=28, font=base, background=CARD_BG,
                            fieldbackground=CARD_BG, borderwidth=0)
            style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"),
                            background="#e2e8f0", foreground="#0f172a", relief="flat", padding=(6, 6))
            style.map("Treeview", background=[("selected", ACCENT)], foreground=[("selected", "white")])
            style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"),
                            background=ACCENT, foreground="white", padding=(16, 7), borderwidth=0)
            style.map("Accent.TButton", background=[("active", ACCENT_HOVER)])
            style.configure("TButton", padding=(10, 6))
            style.configure("Card.TLabelframe", background=CARD_BG, bordercolor=BORDER, relief="solid")
            style.configure("Card.TLabelframe.Label", font=("Segoe UI", 9, "bold"),
                            foreground="#475569", background=CARD_BG)

        def build_variables(self):
            self.market_var = tk.StringVar(value=self.current_market)
            self.tf_var = tk.StringVar(value="Daily")
            self.horizon_var = tk.StringVar(value="5")
            self.conf_var = tk.StringVar(value="40")
            self.ai_on = tk.BooleanVar(value=False)
            self.line_tool = tk.BooleanVar(value=False)
            self.hide_inactive = tk.BooleanVar(value=True)
            self.search_var = tk.StringVar()
            self.status_var = tk.StringVar(value="Ready (Pickle Fast-Cache Active)")
            self.live_var = tk.StringVar(value="")
            self.score_var = tk.StringVar(value="")
            self.hidden_var = tk.StringVar(value="")

            self.sig_search = tk.StringVar()
            self.sig_buy = tk.BooleanVar(value=True)
            self.sig_ai = tk.BooleanVar(value=False)
            self.sig_min = tk.StringVar(value=str(int(self.ai_threshold() * 100)))

            self.card_vars = {name: tk.StringVar(value="0") for name in ("companies", "buy", "ai", "alerts")}

            self.search_var.trace_add("write", lambda *a: self.refill_company_list())
            self.sig_search.trace_add("write", lambda *a: self.fill_signals_tree())

        def ai_threshold(self):
            try:
                return float(self.db.get_setting("ai_threshold", DEFAULT_AI_THRESHOLD))
            except (TypeError, ValueError):
                return DEFAULT_AI_THRESHOLD

        def bind_keys(self):
            self.root.bind("<Alt-Left>", lambda e: self.navigate(-1))
            self.root.bind("<Alt-Right>", lambda e: self.navigate(1))
            self.root.bind("<Alt-Up>", lambda e: self.navigate_market(-1))
            self.root.bind("<Alt-Down>", lambda e: self.navigate_market(1))
            self.root.bind("<Escape>", lambda e: self.stop_line_tool())
            self.root.bind("<F5>", lambda e: self.update_now())
            for i in range(6):
                self.root.bind(f"<Control-Key-{i + 1}>", lambda e, k=i: self.notebook.select(k))

        def build_header(self):
            bar = tk.Frame(self.root, bg=NAVY, height=52)
            bar.pack(fill="x")

            tk.Label(bar, text="📈  Chart Viewer Pro", bg=NAVY, fg="white",
                     font=("Segoe UI", 15, "bold")).pack(side="left", padx=(16, 20), pady=10)

            self.market_widgets = []
            for key in MARKETS:
                button = tk.Radiobutton(
                    bar, text=MARKET_LABELS[key], value=key, variable=self.market_var,
                    indicatoron=False, command=lambda: self.set_market(self.market_var.get()),
                    bg=NAVY_LIGHT, fg="#e2e8f0", selectcolor=ACCENT,
                    activebackground=ACCENT_HOVER, activeforeground="white",
                    relief="flat", bd=0, padx=14, pady=6,
                    font=("Segoe UI", 10, "bold"), cursor="hand2",
                )
                button.pack(side="left", padx=3)
                self.market_widgets.append(button)

            self.bell_btn = tk.Button(
                bar, text="🔔 0", command=lambda: self.notebook.select(3),
                bg=NAVY_LIGHT, fg="white", relief="flat", bd=0, padx=14, pady=6,
                font=("Segoe UI", 10, "bold"), cursor="hand2",
                activebackground=ACCENT, activeforeground="white",
            )
            self.bell_btn.pack(side="right", padx=(4, 16))

            tk.Button(
                bar, text="⟳  Update Live (1d + 30m)", command=self.update_now,
                bg=ACCENT, fg="white", relief="flat", bd=0, padx=14, pady=6,
                font=("Segoe UI", 10, "bold"), cursor="hand2",
                activebackground=ACCENT_HOVER, activeforeground="white",
            ).pack(side="right", padx=6)

            self.live_label = tk.Label(
                bar, textvariable=self.live_var, bg=NAVY, fg="#34d399",
                font=("Segoe UI", 10, "bold")
            )
            self.live_label.pack(side="right", padx=16)

        def build_statusbar(self):
            bar = tk.Frame(self.root, bg="#e2e8f0", height=28)
            bar.pack(fill="x", side="bottom")
            tk.Label(bar, textvariable=self.status_var, anchor="w", bg="#e2e8f0", fg="#1e293b",
                     font=("Segoe UI", 9)).pack(side="left", padx=12, pady=4)
            self.progress = ttk.Progressbar(bar, mode="determinate", length=260)
            self.progress.pack(side="right", padx=12, pady=4)
            self.stop_btn = ttk.Button(bar, text="Stop", command=self.stop_task, state="disabled")
            self.stop_btn.pack(side="right", padx=4, pady=2)

        def status(self, text):
            self.status_var.set(text)

        def build_notebook(self):
            self.notebook = ttk.Notebook(self.root)
            self.notebook.pack(fill="both", expand=True, padx=10, pady=10)
            self.tabs = {}
            for name in self.TABS:
                frame = tk.Frame(self.notebook, bg=CARD_BG)
                self.notebook.add(frame, text=f"  {name}  ")
                self.tabs[name] = frame

            self.build_dashboard(self.tabs["Dashboard"])
            self.build_chart_tab(self.tabs["Chart"])
            self.build_signals_tab(self.tabs["Signals"])
            self.build_alerts_tab(self.tabs["Alerts"])
            self.build_ai_tab(self.tabs["AI"])
            self.build_data_tab(self.tabs["Data & Export"])
            self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)

        def on_tab_changed(self, event=None):
            index = self.notebook.index("current")
            if index == 1:
                self.root.after(50, self.load_chart)
            elif index == 4:
                self.refresh_ai_tab()
            elif index == 5:
                self.refresh_data_status()

        @staticmethod
        def make_tree(parent, columns, widths, height=10, anchors=None):
            wrapper = tk.Frame(parent, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1)
            tree = ttk.Treeview(wrapper, columns=[c for c, _ in columns],
                                show="headings", height=height, selectmode="browse")
            for (col, title), width in zip(columns, widths):
                tree.heading(col, text=title, command=lambda c=col, t=tree: ChartViewer.sort_tree(t, c))
                tree.column(col, width=width, minwidth=30, anchor=(anchors or {}).get(col, "w"))
            scroll = ttk.Scrollbar(wrapper, orient="vertical", command=tree.yview)
            tree.configure(yscrollcommand=scroll.set)
            tree.pack(side="left", fill="both", expand=True)
            scroll.pack(side="right", fill="y")

            tree.tag_configure("buy", foreground=GOOD, font=("Segoe UI", 10, "bold"))
            tree.tag_configure("ai", foreground=ACCENT, font=("Segoe UI", 10, "bold"))
            tree.tag_configure("new", font=("Segoe UI", 10, "bold"))
            tree.tag_configure("up", foreground=GOOD)
            tree.tag_configure("down", foreground=BAD)
            return wrapper, tree

        @staticmethod
        def sort_tree(tree, col):
            rows = [(tree.set(i, col), i) for i in tree.get_children("")]
            def key(item):
                text = item[0].replace("%", "").replace(",", "").replace("+", "").strip()
                try:
                    return (0, float(text))
                except ValueError:
                    return (1, item[0].lower())
            reverse = getattr(tree, "_sort", (None, False))
            reverse = (not reverse[1]) if reverse[0] == col else False
            rows.sort(key=key, reverse=reverse)
            for index, (_, item) in enumerate(rows):
                tree.move(item, "", index)
            tree._sort = (col, reverse)

        def build_dashboard(self, parent):
            cards = tk.Frame(parent, bg=CARD_BG)
            cards.pack(fill="x", padx=14, pady=(14, 8))
            for i, (key, title, color) in enumerate((
                ("companies", "ACTIVE COMPANIES", NAVY),
                ("buy", "BUY SIGNALS (30m/D/W/M)", GOOD),
                ("ai", "AI BUY SIGNALS", ACCENT),
                ("alerts", "UNSEEN ALERTS", BAD),
            )):
                box = ttk.LabelFrame(cards, text=f"  {title}  ", style="Card.TLabelframe")
                box.grid(row=0, column=i, padx=8, sticky="nsew")
                cards.columnconfigure(i, weight=1)
                tk.Label(box, textvariable=self.card_vars[key], bg=CARD_BG, fg=color,
                         font=("Segoe UI", 28, "bold")).pack(padx=24, pady=(4, 10))

            body = tk.PanedWindow(parent, orient="horizontal", bg=CARD_BG, sashwidth=8)
            body.pack(fill="both", expand=True, padx=14, pady=8)

            left = tk.Frame(body, bg=CARD_BG)
            right = tk.Frame(body, bg=CARD_BG)
            body.add(left, stretch="always")
            body.add(right, stretch="always")

            tk.Label(left, text="🤖  AI Buy Signals Now (30m / D / W / M)", bg=CARD_BG, fg=NAVY, anchor="w",
                     font=("Segoe UI", 11, "bold")).pack(fill="x", pady=(0, 4))
            wrap, self.dash_ai = self.make_tree(
                left,
                [("ticker", "Ticker"), ("name", "Company"), ("price", "Price"),
                 ("chg", "Chg %"), ("tf", "TF"), ("ai", "AI %")],
                [75, 220, 80, 75, 85, 65], height=12,
                anchors={"price": "e", "chg": "e", "ai": "e"},
            )
            wrap.pack(fill="both", expand=True)

            tk.Label(right, text="🟢  Rule Buy Signals Now (30m / D / W / M)", bg=CARD_BG, fg=NAVY, anchor="w",
                     font=("Segoe UI", 11, "bold")).pack(fill="x", pady=(0, 4))
            wrap, self.dash_buy = self.make_tree(
                right,
                [("ticker", "Ticker"), ("name", "Company"), ("price", "Price"),
                 ("chg", "Chg %"), ("tf", "TF")],
                [75, 240, 80, 75, 95], height=12,
                anchors={"price": "e", "chg": "e"},
            )
            wrap.pack(fill="both", expand=True)

            for tree in (self.dash_ai, self.dash_buy):
                tree.bind("<Double-1>", lambda e, t=tree: self.open_from_tree(t))

            tk.Label(parent, text="🔔  Latest Alerts (Double-click any row to open Chart)", bg=CARD_BG, fg=NAVY, anchor="w",
                     font=("Segoe UI", 11, "bold")).pack(fill="x", padx=14, pady=(4, 4))
            wrap, self.dash_alerts = self.make_tree(
                parent, [("new", ""), ("time", "Time"), ("text", "Alert")], [35, 130, 920], height=6
            )
            wrap.pack(fill="x", padx=14, pady=(0, 12))
            self.dash_alerts.bind("<Double-1>", lambda e: self.open_from_tree(self.dash_alerts))

        def build_chart_tab(self, parent):
            pane = tk.PanedWindow(parent, orient="horizontal", bg=CARD_BG, sashwidth=6)
            pane.pack(fill="both", expand=True)

            left = tk.Frame(pane, bg=CARD_BG)
            row = tk.Frame(left, bg=CARD_BG)
            row.pack(fill="x", padx=8, pady=(10, 6))
            tk.Label(row, text="🔍", bg=CARD_BG).pack(side="left")
            ttk.Entry(row, textvariable=self.search_var).pack(side="left", fill="x", expand=True, padx=6)
            ttk.Button(row, text="◀", width=3, command=lambda: self.navigate(-1)).pack(side="left")
            ttk.Button(row, text="▶", width=3, command=lambda: self.navigate(1)).pack(side="left", padx=(2, 0))

            wrap, self.ctree = self.make_tree(
                left,
                [("ticker", "Ticker"), ("name", "Company"), ("price", "Price"), ("chg", "Chg %")],
                [65, 155, 75, 65], height=25,
                anchors={"ticker": "center", "price": "e", "chg": "e"},
            )
            wrap.pack(fill="both", expand=True, padx=8)
            self.ctree.bind("<<TreeviewSelect>>", self.on_list_select)

            bottom = tk.Frame(left, bg=CARD_BG)
            bottom.pack(fill="x", padx=8, pady=6)
            ttk.Checkbutton(bottom, text="Hide inactive stocks", variable=self.hide_inactive,
                            command=self.refresh_companies).pack(side="left")
            tk.Label(bottom, textvariable=self.hidden_var, bg=CARD_BG, fg="#64748b").pack(side="left", padx=8)
            pane.add(left, minsize=310, width=380)

            right = tk.Frame(pane, bg=CARD_BG)
            tools = tk.Frame(right, bg=SOFT)
            tools.pack(fill="x")
            tk.Label(tools, text="Timeframe:", bg=SOFT, font=("Segoe UI", 9, "bold")).pack(side="left", padx=(10, 4), pady=7)

            for tf in TIMEFRAMES:
                tk.Radiobutton(
                    tools, text=tf, value=tf, variable=self.tf_var,
                    indicatoron=False, command=self.load_chart, bg="#e2e8f0",
                    selectcolor=ACCENT, fg="#0f172a", activebackground=ACCENT,
                    relief="flat", padx=11, pady=4, cursor="hand2", font=("Segoe UI", 9, "bold")
                ).pack(side="left", padx=2)

            tk.Label(tools, text="Horizon", bg=SOFT).pack(side="left", padx=(14, 2))
            spin = ttk.Spinbox(tools, from_=1, to=60, width=4, textvariable=self.horizon_var, command=self.load_chart)
            spin.pack(side="left")
            spin.bind("<Return>", lambda e: self.load_chart())

            ttk.Checkbutton(tools, text="AI filter", variable=self.ai_on, command=self.load_chart).pack(side="left", padx=(14, 2))
            tk.Label(tools, text="min %", bg=SOFT).pack(side="left")
            conf = ttk.Spinbox(tools, from_=40, to=100, width=4, textvariable=self.conf_var, command=self.load_chart)
            conf.pack(side="left", padx=2)
            conf.bind("<Return>", lambda e: self.load_chart())

            tk.Checkbutton(
                tools, text="✏ Line tool", variable=self.line_tool,
                indicatoron=False, command=self.toggle_line_tool, bg="#e2e8f0",
                selectcolor="#f59e0b", relief="flat", padx=10, pady=4, cursor="hand2",
            ).pack(side="left", padx=(14, 2))
            ttk.Button(tools, text="Undo", command=self.undo_line).pack(side="left", padx=2)
            ttk.Button(tools, text="Clear", command=self.clear_lines).pack(side="left")

            chips = tk.Frame(right, bg=CARD_BG)
            chips.pack(fill="x", padx=8, pady=(8, 2))
            self.chip_labels = {}
            for tf in TIMEFRAMES:
                label = tk.Label(chips, text=f"{tf}: -", bg=SOFT, anchor="w",
                                 font=("Segoe UI", 9, "bold"), padx=10, pady=6,
                                 highlightbackground=BORDER, highlightthickness=1)
                label.pack(side="left", fill="x", expand=True, padx=3)
                self.chip_labels[tf] = label

            self.fig = Figure(figsize=(9, 6), dpi=100, facecolor=CARD_BG)
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.fig, master=right)
            self.toolbar = NavigationToolbar2Tk(self.canvas, right)
            self.toolbar.update()

            self.canvas.mpl_connect("button_press_event", self.on_chart_click)
            self.canvas.mpl_connect("motion_notify_event", self.on_chart_move)
            self.canvas.mpl_connect("axes_leave_event", lambda e: self.clear_hover())

            tk.Label(
                right, textvariable=self.score_var, justify="left", anchor="w",
                font=("Consolas", 9), bg=SOFT, fg="#0f172a", padx=8, pady=6
            ).pack(side="bottom", fill="x", padx=8, pady=4)

            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            pane.add(right, stretch="always")

        def build_signals_tab(self, parent):
            bar = tk.Frame(parent, bg=SOFT)
            bar.pack(fill="x")
            tk.Label(bar, text="🔍", bg=SOFT).pack(side="left", padx=(12, 4), pady=8)
            ttk.Entry(bar, textvariable=self.sig_search, width=26).pack(side="left", padx=4)
            ttk.Checkbutton(bar, text="Buy rule", variable=self.sig_buy, command=self.fill_signals_tree).pack(side="left", padx=10)
            ttk.Checkbutton(bar, text="AI Buy only", variable=self.sig_ai, command=self.fill_signals_tree).pack(side="left", padx=4)
            tk.Label(bar, text="min AI %", bg=SOFT).pack(side="left", padx=(12, 2))
            spin = ttk.Spinbox(bar, from_=0, to=100, width=4, textvariable=self.sig_min, command=self.fill_signals_tree)
            spin.pack(side="left")
            spin.bind("<Return>", lambda e: self.fill_signals_tree())
            self.sig_count = tk.StringVar(value="")
            tk.Label(bar, textvariable=self.sig_count, bg=SOFT, fg="#475569").pack(side="right", padx=12)

            wrap, self.sig_tree = self.make_tree(
                parent,
                [("ticker", "Ticker"), ("name", "Company"), ("price", "Price"), ("chg", "Chg %"),
                 ("b30", "Buy 30m"), ("bd", "Buy D"), ("bw", "Buy W"), ("bm", "Buy M"),
                 ("a30", "AI 30m"), ("ad", "AI D"), ("aw", "AI W"), ("am", "AI M")],
                [80, 290, 85, 75, 65, 60, 60, 60, 65, 60, 60, 60], height=25,
                anchors={"price": "e", "chg": "e", "b30": "center", "bd": "center", "bw": "center",
                         "bm": "center", "a30": "e", "ad": "e", "aw": "e", "am": "e"},
            )
            wrap.pack(fill="both", expand=True, padx=10, pady=10)
            self.sig_tree.bind("<Double-1>", lambda e: self.open_from_tree(self.sig_tree))

        def build_alerts_tab(self, parent):
            pane = tk.PanedWindow(parent, orient="horizontal", bg=CARD_BG, sashwidth=6)
            pane.pack(fill="both", expand=True)

            left = tk.Frame(pane, bg=CARD_BG)
            bar = tk.Frame(left, bg=SOFT)
            bar.pack(fill="x")
            ttk.Button(bar, text="Mark all as seen", command=self.mark_all_seen).pack(side="left", padx=8, pady=6)
            self.alert_scope = tk.StringVar(value="This market")
            for text in ("This market", "All markets"):
                ttk.Radiobutton(bar, text=text, value=text, variable=self.alert_scope, command=self.refresh_alerts).pack(side="left", padx=6)

            wrap, self.alert_tree = self.make_tree(
                left,
                [("new", ""), ("time", "Time"), ("market", "Market"), ("ticker", "Ticker"),
                 ("name", "Company"), ("tf", "TF"), ("kind", "Type"), ("price", "Price"), ("ai", "AI %")],
                [26, 120, 120, 70, 230, 70, 70, 80, 60], height=25,
                anchors={"new": "center", "price": "e", "ai": "e"},
            )
            wrap.pack(fill="both", expand=True, padx=8, pady=8)
            self.alert_tree.bind("<Double-1>", lambda e: self.open_from_tree(self.alert_tree))
            pane.add(left, stretch="always")

            right = tk.Frame(pane, bg=CARD_BG)
            box = ttk.LabelFrame(right, text="Alert Settings")
            box.pack(fill="x", padx=12, pady=12)
            tk.Label(box, text="AI Buy min confidence (%)").grid(row=0, column=0, sticky="w", padx=8, pady=6)
            self.threshold_var = tk.StringVar(value=str(int(self.ai_threshold() * 100)))
            spin = ttk.Spinbox(box, from_=40, to=100, width=5, textvariable=self.threshold_var, command=self.save_threshold)
            spin.grid(row=0, column=1, padx=8)
            spin.bind("<Return>", lambda e: self.save_threshold())

            self.sound_var = tk.BooleanVar(value=bool(self.db.get_setting("sound", True)))
            ttk.Checkbutton(box, text="Sound & pop-up on new alert", variable=self.sound_var,
                            command=lambda: self.db.set_setting("sound", self.sound_var.get())).grid(row=1, column=0, columnspan=2, sticky="w", padx=8, pady=6)

            tg = ttk.LabelFrame(right, text="Telegram Push Notifications")
            tg.pack(fill="x", padx=12, pady=6)
            self.tg_token = tk.StringVar(value=self.db.get_setting("telegram_token", ""))
            self.tg_chat = tk.StringVar(value=self.db.get_setting("telegram_chat", ""))
            tk.Label(tg, text="Bot token").grid(row=0, column=0, sticky="w", padx=8, pady=4)
            ttk.Entry(tg, textvariable=self.tg_token, show="•", width=34).grid(row=0, column=1, padx=8)
            tk.Label(tg, text="Chat id").grid(row=1, column=0, sticky="w", padx=8, pady=4)
            ttk.Entry(tg, textvariable=self.tg_chat, width=34).grid(row=1, column=1, padx=8)
            buttons = tk.Frame(tg)
            buttons.grid(row=2, column=0, columnspan=2, pady=8)
            ttk.Button(buttons, text="Save", command=self.save_telegram).pack(side="left", padx=4)
            ttk.Button(buttons, text="Send test", command=self.test_telegram).pack(side="left")
            pane.add(right, minsize=360, width=400)

        def build_ai_tab(self, parent):
            top = tk.Frame(parent, bg=SOFT)
            top.pack(fill="x")
            self.train_btn = ttk.Button(top, text="Train Regularized AI (30m + D + W + M)", style="Accent.TButton", command=self.start_training)
            self.train_btn.pack(side="left", padx=12, pady=10)
            self.ai_status = tk.StringVar(value="")
            tk.Label(top, textvariable=self.ai_status, bg=SOFT, fg="#1e293b", font=("Segoe UI", 10, "bold")).pack(side="left", padx=10)

            self.ai_text = tk.Text(parent, font=("Consolas", 10), wrap="none", bg=CARD_BG, relief="flat", padx=12, pady=12)
            self.ai_text.pack(fill="both", expand=True, padx=10, pady=10)

        def build_data_tab(self, parent):
            box = ttk.LabelFrame(parent, text="Real-time Updater & Pickle Cache")
            box.pack(fill="x", padx=12, pady=10)
            self.auto_var = tk.BooleanVar(value=bool(self.db.get_setting("auto_update", True)))
            ttk.Checkbutton(box, text="Auto-update in background", variable=self.auto_var, command=self.toggle_auto).grid(row=0, column=0, padx=10, pady=8, sticky="w")
            tk.Label(box, text="every (sec)").grid(row=0, column=1, padx=(20, 2))
            self.interval_var = tk.StringVar(value=str(self.updater.interval()))
            spin = ttk.Spinbox(box, from_=30, to=3600, increment=30, width=6, textvariable=self.interval_var, command=self.save_interval)
            spin.grid(row=0, column=2)
            spin.bind("<Return>", lambda e: self.save_interval())

            tk.Label(box, text="Markets:").grid(row=0, column=3, padx=(24, 4))
            self.enabled_vars = {}
            enabled = self.updater.enabled_markets()
            for i, key in enumerate(MARKETS):
                var = tk.BooleanVar(value=key in enabled)
                self.enabled_vars[key] = var
                ttk.Checkbutton(box, text=MARKET_LABELS[key], variable=var, command=self.save_markets).grid(row=0, column=4 + i, padx=4)

            buttons = tk.Frame(box)
            buttons.grid(row=1, column=0, columnspan=9, sticky="w", padx=8, pady=(0, 8))
            ttk.Button(buttons, text="⟳ Update Live (1d + 30m)", command=self.update_now).pack(side="left", padx=4)
            ttk.Button(buttons, text="Recompute Signals", command=lambda: self.request_update("evaluate")).pack(side="left", padx=4)
            ttk.Button(buttons, text="Full Refresh (Lists + History)", command=lambda: self.request_update("full")).pack(side="left", padx=4)
            ttk.Button(buttons, text="Flush Pickle Cache", command=self.flush_pickle).pack(side="left", padx=4)

            us = ttk.LabelFrame(parent, text="US Market Indices")
            us.pack(fill="x", padx=12, pady=4)
            self.us_vars = {}
            chosen = self.db.selected_us_indices()
            for label in US_INDEX_LABELS:
                var = tk.BooleanVar(value=label in chosen)
                self.us_vars[label] = var
                ttk.Checkbutton(us, text=label, variable=var, command=self.save_us_indices).pack(side="left", padx=10, pady=6)

            status = ttk.LabelFrame(parent, text="Database Status")
            status.pack(fill="x", padx=12, pady=6)
            wrap, self.data_tree = self.make_tree(
                status,
                [("market", "Market"), ("companies", "Companies"), ("prices", "With prices"),
                 ("newest", "Newest bar"), ("signals", "Signals"), ("update", "Last update")],
                [180, 90, 100, 110, 80, 160], height=4,
                anchors={"companies": "e", "prices": "e", "signals": "e"},
            )
            wrap.pack(fill="x", padx=8, pady=6)

            export = ttk.LabelFrame(parent, text="MetaStock ASCII Export")
            export.pack(fill="x", padx=12, pady=6)
            row = tk.Frame(export)
            row.pack(fill="x", padx=10, pady=8)
            self.export_var = tk.StringVar(value=self.export_dir)
            ttk.Entry(row, textvariable=self.export_var).pack(side="left", fill="x", expand=True)
            ttk.Button(row, text="Browse...", command=self.browse_export).pack(side="left", padx=4)
            self.export_btn = ttk.Button(row, text="Save Market History", style="Accent.TButton", command=self.start_export)
            self.export_btn.pack(side="left", padx=4)

        def flush_pickle(self):
            PKL.invalidate("prices_1d")
            PKL.invalidate("prices_30m")
            PKL.invalidate("signals")
            self.status("Pickle binary cache cleared")

        def set_market(self, market):
            if market == self.current_market or self.task_running():
                self.market_var.set(self.current_market)
                return
            self.last_symbol[self.current_market] = self.symbol
            self.current_market = market
            self.market_var.set(market)
            self.symbol = None
            self.search_var.set("")
            self.load_market()

        def navigate_market(self, step):
            index = MARKETS.index(self.current_market)
            self.set_market(MARKETS[(index + step) % len(MARKETS)])

        def load_market(self):
            market = self.current_market
            self.companies_all = self.db.company_list(market)
            self.market_ret[market] = self.db.load_market(market)
            self.load_ai_state()
            self.refresh_companies()
            self.refresh_signals_views()
            self.refresh_alerts()

            order = self.sorted_symbols()
            last = self.last_symbol.get(market)
            target = last if last in self.companies else (order[0] if order else None)
            if target:
                self.set_company(target)
            else:
                self.symbol = None
                self.load_chart()
            self.refresh_data_status()

        def load_ai_state(self):
            market = self.current_market
            model_id = self.db.latest_model_id(market)
            if model_id is None:
                self.ai_by_market.pop(market, None)
                self.ai_ids.pop(market, None)
            elif self.ai_ids.get(market) != model_id:
                bundle = self.db.load_latest_model(market)
                if bundle:
                    self.ai_by_market[market] = bundle
                    self.ai_ids[market] = model_id

        def refresh_companies(self):
            market = self.current_market
            visible, hidden = visible_companies(self.db, market, self.companies_all, self.hide_inactive.get(), self.symbol)
            self.companies = visible
            self.latest = self.db.latest_prices()
            self.hidden_var.set(f"{hidden} inactive hidden" if hidden else "")
            self.refill_company_list()

        def sorted_symbols(self):
            term = self.search_var.get().strip().lower()
            symbols = [s for s, name in self.companies.items() if not term or term in s.lower() or term in name.lower()]
            symbols.sort(key=lambda s: (not s.startswith("^"), s))
            return symbols

        def price_cells(self, symbol):
            info = self.latest.get(symbol)
            if not info or info[1] is None:
                return "-", "", ""
            price = f"{info[1]:,.2f}"
            if info[2]:
                change = (info[1] / info[2] - 1) * 100
                return price, f"{change:+.2f}%", "up" if change >= 0 else "down"
            return price, "", ""

        def refill_company_list(self):
            self.ctree.delete(*self.ctree.get_children())
            for symbol in self.sorted_symbols():
                price, change, tag = self.price_cells(symbol)
                self.ctree.insert(
                    "", "end", iid=symbol,
                    values=(short_symbol(symbol), self.companies.get(symbol, ""), price, change),
                    tags=(tag,) if tag else (),
                )
            if self.symbol and self.ctree.exists(self.symbol):
                self.ctree.selection_set(self.symbol)
                self.ctree.see(self.symbol)

        def on_list_select(self, event=None):
            selected = self.ctree.selection()
            if selected and selected[0] != self.symbol:
                self.set_company(selected[0])

        def set_company(self, symbol):
            if not symbol:
                return
            self.symbol = symbol
            self.last_symbol[market_of(symbol)] = symbol
            if self.ctree.exists(symbol):
                self.ctree.selection_set(symbol)
                self.ctree.see(symbol)
            self.load_chart()

        def navigate(self, step):
            items = self.ctree.get_children()
            if not items:
                return
            try:
                index = items.index(self.symbol)
            except ValueError:
                index = -1 if step > 0 else len(items)
            self.set_company(items[(index + step) % len(items)])

        def open_from_tree(self, tree):
            selected = tree.selection()
            if not selected:
                return
            symbol = selected[0].split("|")[0]
            market = market_of(symbol)
            if market != self.current_market:
                self.set_market(market)
            if symbol in self.companies_all:
                self.symbol = symbol
                self.refresh_companies()
                self.set_company(symbol)
                self.notebook.select(1)

        def load_chart(self):
            symbol = self.symbol
            if not symbol:
                return
            tf = self.tf_var.get()
            df = self.db.load_prices_for_tf(symbol, tf)
            self.update_chips()

            if df.empty and tf == "30m":
                df = fetch_history_30m(symbol)
                if not df.empty:
                    self.db.save_prices_30m(symbol, df)

            if df.empty:
                self.ax.clear()
                self.view_state = None
                self.hover_artists = None
                self.ax.text(0.5, 0.5, f"No {tf} prices in database yet.", ha="center", va="center", transform=self.ax.transAxes, fontsize=13)
                self.canvas.draw_idle()
                self.score_var.set("")
                return

            self.draw_chart(symbol, tf, df)

        def redraw_chart(self):
            self.load_chart()

        def show_scores(self, symbol, tf, ai):
            horizon = self.get_horizon()
            df_d = self.db.load_prices(symbol)
            df_30 = self.db.load_prices_30m(symbol)
            lines = score_lines(df_d, tf, horizon, df_30m=df_30)
            if ai:
                lines += [""] + ai_lines(self.db, ai, self.get_conf() / 100.0, horizon)
            self.score_var.set("\n".join(lines))

        def update_chips(self):
            symbol = self.symbol
            rows = {r[1]: r for r in self.db.load_signals(self.current_market) if r[0] == symbol} if symbol else {}
            threshold = self.ai_threshold()
            for tf, label in self.chip_labels.items():
                row = rows.get(tf)
                if row is None:
                    label.config(text=f"{tf}: no data", fg="#64748b", bg=SOFT)
                    continue
                _, _, bar, price, change, buy, sell, buy_p, sell_p, _ = row
                parts = [f"{price:,.2f}"]
                fg, bg = "#475569", SOFT
                if buy:
                    parts.append("BUY")
                    fg, bg = GOOD, "#d1fae5"
                    if buy_p is not None:
                        parts.append(f"AI {buy_p * 100:.0f}%")
                        if buy_p >= threshold:
                            fg, bg = "#1e40af", "#dbeafe"
                elif sell:
                    parts.append("SELL rule")
                else:
                    parts.append("no signal")
                label.config(text=f"{tf} · {bar}: " + " · ".join(parts), fg=fg, bg=bg)

        def draw_chart(self, symbol, tf, df):
            if symbol != self.current_symbol() or tf != self.tf_var.get():
                return

            ax = self.ax
            ax.clear()
            self.hover_artists = None
            self.hover_key = None
            self.view_state = None

            data = resample_ohlc(df, tf)
            if len(data) < 3:
                ax.text(0.5, 0.5, "Not enough data", ha="center", transform=ax.transAxes)
                self.canvas.draw_idle()
                return

            full = data.assign(stop=stop_signal(data), exit=exit_signal(data))
            full["buy_p"] = np.nan
            full["sell_p"] = np.nan

            ai = self.ai_for(symbol)
            market_ret = self.market_ret.get(market_of(symbol))
            use_ai = self.ai_on.get() and ai is not None

            if use_ai:
                for col, flag, direction in (("buy_p", "stop", +1), ("sell_p", "exit", -1)):
                    probabilities = ai_probs(ai, full, full[flag], tf, direction, market_ret)
                    if probabilities is not None:
                        full[col] = probabilities

            self.show_scores(symbol, tf, ai)
            data = full.tail(CANDLES)
            n = len(data)
            opens, highs, lows, closes = data["Open"].values, data["High"].values, data["Low"].values, data["Close"].values
            stops, exits = data["stop"].values, data["exit"].values
            buy_p, sell_p = data["buy_p"].values, data["sell_p"].values

            y_min, y_max = lows.min(), highs.max()
            price_range = max(y_max - y_min, abs(y_max) * 0.01, 1.0)
            min_body = price_range * 0.002

            # Crisp Emerald & Crimson Candlesticks
            for i in range(n):
                o, h, l, c = opens[i], highs[i], lows[i], closes[i]
                up = c >= o
                col = "#10b981" if up else "#ef4444"
                ax.vlines(i, l, h, color=col, linewidth=1.1, zorder=2)
                ax.add_patch(Rectangle(
                    (i - 0.32, min(o, c)), 0.64, max(abs(c - o), min_body),
                    facecolor=col, edgecolor=col, linewidth=0.8, zorder=3
                ))

            threshold = self.get_conf() / 100.0
            buy_all = [i for i in range(n) if stops[i]]
            sell_all = [i for i in range(n) if exits[i]]

            if use_ai:
                buy_idx = [i for i in buy_all if not np.isfinite(buy_p[i]) or buy_p[i] >= threshold]
                sell_idx = [i for i in sell_all if not np.isfinite(sell_p[i]) or sell_p[i] >= threshold]
            else:
                buy_idx, sell_idx = buy_all, sell_all

            dropped_buy = [i for i in buy_all if i not in set(buy_idx)]
            dropped_sell = [i for i in sell_all if i not in set(sell_idx)]

            if buy_idx:
                ax.scatter(buy_idx, [lows[i] - price_range * 0.035 for i in buy_idx], marker="^", color="#059669", s=75, zorder=4, label="Buy")
            if sell_idx:
                ax.scatter(sell_idx, [highs[i] + price_range * 0.035 for i in sell_idx], marker="v", color="#2563eb", s=75, zorder=4, label="Sell")
            if dropped_buy:
                ax.scatter(dropped_buy, [lows[i] - price_range * 0.035 for i in dropped_buy], marker="^", color="#e2e8f0", edgecolors="#64748b", s=35, zorder=4, label="Buy rejected")
            if dropped_sell:
                ax.scatter(dropped_sell, [highs[i] + price_range * 0.035 for i in dropped_sell], marker="v", color="#e2e8f0", edgecolors="#64748b", s=35, zorder=4, label="Sell rejected")

            if use_ai:
                for i in buy_idx:
                    if np.isfinite(buy_p[i]):
                        ax.text(i, lows[i] - price_range * 0.06, f"{buy_p[i] * 100:.0f}%", fontsize=7.5, fontweight="bold", color="#059669", ha="center", va="top")
                for i in sell_idx:
                    if np.isfinite(sell_p[i]):
                        ax.text(i, highs[i] + price_range * 0.06, f"{sell_p[i] * 100:.0f}%", fontsize=7.5, fontweight="bold", color="#2563eb", ha="center", va="bottom")

            offset = len(full) - n
            shown = []
            for line_id, bar_date, kind in self.db.load_lines(symbol, tf):
                stamp = pd.Timestamp(bar_date)
                if stamp not in full.index:
                    continue
                price = float(full.at[stamp, "High" if kind == "high" else "Low"])
                pos = full.index.get_loc(stamp) - offset
                shown.append({"id": line_id, "kind": kind, "price": price, "pos": pos, "start": max(pos, 0)})

            right = n + 7 if shown else n
            for ln in shown:
                ax.hlines(ln["price"], ln["start"], right, colors=LINE_COLOR, linewidth=1.5, zorder=3.5)
                if ln["pos"] >= 0:
                    ax.scatter([ln["pos"]], [ln["price"]], s=20, color=LINE_COLOR, zorder=5)
                ax.text(
                    right - 0.2, ln["price"], f"{ln['price']:,.2f}", ha="right", va="bottom",
                    fontsize=8, color="#92400e", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#fef3c7", ec=LINE_COLOR, lw=0.8)
                )

            self.view_state = {
                "symbol": symbol, "tf": tf, "index": data.index,
                "highs": highs, "lows": lows, "n": n, "right": right, "lines": shown,
            }

            if buy_idx or sell_idx or dropped_buy or dropped_sell:
                ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
            ax.set_xlim(-1, right)
            ax.set_ylim(y_min - price_range * 0.13, y_max + price_range * 0.13)
            step = max(1, n // 10)
            ticks = list(range(0, n, step))

            if tf == "Monthly":
                date_format = "%Y-%m"
            elif tf == "30m":
                date_format = "%m-%d %H:%M"
            else:
                date_format = "%Y-%m-%d"

            ax.set_xticks(ticks)
            ax.set_xticklabels([data.index[i].strftime(date_format) for i in ticks], rotation=28, ha="right", fontsize=8.5)
            ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
            ax.set_facecolor("#ffffff")
            name = self.companies.get(symbol, "")
            ax.set_title(f"{short_symbol(symbol)} — {fix_arabic(name)} ({tf}, last {n} candles)", fontweight="bold", fontsize=11)
            self.fig.tight_layout()
            self.canvas.draw_idle()

        def tool_active(self):
            return bool(self.line_tool.get() and not self.toolbar.mode)

        def toggle_line_tool(self):
            on = self.line_tool.get()
            self.canvas.get_tk_widget().config(cursor="crosshair" if on else "")
            if not on:
                self.clear_hover()

        def stop_line_tool(self):
            if self.line_tool.get():
                self.line_tool.set(False)
                self.toggle_line_tool()

        def clear_hover(self):
            if not self.hover_artists:
                return
            for artist in self.hover_artists:
                try:
                    artist.remove()
                except Exception:
                    pass
            self.hover_artists = None
            self.hover_key = None
            self.canvas.draw_idle()

        def snap_point(self, event):
            vs = self.view_state
            if not vs or event.inaxes is not self.ax or event.xdata is None:
                return None
            centre = int(round(event.xdata))
            best = None
            for i in range(centre - 2, centre + 3):
                if not 0 <= i < vs["n"]:
                    continue
                for kind, price in (("high", vs["highs"][i]), ("low", vs["lows"][i])):
                    px, py = self.ax.transData.transform((i, price))
                    distance = math.hypot(px - event.x, py - event.y)
                    if best is None or distance < best["d"]:
                        best = {"d": distance, "i": i, "kind": kind, "price": float(price)}
            return None if (best is None or best["d"] > SNAP_PIXELS) else best

        def on_chart_move(self, event):
            if not self.tool_active() or event.inaxes is not self.ax:
                self.clear_hover()
                return
            snap = self.snap_point(event)
            if snap is None:
                self.clear_hover()
                return
            key = (snap["i"], snap["kind"])
            if key == self.hover_key:
                return
            i, price, right = snap["i"], snap["price"], self.view_state["right"]
            if self.hover_artists is None:
                dot, = self.ax.plot([i], [price], marker="o", markersize=10, markerfacecolor="none", markeredgecolor=LINE_COLOR, markeredgewidth=2, linestyle="none", zorder=7)
                guide, = self.ax.plot([i, right], [price, price], linestyle="--", color=LINE_COLOR, linewidth=1.2, alpha=0.8, zorder=6)
                self.hover_artists = (dot, guide)
            else:
                dot, guide = self.hover_artists
                dot.set_data([i], [price])
                guide.set_data([i, right], [price, price])
            self.hover_key = key
            self.canvas.draw_idle()

        def on_chart_click(self, event):
            if not self.tool_active() or event.inaxes is not self.ax or not self.view_state:
                return
            vs = self.view_state
            if event.button == 1:
                snap = self.snap_point(event)
                if snap is not None:
                    fmt = "%Y-%m-%d %H:%M" if vs["tf"] == "30m" else "%Y-%m-%d"
                    self.db.add_line(vs["symbol"], vs["tf"], vs["index"][snap["i"]].strftime(fmt), snap["kind"])
                    self.redraw_chart()
            elif event.button == 3:
                best = None
                for ln in vs["lines"]:
                    py = self.ax.transData.transform((0, ln["price"]))[1]
                    distance = abs(py - event.y)
                    if distance <= 8 and event.xdata is not None and event.xdata >= ln["start"] - 0.5 and (best is None or distance < best[0]):
                        best = (distance, ln["id"])
                if best:
                    self.db.delete_line(best[1])
                    self.redraw_chart()

        def undo_line(self):
            if self.view_state:
                self.db.delete_last_line(self.view_state["symbol"], self.view_state["tf"])
                self.redraw_chart()

        def clear_lines(self):
            vs = self.view_state
            if vs and messagebox.askyesno("Clear lines", f"Delete all lines of {short_symbol(vs['symbol'])} ({vs['tf']})?"):
                self.db.clear_lines(vs["symbol"], vs["tf"])
                self.redraw_chart()

        def get_conf(self):
            try:
                return max(40, min(100, int(self.conf_var.get())))
            except (ValueError, AttributeError):
                return 50

        def get_horizon(self):
            try:
                return max(1, min(60, int(self.horizon_var.get())))
            except (ValueError, AttributeError):
                return 5

        def refresh_signals_views(self):
            self.frame = signals_table(self.db, self.current_market, self.companies)
            threshold = self.ai_threshold()
            frame = self.frame
            buy_cols = ["Buy 30m", "Buy D", "Buy W", "Buy M"]
            ai_cols = ["AI 30m", "AI D", "AI W", "AI M"]

            if frame.empty:
                best = pd.Series(dtype=float)
                buy_rows, ai_rows = frame, frame
            else:
                best = frame[ai_cols].astype(float).max(axis=1)
                buy_rows = frame[frame[buy_cols].any(axis=1)]
                ai_rows = frame[best >= threshold]

            self.card_vars["companies"].set(f"{len(self.companies):,}")
            self.card_vars["buy"].set(f"{len(buy_rows):,}")
            self.card_vars["ai"].set(f"{len(ai_rows):,}")

            self.dash_ai.delete(*self.dash_ai.get_children())
            self.dash_buy.delete(*self.dash_buy.get_children())

            if not ai_rows.empty:
                ranked = ai_rows.assign(_best=best[ai_rows.index]).sort_values("_best", ascending=False)
                for _, r in ranked.iterrows():
                    tfs = ", ".join(tf for tf, c in (("30m", "AI 30m"), ("D", "AI D"), ("W", "AI W"), ("M", "AI M")) if pd.notna(r[c]) and r[c] >= threshold)
                    self.dash_ai.insert(
                        "", "end", iid=r["Symbol"],
                        values=(r["Ticker"], r["Company"], self.fmt(r["Price"]), self.fmt(r["Chg %"], "+.2f", "%"), tfs, f"{r['_best'] * 100:.0f}%"),
                        tags=("ai",),
                    )

            for _, r in buy_rows.iterrows():
                tfs = ", ".join(tf for tf, c in (("30m", "Buy 30m"), ("D", "Buy D"), ("W", "Buy W"), ("M", "Buy M")) if r[c])
                self.dash_buy.insert(
                    "", "end", iid=r["Symbol"],
                    values=(r["Ticker"], r["Company"], self.fmt(r["Price"]), self.fmt(r["Chg %"], "+.2f", "%"), tfs),
                    tags=("buy",),
                )
            self.fill_signals_tree()

        @staticmethod
        def fmt(value, spec=",.2f", suffix=""):
            if value is None or (isinstance(value, float) and math.isnan(value)):
                return ""
            return f"{value:{spec}}{suffix}"

        def fill_signals_tree(self):
            if not hasattr(self, "sig_tree"):
                return
            self.sig_tree.delete(*self.sig_tree.get_children())
            frame = self.frame
            if frame is None or frame.empty:
                self.sig_count.set("no signals in database yet")
                return

            term = self.sig_search.get().strip().lower()
            try:
                minimum = float(self.sig_min.get()) / 100.0
            except ValueError:
                minimum = 0.0

            shown = 0
            for _, r in frame.iterrows():
                if term and term not in r["Company"].lower() and term not in r["Ticker"].lower():
                    continue
                best = max([r[c] for c in ("AI 30m", "AI D", "AI W", "AI M") if pd.notna(r[c])] or [-1])
                any_buy = bool(r["Buy 30m"] or r["Buy D"] or r["Buy W"] or r["Buy M"])

                if self.sig_ai.get():
                    if best < minimum:
                        continue
                elif self.sig_buy.get() and not any_buy:
                    continue

                shown += 1
                tags = ("ai",) if best >= self.ai_threshold() else (("buy",) if any_buy else ())
                tick = lambda f: "✔" if f else ""
                pct = lambda v: "" if pd.isna(v) else f"{v * 100:.0f}%"

                self.sig_tree.insert(
                    "", "end", iid=r["Symbol"],
                    values=(r["Ticker"], r["Company"], self.fmt(r["Price"]), self.fmt(r["Chg %"], "+.2f", "%"),
                            tick(r["Buy 30m"]), tick(r["Buy D"]), tick(r["Buy W"]), tick(r["Buy M"]),
                            pct(r["AI 30m"]), pct(r["AI D"]), pct(r["AI W"]), pct(r["AI M"])),
                    tags=tags,
                )
            self.sig_count.set(f"{shown:,} of {len(frame):,} companies · double-click to open")

        def refresh_alerts(self):
            market = self.current_market if self.alert_scope.get() == "This market" else None
            names = self.db.load_companies()
            self.alert_tree.delete(*self.alert_tree.get_children())
            for a in self.db.recent_alerts(400, market):
                ai = "" if a["prob"] is None else f"{a['prob'] * 100:.0f}%"
                self.alert_tree.insert(
                    "", "end", iid=a["symbol"] + "|" + str(a["id"]),
                    values=("●" if not a["seen"] else "", a["ts"][5:16], MARKET_LABELS.get(a["market"], a["market"]),
                            short_symbol(a["symbol"]), names.get(a["symbol"], ""),
                            a["tf"], "AI Buy" if a["kind"] == "AI_BUY" else "Buy", self.fmt(a["price"]), ai),
                    tags=("ai",) if a["kind"] == "AI_BUY" else (("new",) if not a["seen"] else ()),
                )

            self.dash_alerts.delete(*self.dash_alerts.get_children())
            for a in self.db.recent_alerts(8, self.current_market):
                self.dash_alerts.insert(
                    "", "end", iid=a["symbol"] + "|" + str(a["id"]),
                    values=("●" if not a["seen"] else "", a["ts"][5:16], alert_text(a, names)),
                    tags=("ai",) if a["kind"] == "AI_BUY" else (),
                )

            unseen = self.db.unseen_count()
            self.card_vars["alerts"].set(str(self.db.unseen_count(self.current_market)))
            self.bell_btn.config(text=f"🔔 {unseen}", bg=BAD if unseen else NAVY_LIGHT)

        def mark_all_seen(self):
            self.db.mark_alerts_seen()
            self.refresh_alerts()

        def save_threshold(self):
            try:
                value = max(40, min(100, int(float(self.threshold_var.get())))) / 100.0
            except ValueError:
                return
            self.db.set_setting("ai_threshold", value)
            self.sig_min.set(str(int(value * 100)))
            self.updater.request([self.current_market], "evaluate")

        def save_telegram(self):
            self.db.set_setting("telegram_token", self.tg_token.get().strip())
            self.db.set_setting("telegram_chat", self.tg_chat.get().strip())
            self.status("Telegram settings saved")

        def test_telegram(self):
            self.save_telegram()
            def work():
                ok = send_telegram(self.db, "✅ Chart Viewer Pro: test alert")
                self.q.put(lambda: messagebox.showinfo("Telegram", "Message sent." if ok else "Failed to send."))
            threading.Thread(target=work, daemon=True).start()

        def show_new_alerts(self):
            alerts = self.db.alerts_after(self.toast_id)
            if not alerts:
                return
            self.toast_id = max(a["id"] for a in alerts)
            if not self.db.get_setting("sound", True):
                return
            names = self.db.load_companies()
            self.toasts = [t for t in self.toasts if t.win.winfo_exists()]
            for alert in alerts[-4:]:
                ai = alert["kind"] == "AI_BUY"
                self.toasts.append(Toast(self.root, alert_text(alert, names), color=ACCENT if ai else GOOD, slot=len(self.toasts)))
            try:
                if winsound is not None:
                    winsound.Beep(988, 180)
                    winsound.Beep(1319, 220)
                else:
                    self.root.bell()
            except Exception:
                self.root.bell()

        def poll(self):
            try:
                version = self.db.data_version()
                if version != self.version:
                    self.version = version
                    self.on_data_changed()
                self.update_live_status()
            except Exception:
                traceback.print_exc()
            self.root.after(2000, self.poll)

        def on_data_changed(self):
            market = self.current_market
            self.market_ret[market] = self.db.load_market(market)
            self.load_ai_state()
            self.refresh_companies()
            self.refresh_signals_views()
            self.refresh_alerts()
            self.show_new_alerts()
            if self.notebook.index("current") == 1:
                self.load_chart()
            else:
                self.update_chips()
            if self.notebook.index("current") == 5:
                self.refresh_data_status()
            self.status("Database & Pickle cache synchronized")

        @staticmethod
        def age_text(seconds):
            if seconds is None:
                return "never"
            if seconds < 90:
                return "just now"
            if seconds < 5400:
                return f"{seconds / 60:.0f} min ago"
            if seconds < 172800:
                return f"{seconds / 3600:.0f} h ago"
            return f"{seconds / 86400:.0f} days ago"

        def update_live_status(self):
            market = self.current_market
            state = self.updater.public_state()
            last = self.db.get_setting(f"last_update_{market}")
            age = None if not last else time.time() - last
            open_now = market_is_open(market)

            if state.get("busy") and state.get("running"):
                text, color = f"⟳ UPDATING  {state.get('message', '')}", "#93c5fd"
                self.progress["value"] = 100 * float(state.get("progress") or 0)
            elif state.get("running") and (age is not None and (age < 3 * state.get("interval", 300) or not open_now)):
                text = f"● LIVE (30m+1d) · {self.age_text(age)} · {'Open' if open_now else 'Closed'}"
                color = "#34d399"
                if not self.task_running():
                    self.progress["value"] = 0
            elif state.get("running"):
                text, color = "● waiting for data", "#fcd34d"
            else:
                text, color = "● updater off", "#fca5a5"
            self.live_var.set(text)
            self.live_label.config(fg=color)

        def request_update(self, mode):
            if not self.updater.public_state().get("running"):
                self.db.set_setting("auto_update", True)
                self.auto_var.set(True)
                self.updater.start()
            self.updater.request([self.current_market], mode)

        def update_now(self):
            self.request_update("live")

        def toggle_auto(self):
            want = self.auto_var.get()
            self.db.set_setting("auto_update", want)
            if want:
                self.updater.start()
            else:
                self.updater.stop()

        def save_interval(self):
            try:
                value = max(30, min(3600, int(float(self.interval_var.get()))))
            except ValueError:
                return
            self.db.set_setting("live_interval", value)

        def save_markets(self):
            chosen = [k for k, v in self.enabled_vars.items() if v.get()]
            if chosen:
                self.db.set_setting("markets", chosen)

        def save_us_indices(self):
            chosen = [k for k, v in self.us_vars.items() if v.get()]
            if not chosen:
                self.us_vars[US_INDEX_LABELS[0]].set(True)
                chosen = [US_INDEX_LABELS[0]]
            self.db.set_setting("us_indices", chosen)
            self.updater.request(["USA"], "evaluate")
            if self.current_market == "USA":
                self.load_market()

        def refresh_data_status(self):
            self.data_tree.delete(*self.data_tree.get_children())
            for market in MARKETS:
                companies = self.db.company_list(market)
                info = data_status(self.db, market, companies)
                last = self.db.get_setting(f"last_update_{market}")
                self.data_tree.insert(
                    "", "end",
                    values=(MARKET_LABELS[market], f"{info['companies']:,}", f"{info['with_prices']:,}",
                            info["newest"] or "-", self.db.signal_count(market),
                            self.age_text(None if not last else time.time() - last)),
                )

        def task_running(self):
            return bool(self.task_thread and self.task_thread.is_alive())

        def begin_task(self, text):
            self.stop_event.clear()
            self.stop_btn.config(state="normal")
            self.train_btn.config(state="disabled")
            self.export_btn.config(state="disabled")
            self.progress["value"] = 0
            self.status(text)

        def end_task(self):
            self.stop_btn.config(state="disabled")
            self.train_btn.config(state="normal")
            self.export_btn.config(state="normal")
            self.progress["value"] = 0

        def stop_task(self):
            self.stop_event.set()

        def set_progress(self, fraction, text=None):
            self.progress["value"] = 100 * fraction
            if text:
                self.status(text)

        def refresh_ai_tab(self):
            ai = self.ai_by_market.get(self.current_market)
            self.ai_text.config(state="normal")
            self.ai_text.delete("1.0", "end")
            if ai is None:
                self.ai_status.set(f"{MARKET_LABELS[self.current_market]}: Regularized AI not trained yet")
                self.ai_text.insert("end", "Click 'Train Regularized AI' to run Purged Walk-Forward Validation across 30m, Daily, Weekly, and Monthly data.\n")
            else:
                self.ai_status.set(
                    f"{MARKET_LABELS[self.current_market]}: AI Ready ({len(ai.get('models', {}))} models, trained {ai.get('trained', '?')})"
                )
                self.ai_text.insert("end", "\n".join(ai_lines(self.db, ai, self.ai_threshold(), self.get_horizon())))
            self.ai_text.config(state="disabled")

        def start_training(self):
            if not SKLEARN_OK:
                messagebox.showerror("Missing dependency", "Install scikit-learn first.")
                return
            if self.task_running() or not self.companies:
                return
            market = self.current_market
            items = list(self.companies.items())
            horizon = self.get_horizon()
            self.begin_task("Training Anti-Overfit AI (30m + D + W + M)...")

            def work():
                try:
                    bundle = train_market_ai(
                        self.db, market, items, horizon,
                        progress=lambda f, t: self.q.put(lambda: self.set_progress(f, t)),
                        stop=self.stop_event.is_set,
                    )
                    self.q.put(lambda: self.training_done(market, bundle))
                except InterruptedError:
                    self.q.put(lambda: (self.end_task(), self.status("Training stopped")))
                except Exception as error:
                    traceback.print_exc()
                    msg = str(error)
                    self.q.put(lambda: (self.end_task(), messagebox.showerror("Training error", msg)))

            self.task_thread = threading.Thread(target=work, daemon=True)
            self.task_thread.start()

        def training_done(self, market, bundle):
            self.end_task()
            self.ai_by_market[market] = bundle
            self.ai_ids[market] = bundle.get("id")
            self.ai_on.set(True)
            self.updater.request([market], "evaluate")
            self.refresh_ai_tab()
            self.load_chart()
            self.status("Regularized AI trained & signals re-evaluated")

        def browse_export(self):
            folder = filedialog.askdirectory(initialdir=self.export_var.get())
            if folder:
                self.export_var.set(folder)

        def start_export(self):
            if self.task_running() or not self.companies:
                return
            market = self.current_market
            items = list(self.companies.items())
            parent = self.export_var.get().strip() or self.export_dir
            folder = os.path.join(parent, f"{MARKET_FOLDERS[market]} {time.strftime('%Y-%m-%d')}")
            os.makedirs(folder, exist_ok=True)
            hide = self.hide_inactive.get()
            self.begin_task(f"Exporting {len(items)} companies...")

            def work():
                try:
                    info = export_market(
                        self.db, market, items, folder, hide=hide,
                        progress=lambda c, t, n: self.q.put(lambda: self.set_progress(c / max(1, t), f"Saving [{c}/{t}] {n}")),
                        stop=self.stop_event.is_set,
                    )
                    self.q.put(lambda: self.export_done(info))
                except Exception as error:
                    msg = str(error)
                    self.q.put(lambda: (self.end_task(), messagebox.showerror("Export error", msg)))

            self.task_thread = threading.Thread(target=work, daemon=True)
            self.task_thread.start()

        def export_done(self, info):
            self.end_task()
            self.status(f"Saved {info['saved']} files in {info['folder']}")
            messagebox.showinfo("MetaStock Export", f"Saved: {info['saved']}\nFolder:\n{info['folder']}")

        def process_queue(self):
            try:
                while True:
                    fn = self.q.get_nowait()
                    try:
                        fn()
                    except Exception:
                        traceback.print_exc()
            except queue.Empty:
                pass
            try:
                self.root.after(100, self.process_queue)
            except tk.TclError:
                pass

        def close_application(self):
            self.stop_event.set()
            self.updater.stop()
            try:
                self.db.close()
            except Exception:
                pass
            self.root.destroy()

    root = tk.Tk()
    ChartViewer(root)
    root.mainloop()


# ============================================================
# HEADLESS BACKGROUND UPDATER ENTRY
# ============================================================

def run_headless_updater():
    parser = argparse.ArgumentParser(description="Chart Viewer Headless Updater")
    parser.add_argument("--updater", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--markets", help="Comma-separated markets")
    parser.add_argument("--interval", type=int, help="Seconds between updates")
    args = parser.parse_args()

    db = Database(DB_FILE)
    markets = None
    if args.markets:
        markets = [m.strip() for m in args.markets.split(",") if m.strip() in MARKETS]
        if markets:
            db.set_setting("markets", markets)
    if args.interval:
        db.set_setting("live_interval", max(30, args.interval))

    updater = Updater(db)
    if args.once:
        updater.request(markets, "full" if args.full else "live")
        updater.cycle()
        print("Update finished.")
        return

    if not updater.start():
        print("Another updater is already active.")
        return

    print(f"Updater running - DB: {DB_FILE} | Pickle Cache: {PICKLE_DIR}")
    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        updater.stop()


# ============================================================
# UNIFIED PROGRAM ENTRYPOINT
# ============================================================

if __name__ == "__main__":
    if _is_streamlit():
        run_streamlit_ui()
    elif "--updater" in sys.argv:
        run_headless_updater()
    else:
        run_tkinter_ui()