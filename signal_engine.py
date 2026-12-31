#!/usr/bin/env python3
"""Trade Signal Engine - dip-buy-in-uptrend strategy with CallMeBot Telegram alerts.

Strategy (backtest-validated on BTC/AVAX/ETH/LINK 2024-2026):
  BUY when RSI(14) crosses under ENTRY_TH while price is ABOVE EMA200 (trend filter).
  EXIT guidance: RSI recovers above EXIT_TH, or MAX_HOLD_H hours timeout.

Usage:
  python signal_engine.py            # scan pairs + send Telegram alerts for new signals
  python signal_engine.py --dry-run  # print messages instead of sending (Telegram)
"""
import os, sys, time, json, http.client, urllib.parse, urllib.request, urllib.error
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import yfinance as yf
import pandas as pd

try:
    import ew_core          # Strategy C: Elliott-Wave / Fibonacci confluence on liquidity sweeps
except Exception:            # fallback: look next to this file (repo root)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import ew_core

# ---------------- config ----------------
# Yahoo Finance tickers + special sources. XAU/USDT isn't on Yahoo; we use
# PAXG (tokenized gold, tracks spot oz price) from Binance's public API as the
# XAU proxy — PAXG/USDT via Binance public API (free, no key); daily/weekly derived in _xau_close.
PAIRS = ["BTC-USD", "AVAX-USD", "ETH-USD", "LINK-USD"]
XAU_PROXY = {"symbol": "PAXGUSDT", "label": "XAU/USD (via PAXG)"}
ENTRY_TH   = 40.0    # RSI(14) entry threshold (dip-buy zone)

# --- Strategy B: Martin Luk-style Lead-list pullback-reclaim ---
LUK_EMA_FAST, LUK_EMA_MID, LUK_EMA_SLOW = 9, 21, 50   # his four-EMA chart (9/21 guide entries+trail, 50 deeper)
LUK_TOUCH_ZONE = 1.005   # pullback "touch" tolerance around the rising 9 EMA (+0.5%)
LUK_STOP_FLOOR_PCT = 2.0 # crypto noise floor for stop width (his stocks: median 1.31%, never > half ADR)
EXIT_TH    = 60.0    # RSI exit guidance level
RSI_PERIOD = 14
EMA_TREND  = 200     # trend filter: price must be above EMA200 for BUY signals
MAX_HOLD_H = 24      # hours before timeout exit guidance
COOLDOWN_H = 6       # min bars between repeated crosses on same pair

# --- Strategy C: Elliott Wave + Fibonacci confluence on liquidity sweeps ---
EWC_PCT      = 0.02    # zigzag pivot threshold for wave classification
EWC_COOLDOWN_H = 24   # min hours between repeated EW signals on same pair
EWC_ZLO, EWC_ZHI = 0.382, 0.786   # fib retrace zone we want price inside (long) / above (short fade)
EWC_CONF_TOL = 0.02    # ±2% tolerance to count a fib level as "touched"

# --- Strategy D: Koenz-style Elliott-Wave breakout (range/up or down bias, swing-break trigger) ---
KOENZ_ZIGZAG_PCT   = 0.02    # zigzag pivot threshold for structure swings (matches backtest best)
KOENZ_COOLDOWN_H   = 24      # min hours between repeated Koenz breakout signals on same pair
KOENZ_MAX_HOLD     = 12      # bars before timeout exit (backtest-validated)
KOENZ_SWING_LB     = 30      # lookback for swing-high/low "key levels"
KOENZ_RANGE_LB     = 60      # lookback for range-top/bottom target

# --- Multi-timeframe config (Strategy B/C/D run on all three) ---
MTF_TIMEFRAMES = [("15m", "15min"), ("1h", "60min"), ("4h", "240min")]  # label -> yf interval token

# --- Take-profit derivation (risk-reward from stop distance) ---
# Swing-trader targets: hold positions for days, so reward is generous and scaled
# by timeframe. Intraday stops are tight, so we also floor TP at a minimum % of price
# to guarantee a meaningful multi-day target regardless of how small the stop is.
RR_LONG   = 2.0    # base long RR (RSI dip-buy, daily/weekly chart)
RR_SHORT  = 1.5    # base short RR
TF_RR     = {"15m": 3.0, "1h": 4.0, "4h": 6.0}   # multi-TF strategies: bigger targets up the TFs
MIN_TP_PCT = {"15m": 0.04, "1h": 0.06, "4h": 0.10}  # TF-scaled floor: scalp ~4%, swing ~10%
DEF_MIN_TP = 0.06   # default TP floor when no timeframe is given

STATE_FILE = Path(__file__).parent / "state.json"
CONFIG_FILE = Path(__file__).parent / "config.json"

TELEGRAM_URL = ("https://api.callmebot.com/text.php"
                "?user={user}&text={text}&html=yes")


def load_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


# ---------------- indicators ----------------
def rsi(series, n=RSI_PERIOD):
    d = series.diff()
    gain = d.clip(lower=0)
    loss = -d.clip(upper=0)
    rg = gain.ewm(alpha=1/n, adjust=False).mean()
    rl = loss.ewm(alpha=1/n, adjust=False).mean()
    rs = rg / rl.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def ema(series, n):
    return series.ewm(span=n, adjust=False).mean()


# ---------------- data ----------------
def _xau_close(tf):
    """Gold (PAXG/USDT) close series. Binance serves daily klines; weekly is resampled from them."""
    import urllib.request as ur
    if tf == "1wk":                       # no native weekly endpoint -> resample daily
        d = _xau_close("1d")
        return d.resample("W").last().dropna()
    url = ("https://data-api.binance.vision/api/v3/klines"
           f"?symbol={XAU_PROXY['symbol']}&interval=1d&limit=500")
    req = ur.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with ur.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    idx = pd.to_datetime([int(b[0]) for b in data], unit="ms", utc=True)
    return pd.Series([float(b[4]) for b in data], index=idx).dropna()


def fetch_close(pair, tf="1d"):
    """Daily/weekly/hourly close series. tf in {"1d","1wk","1h"}. Default daily."""
    if pair == "XAU-USD":                 # gold has no Yahoo daily/weekly -> use PAXG proxy
        return _xau_close(tf)
    period = {"1d": "3y", "1wk": "max", "1h": "30d"}[tf]
    df = yf.download(pair, period=period, interval=tf, progress=False)
    if df is None or len(df) == 0:
        raise RuntimeError(f"no data for {pair}")
    close = df[("Close", pair)] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
    return close.dropna()


def ewc_scan(dd):
    """Strategy C scan on daily bars (latest bar only).

    Long : price reclaimed a bull liquidity sweep AND sits in the wave-2 fib retrace
           zone [EWC_ZLO, EWC_ZHI] with >=2 fib levels touched (confluence).
    Short: impulse-completion fade — price pushed past the prior swing high into the
           1.618 extension band and a bear sweep just reclaimed back inside.
    Returns dict or None."""
    try:
        pairs = ew_core.prepare({"C": dd}, EWC_PCT)[0]
    except Exception as e:
        print(f"[warn] ew_core prepare failed ({e})")
        return None
    i = pairs["n"] - 1
    if i < 60:
        return None
    px = float(pairs["c"].iloc[i])
    sw_dir, _lvl = pairs["sws"][i]

    # --- LONG: bull sweep + fib confluence in the retrace zone ---
    if sw_dir == "bull":
        # find nearest impulse high/low to measure retrace from current swing low
        best = None
        for x in pairs["imps"]:
            if not x:
                continue
            l_i, h_i, l_v, h_v = x["l_i"], x["h_i"], x["l_val"], x["h_val"]
            if h_i <= i - 60 or l_i > i:      # stale / future guard
                continue
            rng = max(h_v - l_v, 1e-9)
            retrace = (h_v - px) / rng        # how far below the impulse high we sit
            if EWC_ZLO <= retrace <= EWC_ZHI:
                # fallback confluence count using standard fib grid
                fibs = [0.236, 0.382, 0.5, 0.618, 0.786]
                zones = sum(1 for f in fibs if abs(px - (l_v + f * rng)) / max(px, 1e-9) <= EWC_CONF_TOL)
                if zones >= 2:
                    best = {"side": "long", "retrace": retrace, "zones": zones}
                    break
        if best:
            stop = float(pairs["lo"].iloc[max(0, i - 10):i + 1].min()) * 0.995
            return {"side": "long", "price": px, "stop": round(stop, 8),
                    "risk_pct": round((px - stop) / px * 100, 2), **best}

    # --- SHORT: impulse-completion fade (bear sweep into 1.618 band) ---
    if sw_dir == "bear":
        hi = float(pairs["hi"].iloc[max(0, i - 45):i + 1].max())
        lo = float(pairs["lo"].iloc[max(0, i - 45):i + 1].min())
        rng = max(hi - lo, 1e-9)
        band_lo, band_hi = hi, hi + 1.618 * rng     # extension zone above the swing high
        if band_lo <= px <= band_hi:
            stop = band_hi * 1.02
            return {"side": "short", "price": px, "stop": round(stop, 8),
                    "risk_pct": round((stop - px) / px * 100, 2), "zones": 0}
    return None


def luk_scan(d):
    """Martin Luk replication scan (daily bars).

    Lead list: 9>21>50 stacked and price above 50 EMA.
    Entry trigger: pullback touched the rising 9-EMA zone within last 3 bars,
    then this bar closes back ABOVE the 9 EMA (reclaim).
    Stop: just under the low / EMA zone, capped at half ADR, floored at LUK_STOP_FLOOR_PCT.
    Trail exit: daily close below the rising 9 EMA.
    Returns dict with status + signal flags for the latest bar.
    """
    c = d["Close"] if "Close" in d else d["close"]
    e9, e21, e50 = ema(c, LUK_EMA_FAST), ema(c, LUK_EMA_MID), ema(c, LUK_EMA_SLOW)
    lo = d["Low"] if "Low" in d else d["low"]
    hi = d["High"] if "High" in d else d["high"]
    adr = (hi.rolling(14).mean() - lo.rolling(14).mean()) / c  # rough ADR proxy
    i = len(c) - 1
    px, prev = float(c.iloc[-1]), float(c.iloc[-2])
    e9i, e21i, e50i = float(e9.iloc[i]), float(e21.iloc[i]), float(e50.iloc[i])

    lead = bool(e9i > e21i > e50i and px > e50i)
    touched_recently = any(float(lo.iloc[j]) <= float(e9.iloc[j]) * LUK_TOUCH_ZONE for j in range(max(0, i-3), i))
    reclaim = bool(px > e9i and prev <= float(e9.iloc[i-1]) * LUK_TOUCH_ZONE)

    signal = lead and touched_recently and reclaim
    stop_cand = min(float(lo.iloc[-1]), e9i) * 0.997
    risk = px - stop_cand
    stop_pct = (risk / px * 100) if risk > 0 else 0
    cap = float(adr.iloc[i]) * 50  # half-ADR in % terms (range-based ADR proxy is wide; halve it)
    ok_stop = bool(risk > 0 and stop_pct <= max(cap, LUK_STOP_FLOOR_PCT))

    return {"lead": lead, "signal": signal and ok_stop, "stop": round(stop_cand, 8),
            "risk_pct": round(stop_pct, 2), "dist9": round((px - e9i) / e9i * 100, 2)}


def koenz_scan(d):
    """Koenz-style Elliott-Wave breakout scan on daily bars (latest bar only).

    Faithful to Koenz Trading's framework (24-video course + BTC forecast videos):
      1. DIRECTIONAL BIAS: price vs EMA200 -> 'up'/'down'/neutral (range-or-uptrend bias).
      2. KEY LEVEL TRIGGER: break above the recent swing high = bullish breakout;
         break below the recent swing low = bearish breakdown trigger.
      3. WAVE-COUNT VALIDITY (his signature tell): skip a long if the prior structure is a
         deep wave-4 retrace (~0.618) -> a likely breakout TRAP (the 'rare reversal' filter).
    Returns dict {side, price, stop, risk_pct, trigger} or None. Direction = both ways.
    """
    c  = d["Close"] if "Close" in d else d["close"]
    lo = d["Low"]   if "Low"   in d else d["low"]
    hi = d["High"]  if "High"  in d else d["high"]
    n  = len(c)
    if n < KOENZ_RANGE_LB + 5:
        return None
    px  = float(c.iloc[-1])
    e200 = ema(c, EMA_TREND).iloc[-1]
    bias = "up" if px > float(e200) else ("down" if px < float(e200) else "neutral")

    zz = ew_core.ZigZag(KOENZ_ZIGZAG_PCT)
    for i in range(n):
        zz.update(i, float(c.iloc[i]))
    piv = list(zz.piv)

    hs=[v for ii,v,k in piv if k=="H" and ii>=n-KOENZ_SWING_LB]
    ls=[v for ii,v,k in piv if k=="L" and ii>=n-KOENZ_SWING_LB]
    hi_swing = max(hs) if hs else None
    lo_swing = min(ls) if ls else None

    def deep_wave4():
        """Koenz's 0.618 wave-4 tell: last confirmed high sits ~61%+ below a prior swing-high top."""
        hsl=[(ii,v) for ii,v,k in piv if k=="H"]; lsl=[(ii,v) for ii,v,k in piv if k=="L"]
        if len(hsl)<3 or not lsl: return False
        top=max(v for _,v in hsl[-3:])
        prior_low=min((v for ii,v,_k in piv if _k=="L" and ii>hsl[-2][0]), default=None)
        if prior_low is None: return False
        span=top-min(v for _,v in lsl) or 1e-9
        retrace=(top-prior_low)/span
        return retrace>0.6

    # --- BULLISH breakout: break above swing high, bias not down, not a deep wave-4 trap ---
    if hi_swing and px > hi_swing*1.001 and bias != "down" and not deep_wave4():
        stop = min(float(lo.iloc[max(0,n-6):n].min()), hi_swing*0.985) * 0.997
        risk = max(px - stop, px*0.02)
        return {"side":"long","price":px,"stop":round(stop,8),
                "risk_pct":round(risk/px*100,2),"trigger":f"break > {hi_swing:,.2f}"}

    # --- BEARISH breakdown: break below swing low while bias = down (wave-3-down continuation) ---
    if lo_swing and px < lo_swing*0.999 and bias == "down":
        stop = max(float(hi.iloc[max(0,n-6):n].max()), lo_swing*1.015) * 1.003
        risk = max(stop - px, px*0.02)
        return {"side":"short","price":px,"stop":round(stop,8),
                "risk_pct":round(risk/px*100,2),"trigger":f"break < {lo_swing:,.2f}"}

    return None


def _tp_from_stop(entry, stop, side, tf=None):
    """Derive take-profit from the stop distance, scaled by timeframe for swing holds.

    Reward multiple: TF_RR[tf] if a multi-TF strategy passed `tf`, else base RR_LONG/RR_SHORT.
    Then floor the target at MIN_TP_PCT of price so intraday-tight stops still yield a
    meaningful multi-day take-profit (e.g. 15m stop is <0.5% but TP aims for >= +5%).

      Long:  TP = max(entry + RR*(entry-stop), entry * (1 + MIN_TP_PCT))
      Short: TP = min(entry - RR*(stop-entry), entry * (1 - MIN_TP_PCT))"""
    minpct = MIN_TP_PCT.get(tf, DEF_MIN_TP) if tf else DEF_MIN_TP   # TF-scaled floor
    rr = TF_RR.get(tf) if tf else None                              # TF-aware reward multiple
    if side == "short":
        rr = rr or RR_SHORT
        tp = entry - rr * (stop - entry)
        floor = entry * (1 - minpct)             # short TP must be at least minpct below entry
        return min(tp, floor)                      # take the LOWER of the two (bigger reward)
    rr = rr or RR_LONG
    tp = entry + rr * (entry - stop)
    floor = entry * (1 + minpct)                  # long TP must be at least minpct above entry
    return max(tp, floor)                          # take the HIGHER of the two (bigger reward)


def _fmt_px(x):
    """Format a price with sensible decimals for crypto + gold (strips trailing zeros)."""
    x = float(x)
    if x >= 1000: return f"{x:,.2f}"
    if x >= 1:    dec = 4
    else:         dec = 5
    s = f"{x:.{dec}f}".rstrip("0").rstrip(".")
    return s


def fetch_ohlc_tf(pair, source, tf):
    """OHLC bars at an intraday timeframe for Strategy B/C/D multi-timeframe scans.

    tf in {"15m","1h","4h"}. Crypto via Yahoo (intraday-limited windows); XAU/PAXG via Binance.
    Returns a DataFrame[open,high,low,close] or None if insufficient bars."""
    import urllib.request as ur
    # period per timeframe for yahoo intraday (max ~60d for 15m/1h; 4h needs longer)
    period = {"15m": "60d", "1h": "730d", "4h": "730d"}[tf]
    if source == "binance":
        # PAXG/USDT native intraday klines: 15m, 1h, 4h all supported
        lim = {"15m": 1000, "1h": 730, "4h": 300}[tf]
        url = (f"https://data-api.binance.vision/api/v3/klines"
               f"?symbol={XAU_PROXY['symbol']}&interval={tf}&limit={lim}")
        req = ur.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with ur.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
        idx = pd.to_datetime([int(b[0]) for b in data], unit="ms", utc=True)
        return pd.DataFrame({"open":[float(b[1]) for b in data],"high":[float(b[2]) for b in data],
                             "low":[float(b[3]) for b in data],"close":[float(b[4]) for b in data]}, index=idx)
    # crypto via Yahoo intraday
    df = yf.download(pair, period=period, interval=tf, progress=False)
    if df is None or len(df) == 0: return None
    def col(c):
        return df[(c, pair)] if isinstance(df.columns, pd.MultiIndex) else df[c]
    out = pd.DataFrame({"open":col("Open").astype(float),"high":col("High").astype(float),
                        "low":col("Low").astype(float),"close":col("Close").astype(float)})
    return out.dropna()


def _json_get(url, timeout=8):
    """GET a JSON URL; return parsed dict/list or None on any failure."""
    import urllib.request as ur
    try:
        req = ur.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        with ur.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def _okx_inst(pair):
    """Map our pair id to an OKX swap instrumentId (BTC-USD -> BTC-USDT-SWAP)."""
    base = pair.replace("-USD", "").replace("-", "")   # BTC-USD -> BTC
    return base + "-USDT-SWAP"


def fetch_derivatives(pair, state=None):
    """Free derivatives sentiment for a crypto pair via OKX (no geo-block from CI).

    Returns {funding, oi_change_pct} or None.
      funding       : current perp funding rate in %/8h (0.01 = 0.01%). +ve = longs pay shorts.
      oi_change_pct : open-interest change over ~24h (%), from a stored baseline snapshot.

    OKX endpoints (public, key-less): /api/v5/public/funding-rate and /open-interest."""
    inst = _okx_inst(pair)
    out = {"funding": None, "oi_change_pct": None}

    # --- funding rate (current period), %/8h ---
    fr = _json_get(f"https://www.okx.com/api/v5/public/funding-rate?instId={inst}")
    if isinstance(fr, dict) and fr.get("data"):
        try:
            out["funding"] = float(fr["data"][0]["fundingRate"]) * 100.0   # fraction -> % per 8h
        except Exception:
            pass

    # --- open interest change over ~24h via stored baseline in state.json ---
    oi = _json_get(f"https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId={inst}")
    cur_oi = None
    if isinstance(oi, dict) and oi.get("data"):
        try:
            cur_oi = float(oi["data"][0]["oiCcy"])
        except Exception:
            pass

    if cur_oi is not None and state is not None:
        key = f"oi_base:{pair}"
        base = state.get(key) or {}
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        try:
            b = float(base["oi"]) if base else None
            base_ts = base.get("ts", 0)
        except (TypeError, ValueError, KeyError):
            b, base_ts = None, 0
        age_h = (now_ms - base_ts) / 3_600_000 if base_ts else 1e9
        if not base or b is None or age_h >= 20:
            # seed/refresh the ~24h-ago reference; no change% yet this scan
            state[key] = {"oi": cur_oi, "ts": now_ms}
        elif b > 0:
            out["oi_change_pct"] = (cur_oi / b - 1) * 100.0

    return out if (out["funding"] is not None or out["oi_change_pct"] is not None) else None


def fetch_fear_greed():
    """Crypto Fear & Greed Index from alternative.me (global, daily). Free + no key.
    Returns {value:int, label:str} or None."""
    d = _json_get("https://api.alternative.me/fng/?limit=1")
    if isinstance(d, dict) and d.get("data"):
        try:
            row = d["data"][0]
            return {"value": int(row["value"]), "label": row.get("value_classification", "")}
        except Exception:
            pass
    return None


def _deriv_line(d):
    """Human-readable one-line sentiment summary from a derivatives snapshot."""
    parts = []
    if d.get("funding") is not None:
        f = d["funding"]
        side = "longs pay" if f >= 0 else "shorts pay"
        tag = ""
        if abs(f) < 0.01:   tag = ", neutral"
        elif f > 0.05:      tag = ", longs crowded ⚠️"
        elif f < -0.03:     tag = ", shorts paying (bearish hedge)"
        parts.append(f"Funding {f:+.3f}%/8h ({side}){tag}")
    if d.get("oi_change_pct") is not None:
        o = d["oi_change_pct"]
        tag = "rising OI ✅" if o > 2 else ("falling OI ⚠️" if o < -2 else "flat OI")
        parts.append(f"OI {o:+.1f}%/24h ({tag})")
    return " | ".join(parts)


# ---------------- delivery (CallMeBot Telegram) ----------------
def resolve_credentials(cfg):
    """Delivery target. Precedence: config.json telegram_user -> CALLMEBOT_USER env var.

    Telegram only (CallMeBot text.php) — no API key needed; the secret lives in env so the
    repo can be pushed to GitHub safely."""
    import os
    user = str(cfg.get("telegram_user", "") or "").strip()
    if not user:
        user = os.environ.get("CALLMEBOT_USER", "").strip()
    return user


def send_notify(msg, user, dry_run):
    """Send one signal via CallMeBot Telegram (text.php). Single channel — no fallback.

    Note on reliability: CallMeBot throttles hard (~8 msgs / 240 min) and its relay throws
    transient 5xx/503 when a bot number is flagged or the quota is momentarily spent. Normal use
    stays well under the cap (signals are cooldown-gated per pair), so we only need to ride out brief
    blips: retry up to 3x on transient failures, spaced ~10s apart."""
    if dry_run:
        print("\n--- [DRY-RUN] notify message ---\n" + msg + "\n--- end ---")
        return True

    def _post(url):
        # Use http.client directly rather than urllib: it returns the raw response status without
        # wrapping it in an exception, keeping the retry logic simple. (CallMeBot serves text.php with
        # Transfer-Encoding: chunked and can return a 5xx while still carrying its normal success page —
        # e.g. when the per-user rate limit ~8 msgs/240min is exhausted.)
        parts = urllib.parse.urlsplit(url)
        conn = http.client.HTTPSConnection(parts.netloc, timeout=30)
        try:
            conn.request("GET", parts.path + ("?" + parts.query if parts.query else ""),
                         headers={"User-Agent": "Mozilla/5.0", "Connection": "close"})
            resp = conn.getresponse()
            body = resp.read(200).decode("utf-8", "replace")
            return resp.status, body
        finally:
            try:
                conn.close()
            except Exception:
                pass

    if not user:
        print("[error] no telegram_user configured (CALLMEBOT_USER / config.telegram_user)")
        return False

    url = TELEGRAM_URL.format(user=urllib.parse.quote(str(user)), text=urllib.parse.quote(msg))
    last_err = None
    for attempt in range(1, 4):           # up to 3 attempts; ride out transient relay blips
        try:
            status, body = _post(url)
            print(f"[notify] telegram -> HTTP {status} (attempt {attempt})")
            if status == 200:
                return True
            last_err = f"HTTP {status}"
        except urllib.error.HTTPError as e:   # retryable relay/rate-limit errors surface here
            code = e.code
            try:
                _body = e.read(120).decode("utf-8", "replace").strip()   # what did the relay actually say?
            except Exception:
                _body = ""
            print(f"[notify] telegram -> HTTP {code} (attempt {attempt}) {_body[:90]}")
            if status_is_transient(code):
                last_err = f"HTTP {code}"
            else:
                return False             # 4xx config error (bad user, etc.) — don't retry
        except Exception as e:
            last_err = str(e)
        if attempt < 3:
            time.sleep(10 * attempt)      # backoff before retry (10s, then 20s) -> ~30s window
    print(f"[error] telegram send failed after {attempt} attempts ({last_err})")
    return False


def status_is_transient(code):
    """True for errors worth retrying: relay 5xx + rate-limit 429."""
    return code == 429 or code >= 500


def send_test(user, cfg):
    """--send-test: fire one canned signal to prove delivery works end-to-end."""
    msg = ("\U0001F9EA TEST SIGNAL \u2014 trade-signal bot\n"
           "Delivery check from GitHub Actions cloud runner.\n"
           "Pairs: BTC, AVAX, ETH, LINK, XAU/USD\n"
           "Strategies: A (RSI dip) / B (Luk pullback) / C (EW+Fib)\n"
           "If this arrived, the pipeline works 24/7. \u2705")
    return send_notify(msg, user, "--dry-run" in sys.argv)


# ---------------- daily morning briefing ----------------
MYT_OFFSET_H = 8          # Malaysia Time = UTC+8 (no DST)


def _myt(now_utc):
    """Convert a UTC datetime to MYT (UTC+8)."""
    return now_utc + timedelta(hours=MYT_OFFSET_H)


def build_summary(state, cfg, user, dry_run):
    """Morning market-analysis digest: per-pair price/24h-change, daily+weekly RSI,
    trend vs EMA200, sentiment. One Telegram message sent ~8:30am MYT."""
    now_utc = datetime.now(timezone.utc)
    myt = _myt(now_utc)

    fg = fetch_fear_greed()
    lines = [f"\U0001F305 MORNING MARKET BRIEFING",
             f"{myt:%a %d %b %Y} \u2014 {myt:%H:%M} MYT"]

    # global sentiment header
    if fg:
        lines.append(f"\U0001F630 Fear & Greed: {fg['value']} \u2014 {fg['label']}")
    lines.append("")   # spacer before pairs

    for pair in PAIRS + ["XAU-USD"]:
        try:
            if pair == "XAU-USD":
                dclose = fetch_close(pair, "1d")    # PAXG daily klines (500 bars)
                source = "binance"
            else:
                dclose = fetch_close(pair, "1d")    # Yahoo daily closes (today's bar is live)
                source = "yahoo"
        except Exception as e:
            lines.append(f"\u26aa {pair}: data unavailable ({type(e).__name__})")
            continue

        try:
            price = float(dclose.iloc[-1])
            # change vs prior daily bar (all pairs are daily now, incl. XAU via PAXG)
            if len(dclose) >= 2:
                chg_24h = (price / float(dclose.iloc[-2]) - 1) * 100
            else:
                chg_24h = None
        except Exception:
            price, chg_24h = 0.0, None

        # daily + weekly RSI and trend filter
        try:
            drsi = float(rsi(dclose).iloc[-1])
        except Exception:
            drsi = float("nan")
        try:
            wclose = fetch_close(pair, "1wk")   # XAU weekly resampled from PAXG daily inside
            wrsi = float(rsi(wclose).iloc[-1]) if (wclose is not None and len(wclose) >= 30) else float("nan")
        except Exception:
            wrsi = float("nan")
        try:
            above = bool(price > float(ema(dclose, EMA_TREND).iloc[-1]))
        except Exception:
            above = False

        # sentiment (crypto pairs only; XAU proxy has no OKX perp)
        deriv = fetch_derivatives(pair, state) if source != "binance" else None

        head = f"{pair}   {_fmt_px(price)}"
        if chg_24h is not None:
            arrow = "\u25b2" if chg_24h >= 0 else "\u25bc"
            head += f"   {arrow}{chg_24h:+.1f}%"

        rsi_d = f"D {drsi:.0f}" if drsi == drsi else "D n/a"
        rsi_w = f"W {wrsi:.0f}" if wrsi == wrsi else "W n/a"
        trend = "\u2705 above EMA200" if above else "\u26a0\ufe0f below EMA200"

        lines.append(head)
        lines.append(f"   RSI {rsi_d} / {rsi_w} \u00b7 trend: {trend}")
        dline = _deriv_line(deriv) if deriv else None
        if dline:
            lines.append(f"   {dline}")
        lines.append("")

    msg = "\n".join(lines).strip()
    return send_notify(msg, user, dry_run)


def summary_main():
    """Entry point for the morning-briefing workflow (--summary)."""
    dry = "--dry-run" in sys.argv or "--dry" in sys.argv
    cfg = load_json(CONFIG_FILE, {})
    user = resolve_credentials(cfg)
    state = load_json(STATE_FILE, {"positions": {}, "last_alert": {}})
    ok = build_summary(state, cfg, user, dry)
    print(f"[summary] sent={'yes' if ok else 'no'}")
    return 0



# ════════════════════════════════════════════════════════════════════════════
# SIGNAL LOG — every scan (fired or idle) is appended to a Postgres table.
# The runner is ephemeral, so we persist over the network via DATABASE_URL rather
# than committing a file back. Download + convert to Excel manually whenever you like:
#   SELECT * FROM signals ORDER BY ts;  -> export from your SQL client / psql \copy CSV.
# Table auto-creates on first run (CREATE TABLE IF NOT EXISTS).
# ════════════════════════════════════════════════════════════════════════════
import re as _re

_SIGNALS_DDL = """
CREATE TABLE IF NOT EXISTS signals (
    id          BIGSERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ  NOT NULL,        -- scan time (UTC), kept for ordering/backups
    ts_my       TEXT,                          -- human-readable MYT string: DD/MM/YY HH:MMPM
    pair        TEXT         NOT NULL,
    signal_type TEXT,                          -- e.g. 'LUK PULLBACK BUY' or '(none)' when idle
    side        TEXT,                          -- Long / Short / '' 
    entry       NUMERIC(18,6),
    stop_loss   NUMERIC(18,6),
    take_profit NUMERIC(18,6),
    rsi_daily   NUMERIC(5,2),
    above_ema200 TEXT,                         -- 'Y' / 'N'
    funding_pct NUMERIC(9,4),                  -- %/8h from derivatives line (nullable)
    fear_greed  INTEGER,                       -- alternative.me F&G index (nullable)
    timeframe   TEXT,                          -- e.g. '1h','D/W','15m'
    ema9_1h     NUMERIC(18,6),                 -- EMA9 on 1h close (momentum context)
    ema21_1h    NUMERIC(18,6),
    ema9_4h     NUMERIC(18,6),                 -- EMA9 on 4h close
    ema21_4h    NUMERIC(18,6),
    notes       TEXT                           -- 'signal' / 'idle | luk-live,...' 
);
CREATE INDEX IF NOT EXISTS signals_ts_idx  ON signals (ts);
CREATE INDEX IF NOT EXISTS signals_pair_idx ON signals (pair, ts);
"""

def _db_conn():
    """Open a Postgres connection from DATABASE_URL. Returns None if unset/unavailable."""
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        return None
    try:
        import psycopg2
        # sslmode=require is what Neon/Supabase expect; harmless on most hosts
        conn = psycopg2.connect(url, sslmode="require" if "sslmode" not in url else None)
        return conn
    except Exception as e:
        print(f"[warn] signal-log DB connect failed ({e})")
        return None

def _log_rows(pair, price, last_r, above, luk, koz, ewc_res, signals, deriv_line, fg, tf_emas=None):
    """Build the row(s) for one pair this scan (one per fired signal; a single idle row if none)."""
    now_utc = datetime.now(timezone.utc)
    _m = _myt(now_utc)
    ts_my = f"{_m:%d/%m/%y} " + f"{_m:%I:%M%p}".replace(" ", "")      # e.g. '28/12/26 09:19AM' MYT
    fg_val  = int(fg["value"]) if fg else None
    fund = None                      # NUMERIC col — must be NULL, not "", when no deriv data
    if deriv_line:
        m = _re.search(r"funding\s*([+-]?[\d.]+)%", deriv_line)
        fund = float(m.group(1)) if m else None

    tf_emas  = tf_emas or {}
    e9_1h    = tf_emas.get("e9_1h");   e21_1h  = tf_emas.get("e21_1h")
    e9_4h    = tf_emas.get("e9_4h");   e21_4h  = tf_emas.get("e21_4h")

    def sig_fields(sig):
        hdr, lines = sig
        text = "\n".join(lines)
        stype = hdr.split("\u2014")[-1].strip() if "\u2014" in hdr else hdr.strip()
        side  = ""
        up = text.upper()
        if "LONG" in up:  side = "Long"
        elif "SHORT" in up: side = "Short"
        def grab(label):
            m=_re.search(_re.escape(label)+r":\s*([\d,.]+)",text)
            return float(m.group(1).replace(",","")) if m else None
        entry=grab("\U0001F4B2 Entry"); stop=grab("Stop-loss"); tp=grab("Take-profit")
        mt=_re.search(r"\[([0-9A-Za-z/]+)\]", lines[0] if lines else "")
        tf=mt.group(1) if mt else None
        return stype, side, entry, stop, tp, tf

    rows=[]
    if signals:
        for sig in signals:
            stype,side,entry,stop,tp,tf = sig_fields(sig)
            rows.append((now_utc,ts_my,pair,stype,side,entry,stop,tp,round(last_r,2),
                         "Y" if above else "N",fund,fg_val,tf,e9_1h,e21_1h,e9_4h,e21_4h,"signal"))
    else:
        live=[]
        if luk:     live.append("luk-live")
        if koz:     live.append(f"koenz-{koz['side']}")
        if ewc_res: live.append("ew-fib-live")
        note = "idle"+((" | "+", ".join(live)) if live else "")
        rows.append((now_utc,ts_my,pair,"(none)",None,price,None,None,round(last_r,2),
                     "Y" if above else "N",fund,fg_val,None,e9_1h,e21_1h,e9_4h,e21_4h,note))
    return rows

def log_scan_rows(rows):
    """Insert rows into Postgres (auto-creating the table). Best-effort: logs a warning on failure."""
    conn = _db_conn()
    if conn is None:
        return False
    try:
        import psycopg2.extras as _ex
        with conn:                              # commits/rolls back per batch
            with conn.cursor() as cur:
                cur.execute(_SIGNALS_DDL)       # idempotent table + index create
                # one-time migration for tables created before ts_my existed:
                cur.execute("ALTER TABLE signals ADD COLUMN IF NOT EXISTS ts_my TEXT")
                # one-time migration: EMA9/21 on 1h & 4h (idempotent; old rows stay NULL)
                for _col in ("ema9_1h","ema21_1h","ema9_4h","ema21_4h"):
                    cur.execute(f"ALTER TABLE signals ADD COLUMN IF NOT EXISTS {_col} NUMERIC(18,6)")
                cur.execute("""UPDATE signals SET ts_my = to_char(ts AT TIME ZONE 'Asia/Kuala_Lumpur',
                               'DD/MM/YY HH12:MIAM') WHERE ts_my IS NULL""")   # backfill old rows (idempotent)
                cur.executemany(
                    """INSERT INTO signals
                       (ts,ts_my,pair,signal_type,side,entry,stop_loss,take_profit,rsi_daily,
                        above_ema200,funding_pct,fear_greed,timeframe,
                        ema9_1h,ema21_1h,ema9_4h,ema21_4h,notes)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""", rows)
        return True
    except Exception as e:
        print(f"[warn] signal-log insert failed ({e})")
        try: conn.close()
        except Exception: pass
        return False


# ════════════════════════════════════════════════════════════════════════════
# DASHBOARD — after each scan, pull the signals table from Neon (via the read-only
# MCP endpoint) and render a mobile-friendly dark HTML page -> index.html.
# The workflow publishes it to the gh-pages branch: alexchangbz.github.io/trade-signals/
# Best-effort: any failure just skips publishing; scans are never affected.
# ════════════════════════════════════════════════════════════════════════════
MCP_URL = "https://mcp.neon.tech/mcp?readonly=true&projectId=noisy-thunder-29629862"

def _mcp_query(sql):
    """Run one SQL statement through the Neon MCP endpoint; return list-of-dicts."""
    import http.client, json as _json, urllib.parse as _up
    u = _up.urlsplit(MCP_URL)
    body = _json.dumps({"jsonrpc":"2.0","id":1,"method":"tools/call",
                        "params":{"name":"run_sql","arguments":{"sql":sql}}})
    conn_cls = http.client.HTTPSConnection if u.scheme=="https" else http.client.HTTPConnection
    conn = conn_cls(u.netloc, timeout=45)
    tok = os.environ.get("NEON_MCP_KEY", "")
    headers = {"Authorization": f"Bearer {tok}", "Content-Type":"application/json",
               "Accept":"application/json, text/event-stream"} if tok else \
              {"Content-Type":"application/json","Accept":"application/json, text/event-stream"}
    conn.request("POST", u.path + (("?" + u.query) if u.query else ""), body=body, headers=headers)
    resp = conn.getresponse(); raw = resp.read().decode(errors="replace"); conn.close()
    for ln in raw.split("\n"):
        if ln.startswith("data:"):
            j = _json.loads(ln[5:].strip())["result"]
            sc = j.get("structuredContent", {}).get("data") or {}
            return sc.get("rows") or _json.loads(j["content"][0]["text"])
    return []

def _btc_spread_svg(pair="BTC-USD"):
    """Interactive histogram of BTC EMA9−EMA21 spread with two timeframes.
      • 1h — one day, up to 24 hourly bars (slot h = hour h).
      • 4h — rolling 24-bar (4-day) window from a selectable start day.

    The displayed month auto-advances: it's the most recent calendar month that has data,
    NOT a hardcoded constant, so the chart stays current forever. Bars default-select to the
    latest COMPLETE day. Python embeds both datasets as JSON; JS switches timeframe + date and
    redraws. Values/EMA9/EMA21/datetime show in a mouse-following tooltip on hover (no static labels)."""
    try:
        def _ema(s, n): return s.ewm(span=n, adjust=False).mean()
        df = yf.download(pair, period="730d", interval="1h", progress=False)
        close = df[("Close", pair)] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
        close = close.dropna()

        # ── 1h dataset: per-day hourly spread. Warm up EMAs from ~35 days before the latest bar,
        #    then keep every day of the most recent month that has data (auto-advances). ──
        last_ts   = close.index.max()
        WARM      = (last_ts - pd.Timedelta(days=40)).tz_convert("UTC") if getattr(last_ts.tzinfo,"utcoffset",None) else last_ts - pd.Timedelta(days=40)
        c1        = close.loc[WARM:]
        sp1       = (_ema(c1, 9) - _ema(c1, 21)).dropna()
        e9_1      = _ema(c1, 9); e21_1 = _ema(c1, 21)

        # most recent month present in the spread series (not hardcoded to a fixed period)
        months    = sorted(set(sp1.index.to_period("M")))
        cur_month = months[-1] if months else pd.Period(last_ts.strftime("%Y-%m"), "M")
        data_1h   = {}
        for ts in sp1[sp1.index.to_period("M") == cur_month].index:
            day = ts.strftime("%Y-%m-%d")
            i9  = e9_1.get(ts); i21 = e21_1.get(ts)
            data_1h.setdefault(day, []).append({
                "v":   round(float(sp1[ts]), 3),
                "e9":  round(float(i9), 3)  if pd.notna(i9)  else None,
                "e21": round(float(i21), 3) if pd.notna(i21) else None})

        # ── 4h dataset: resample to 4h buckets. Each selectable day is a START opening a rolling
        #    24-bar (96h = 4-day) window, e.g. pick "02" -> shows 02→05 of that month. ──
        c4   = close.resample("4h").mean().dropna()
        sp4  = (_ema(c4, 9) - _ema(c4, 21)).dropna()
        e9_4 = _ema(c4, 9); e21_4 = _ema(c4, 21)
        data_4h = {}
        m_days = sorted(sp4[sp4.index.to_period("M") == cur_month].index.normalize().unique())
        for d in m_days:
            win = sp4.loc[d:].head(24)                          # 24 four-hour bars from this day's 00:00
            if len(win):
                rows = []
                for ts in win.index:
                    i9 = e9_4.get(ts); i21 = e21_4.get(ts)
                    rows.append({"v":   round(float(sp4[ts]), 3),
                                 "e9":  round(float(i9), 3)  if pd.notna(i9)  else None,
                                 "e21": round(float(i21), 3) if pd.notna(i21) else None})
                data_4h[d.strftime("%Y-%m-%d")] = rows

        if not data_1h: return ""

        MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        def _label(d):                                            # "2026-12-30" -> "30 Dec"
            y, m, dd = d.split("-"); return f"{int(dd)} {MON[int(m)-1]}"

        days_1h  = sorted(data_1h)
        keys_4h  = sorted(data_4h)
        # default-select the latest COMPLETE day (24 hourly bars); fall back to last available.
        complete_1h = [d for d in days_1h if len(data_1h[d]) >= 24]
        def_1h = (complete_1h or days_1h)[-1]
        opts_1h = "\n".join(f'<option value="{d}"{" selected" if d == def_1h else ""}>{_label(d)}</option>' for d in days_1h)
        # 4h defaults to the latest day whose window is full (24 bars); fall back to last.
        complete_4h = [d for d in keys_4h if len(data_4h[d]) >= 24]
        def_4h = (complete_4h or keys_4h)[-1]
        opts_4h = "\n".join(f'<option value="{d}"{" selected" if d == def_4h else ""}>{_label(d)}</option>' for d in keys_4h)

        widget = f"""<div class="spreadbox">
  <div class="sbarrow"><span class="dim" style="font-size:12px">Timeframe</span>
    <select id="sptf" onchange="spTF()" class="dimsel">
      <option value="1h" selected>1 hour (per day)</option>
      <option value="4h">4 hour (4 days from month start)</option></select>
    <span class="dim" style="font-size:12px;margin-left:8px">Date</span>
    <select id="spdate" onchange="drawSpread()" class="dimsel"></select></div>
  <svg id="spreadsvg" viewBox="0 0 780 340" width="100%" preserveAspectRatio="xMidYMid meet"
       style="background:#131722;border:1px solid #232a3d;border-radius:10px;font-family:Roboto,-apple-system,Segoe UI,sans-serif"></svg>
  <div id="sptip" style="position:fixed;z-index:99;pointer-events:none;display:none;background:#1b2233;
       border:1px solid #2f3a54;border-radius:8px;padding:7px 10px;font-size:12px;line-height:1.5;color:#d8dee9;
       box-shadow:0 4px 16px rgba(0,0,0,.45);font-family:Roboto,-apple-system,Segoe UI,sans-serif"></div>
</div>"""

        js = """<script>
const SP_1H=__SP1H__, SP_4H=__SP4H__, SP_DEF=__SPDEF__;   // SP_DEF: last COMPLETE day per tf (no empty slots on load)
function spTF(){                                        // timeframe changed -> repopulate date list + redraw
  const tf=document.getElementById('sptf').value, ds=document.getElementById('spdate');
  let keys=(tf==='1h'?Object.keys(SP_1H):Object.keys(SP_4H)).sort();   // ascending
  const MN=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const prev=ds.value;                                    // capture BEFORE rebuilding (innerHTML resets .value)
  ds.innerHTML=keys.map(k=>`<option value="${k}">${k.slice(8,10)} ${MN[+k.slice(5,7)-1]}</option>`).join('');
  // keep a valid chosen date across tf switch; else prefer the last COMPLETE day (no empty slots), else latest.
  const hint=SP_DEF[tf];
  ds.value = keys.includes(prev) ? prev : ((hint && keys.includes(hint)) ? hint : keys[keys.length-1]);
  drawSpread();
}
function fmtTS(k,i,tf){                                 // human label for a bar: dd/mm hh:mm (UTC)
  const y=+k.slice(0,4), mo=+k.slice(5,7)-1, d0=+k.slice(8,10);   // window start date
  if(tf==='4h'){                                          // each bar = i*4 hours after the start midnight
    const dt=new Date(Date.UTC(y,mo,d0)+i*4*3600000);             // add offset in ms -> real day/hour
    return String(dt.getUTCDate()).padStart(2,'0')+'/'+String(dt.getUTCMonth()+1).padStart(2,'0')+' '+String(dt.getUTCHours()).padStart(2,'0')+':00';
  }
  const dt=new Date(Date.UTC(y,mo,d0)+i*3600000);                  // 1h bars: hour i of the start day
  return String(dt.getUTCDate()).padStart(2,'0')+'/'+String(dt.getUTCMonth()+1).padStart(2,'0')+' '+String(dt.getUTCHours()).padStart(2,'0')+':00';
}
function spTipShow(ev,bar,k,i,tf){                    // mouse-following tooltip: value/ema9/ema21/datetime
  const tip=document.getElementById('sptip'); if(!tip) return;
  const f=x=>x==null?'—':(+x).toFixed(3);
  const col=bar.v>=0?'#2ecc71':'#ff5c5c';
  tip.innerHTML='<div style="color:#8b93a8;font-size:11px;margin-bottom:3px">'+fmtTS(k,i,tf)+' UTC</div>'
    +'<div><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:'+col+';margin-right:5px"></span>Spread <b>'+f(bar.v)+'</b></div>'
    +'<div>EMA 9 &nbsp;<b>'+f(bar.e9)+'</b></div>'
    +'<div>EMA 21 <b>'+f(bar.e21)+'</b></div>';
  tip.style.display='block'; spTipMove(ev);
}
function spTipMove(ev){
  const tip=document.getElementById('sptip'); if(!tip||tip.style.display==='none') return;
  const w=tip.offsetWidth,h=tip.offsetHeight,pad=14; let x=ev.clientX+pad,y=ev.clientY+pad;
  if(x+w>window.innerWidth) x=ev.clientX-w-pad;          // flip left near right edge
  if(y+h>window.innerHeight) y=ev.clientY-h-pad;         // flip up near bottom edge
  tip.style.left=x+'px'; tip.style.top=y+'px';
}
function spTipHide(){ const t=document.getElementById('sptip'); if(t) t.style.display='none'; }
function drawSpread(){
  spTipHide();
  const tf=document.getElementById('sptf').value, d=document.getElementById('spdate').value;
  const vals=(tf==='1h'?SP_1H:SP_4H)[d]||[];
  const svg=document.getElementById('spreadsvg'), W=780,H=340,L=52,R=12,T=28,B=92,pw=W-L-R,ph=H-T-B;
  const NSLOTS=24, bw=pw/NSLOTS*0.86;
  let s='<text x="'+L+'" y="16" fill="#d8dee9" font-size="12" font-weight="600">BTC \u00b7 EMA9\u2212EMA21 '+tf+' spread</text>';
  if(vals.length){const last=vals[vals.length-1].v;
    s+='<text x="'+(W-R)+'" y="16" fill="'+(last>=0?'#2ecc71':'#ff5c5c')+'" font-size="12" text-anchor="end" font-weight="600">'+last.toFixed(2)+(last>=0?' bullish':' bearish')+'</text>';}
  else{svg.innerHTML=s+'<text x="'+L+'" y="24" fill="#6b7590" font-size="12">No data</text>';return;}

  let lo=Math.min.apply(null,vals.map(b=>b.v)),hi=Math.max.apply(null,vals.map(b=>b.v)); if(lo>0)lo=0; if(hi<0)hi=0;
  const pad=(hi-lo)*0.12||1; lo-=pad; hi+=pad;
  const y=v=>T+(hi-v)/(hi-lo)*ph, zy=y(0);

  for(let h=0;h<NSLOTS;h++){
    const x=L+(h+0.5)/NSLOTS*pw, bar=vals[h];
    if(bar==null||bar.v===undefined||bar.v===null) continue;   // empty slot -> blank (fixed layout)
    const v=bar.v, col=v>=0?'#2ecc71':'#ff5c5c';
    const top=Math.min(y(v),zy), hgt=Math.abs(y(v)-zy)||0.8;
    s+='<rect x="'+(x-bw/2).toFixed(1)+'" y="'+top.toFixed(1)+'" width="'+bw.toFixed(1)+'" height="'+hgt.toFixed(1)+'" fill="'+col+'" opacity="0.9"/>';
    // invisible full-height hit area + data attrs so hover works anywhere in the column (not just on the bar)
    const bjson=JSON.stringify(bar).replace(/'/g,"&#39;");          // JSON with any apostrophes entity-encoded
    const Q=String.fromCharCode(39);                                 // single-quote char, avoids escaping in the attr
    s+='<rect class="sphit" x="'+(x-pw/NSLOTS/2).toFixed(1)+'" y="'+T+'" width="'+(pw/NSLOTS).toFixed(1)+'" height="'+ph
       +'" fill="transparent" data-h="'+h+'" data-bar='+Q+bjson+Q+' style="cursor:crosshair"/>';
    // timestamp label under each bar — rotated -50°, pivot at top of a dedicated bottom band,
    const ts=fmtTS(d,h,tf), ty=(T+ph)+22;   // just below plot area, inside H-B band
    s+='<text x="'+x.toFixed(1)+'" y="'+ty.toFixed(1)+'" fill="#8b93a8" font-size="9.5" text-anchor="end"'
       +' transform="rotate(-50 '+x.toFixed(1)+','+ty.toFixed(1)+')">'+ts+'</text>';
  }
  s+='<line x1="'+L+'" y1="'+zy.toFixed(1)+'" x2="'+(W-R)+'" y2="'+zy.toFixed(1)+'" stroke="#6b7590" stroke-width="0.8"/>';
  svg.innerHTML=s;
  // wire hover on each hit column (delegated via mousemove for smoothness)
  svg.onmousemove=function(ev){
    const t=ev.target.closest?ev.target.closest('.sphit'):null;
    if(t){ spTipShow(ev, JSON.parse(t.getAttribute('data-bar')), d, +t.getAttribute('data-h'), tf); }
    else { spTipHide(); }
  };
  svg.onmouseleave=spTipHide;
}
spTF();   // initial populate (defaults to 1h) then drawSpread() inside
</script>"""

        # last COMPLETE day (24 bars for 1h; full window for 4h) per timeframe -> JS default on load,
        # so a mid-day partial "today" never auto-selects and shows empty slots.
        sp_def_1h = ([d for d in days_1h if len(data_1h[d]) >= 24] or [days_1h[-1]])[-1]
        sp_def_4h = ([d for d in keys_4h if len(data_4h[d]) >= 24] or [keys_4h[-1]])[-1]
        sp_def    = {"1h": sp_def_1h, "4h": sp_def_4h}
        js = (js.replace("__SP1H__", json.dumps(data_1h))
                .replace("__SP4H__", json.dumps(data_4h))
                .replace("__SPDEF__", json.dumps(sp_def)))
        return widget + js
    except Exception:
        return ""
# ---------------- Neon Data API (live dashboard fetch) ----------------
# The gh-pages dashboard is a static snapshot, but it ALSO re-fetches live from Neon's
# PostgREST Data API on load. Auth uses an ES256 JWT claiming role=anon; the anon DB role has
# SELECT-only on signals + social_risk_daily (nothing secret to leak if the token is copied).
#
# SECURITY MODEL (defense in depth):
#   * Private key  -> local disk / CI secret only. Signs tokens. Never shipped to gh-pages.
#   * Public JWKS  -> jwks.json on gh-pages (public x,y point, no private scalar). Neon fetches it.
#   * The JWT itself carries NO authority -- Postgres GRANTs do. A forged token claiming any role
#     still hits `SET ROLE <role>` and is capped by that role's grants (anon = SELECT-only on 2 tables).
#   * Token expiry is short (90d) so a leaked/stolen token self-expires; the hourly scan re-mints it.
DATA_API_URL    = "https://ep-muddy-shape-bsuby77a.apirest.c-7.ap-southeast-1.aws.neon.tech/neondb/rest/v1"
DASH_DIR        = Path(__file__).resolve().parent
DASH_JWT_FILE   = DASH_DIR / "dash_jwt.txt"
DASH_KEY_FILE   = DASH_DIR / "dash_jwt_key.pem"
DASH_KID        = "trade-signals-dash-v2"      # must match the kid inside jwks.json on gh-pages
DASH_TOKEN_TTL  = 90 * 86400                    # 90 days -- short-lived, auto-renewed by scan cron
DASH_RENEW_SECS = 14 * 86400                    # re-mint when < 14 days of life remain

def _dash_jwt_days_left(tok):
    """Days until a JWT's exp claim (float); None if unparseable."""
    try:
        import base64 as _b64, json as _json
        payload = tok.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        claims = _json.loads(_b64.urlsafe_b64decode(payload))
        return (int(claims.get("exp", 0)) - time.time()) / 86400.0
    except Exception:
        return None

def _mint_dash_jwt():
    """Sign a fresh anon-role ES256 JWT with the local private key. Returns token string or ''."""
    import base64 as _b64, json as _json
    try:
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    except Exception as e:
        print(f"[dash] crypto lib unavailable ({e}) — cannot mint JWT"); return ""
    # local file first; CI supplies the PEM via env var (secret DASH_JWT_PRIVATE_KEY).
    # GitHub secrets store newlines literally, so normalize a literal backslash-n into real newlines.
    pem = None
    try:
        if DASH_KEY_FILE.exists():
            pem = DASH_KEY_FILE.read_bytes()
    except Exception as e:
        print(f"[dash] private key read failed ({e})")
    if not pem:
        raw = os.environ.get("DASH_JWT_PRIVATE_KEY", "")
        if raw:
            pem = raw.replace("\\n", "\n").encode()          # turn literal \n into real newlines
    if not pem:
        print("[dash] no private key (file or DASH_JWT_PRIVATE_KEY) — cannot mint"); return ""
    try:
        key = serialization.load_pem_private_key(pem, password=None)
    except Exception as e:
        print(f"[dash] private key load failed ({e})"); return ""

    def b64u(b): return _b64.urlsafe_b64encode(b).rstrip(b"=").decode()
    header  = b64u(_json.dumps({"alg": "ES256", "typ": "JWT", "kid": DASH_KID}).encode())
    now = int(time.time()); exp = now + DASH_TOKEN_TTL
    payload = b64u(_json.dumps({"role": "anon", "sub": "dashboard",
                                "iss": DASH_KID, "iat": now, "exp": exp}).encode())
    msg = f"{header}.{payload}".encode()
    r, s = decode_dss_signature(key.sign(msg, ec.ECDSA(hashes.SHA256())))
    sig = b64u(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
    return f"{header}.{payload}.{sig}"

def _read_dash_jwt():
    """Return the anon-role ES256 JWT for Data API calls (baked into the page).

    Self-healing: re-mints when the cached token is missing or within DASH_RENEW_SECS of expiry,
    so a short TTL stays valid forever via the hourly scan — no manual redeploy needed."""
    tok = ""
    try:
        tok = DASH_JWT_FILE.read_text(encoding="utf-8").strip()
    except Exception:
        pass
    days_left = _dash_jwt_days_left(tok) if tok else None
    need_renew = (not tok) or (days_left is not None and days_left * 86400 < DASH_RENEW_SECS) \
                 or (tok and days_left is None)          # unparseable -> treat as stale
    if need_renew:
        fresh = _mint_dash_jwt()
        if fresh:
            try:
                DASH_JWT_FILE.write_text(fresh, encoding="utf-8")
                print(f"[dash] minted fresh JWT ({_dash_jwt_days_left(fresh):.0f}d life)")
            except Exception as e:
                print(f"[warn] could not cache JWT ({e})")
            return fresh
        # mint failed (no key on runner + no cache file) — keep whatever was cached, else warn loudly
        if tok:
            print(f"[dash] JWT not re-minted; using cached token ({days_left:.0f}d left)" if days_left is not None
                  else "[dash] JWT not re-minted; keeping unparseable cached token")
        return tok
    # returning a valid cached token with plenty of life — no action needed
    if not tok:
        print("[warn] _read_dash_jwt() returned EMPTY — page will fall back to snapshot (no Data API auth)")
    return tok


def build_dashboard_html():
    """Query signals + latest scan state from Neon and render the dashboard page."""
    rows = _mcp_query(
        "SELECT id, ts_my, pair, signal_type, side, entry, stop_loss, take_profit,"
        " rsi_daily, above_ema200, funding_pct, fear_greed, timeframe,"
        " ema9_1h, ema21_1h, ema9_4h, ema21_4h, notes"
        " FROM signals ORDER BY id DESC LIMIT 500;")
    if not rows: return None

    import html as _h
    from collections import Counter
    now_myt = f"{_myt(datetime.now(timezone.utc)):%d/%m/%y %I:%M%p}"

    # latest snapshot per pair (for the hero cards)
    latest = {}
    for r in rows:                       # already newest-first
        if r["pair"] not in latest: latest[r["pair"]] = r
    fg = next((r.get("fear_greed") for r in rows if r.get("fear_greed")), "—")

    sig_rows   = [r for r in rows if (r.get("signal_type") or "(none)") != "(none)"]
    idle_count = len(rows) - len(sig_rows)

    def pair_card(r):
        rsi  = float(r["rsi_daily"]) if r.get("rsi_daily") else 0
        cls  = "dn" if rsi < 40 else ("ov" if rsi > 60 else "")
        ema  = "▲ above EMA200" if r.get("above_ema200")=="Y" else "▼ below EMA200"
        ecls = "g" if r.get("above_ema200")=="Y" else "r"
        fund = f"{float(r['funding_pct']):+.3f}%/8h" if r.get("funding_pct") is not None else "—"

        def _epx(v):           # EMA price — standardized $X.XX (2dp) for all pairs
            if v is None: return "—"
            return f"${float(v):,.2f}"
        px   = float(r["entry"]) if r.get("entry") else 0
        pxs  = f"${px:,.2f}"
        return (f'<div class="card"><div class="cpair">{_h.escape(r["pair"].replace("-USD",""))}</div>'
                f'<div class="cpx">{pxs}</div>'
                f'<div class="crow">RSI <b class="{cls}">{rsi:.1f}</b></div>'
                f'<div class="crow {ecls}">{ema}</div>'
f'<div class="eblk"><span>1h EMA9</span><b>{_epx(r.get("ema9_1h"))}</b></div>'
                f'<div class="eblk"><span>1h EMA21</span><b>{_epx(r.get("ema21_1h"))}</b></div>'
                f'<div class="eblk"><span>4h EMA9</span><b>{_epx(r.get("ema9_4h"))}</b></div>'
                f'<div class="eblk"><span>4h EMA21</span><b>{_epx(r.get("ema21_4h"))}</b></div>'
                f'<div class="crow dim">fund {fund}</div>'
                f'<div class="crow dim">{_h.escape(r["ts_my"] or "")}</div></div>')

    def sig_card(r):
        side = (r.get("side") or "").upper()
        sc   = "sl" if side=="LONG" else ("ss" if side=="SHORT" else "sn")
        tpct = ""
        try:
            e,s,t = float(r["entry"]), float(r["stop_loss"]), float(r["take_profit"])
            risk=abs(e-s); rew=abs(t-e)
            tpct=f"{rew/risk:.1f}R" if risk else ""
        except Exception: pass
        def px(x):
            return f"${float(x):,.2f}"
        return (f'<div class="sig {sc}"><div class="sh"><b>{_h.escape(r["pair"])}</b> '
                f'<span class="badge">{side or "SIGNAL"}</span>'
                f'<span class="dim"> {_h.escape(r["ts_my"] or "")}</span></div>'
                f'<div class="stype">{_h.escape(r.get("signal_type") or "")} · {_h.escape(r.get("timeframe") or "")} {tpct}</div>'
                f'<div class="sgrid"><div>Entry<br><b>{px(r["entry"]) if r.get("entry") else "—"}</b></div>'
                f'<div>Stop<br><b class="r">{px(r["stop_loss"]) if r.get("stop_loss") else "—"}</b></div>'
                f'<div>Target<br><b class="g">{px(r["take_profit"]) if r.get("take_profit") else "—"}</b></div></div></div>')

    def log_row(r):
        is_sig = (r.get("signal_type") or "(none)") != "(none)"
        cls = ' class="sigrow"' if is_sig else ""
        typ = _h.escape(r.get("signal_type") or "—")
        side= r.get("side") or "—"
        e   = float(r["entry"]) if r.get("entry") else 0
        es  = f"${e:,.2f}" if e else "—"
        rsiv= f'{float(r["rsi_daily"]):.1f}' if r.get("rsi_daily") is not None else "—"
        def _epx_t(v):         # table-cell price — standardized $X.XX (2dp)
            if v is None: return "—"
            return f"${float(v):,.2f}"
        emacells = "".join(
            f'<td class="ema">{_epx_t(r.get(k))}</td>' for k in ("ema9_1h","ema21_1h","ema9_4h","ema21_4h"))
        return (f'<tr{cls}><td class="dim">{_h.escape(r["ts_my"] or "")}</td>'
                f'<td><b>{_h.escape(r["pair"].replace("-USD",""))}</b></td>'
                f'<td>{typ}</td><td>{side}</td><td>{es}</td>'
                f'<td>{rsiv}</td>'
                f'<td>{"▲" if r.get("above_ema200")=="Y" else "▼"}</td>'
                f'{emacells}'
                f'<td>{r.get("fear_greed") or "—"}</td></tr>')

    cards = "".join(pair_card(latest[p]) for p in ["BTC-USD","ETH-USD","AVAX-USD","LINK-USD","XAU-USD"] if p in latest)
    _sc = [sig_card(r) for r in sig_rows[:12]]
    if not _sc:
        sigs = '<div class="dim" style="padding:8px">No signals logged yet — idle scans only.</div>'
    else:
        # newest card always visible; the rest collapse behind a dropdown (default open=false)
        extra = len(_sc) - 1
        if extra > 0:
            sigs = _sc[0] + (
                f'<details class="sigmore"><summary>▸ Show {extra} more signal'
                f'{"" if extra==1 else "s"} ({len(sig_rows)} total)</summary>'
                + "".join(_sc[1:]) + '</details>')
        else:
            sigs = _sc[0]
    logs  = "".join(log_row(r) for r in rows[:60])
    spread_svg = _btc_spread_svg()

    api = DATA_API_URL; jwt = _read_dash_jwt().replace('"','')
    return (f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;600;700&display=swap" rel="stylesheet">
<title>Trade Signals — Neon Dashboard</title>
<style>
:root{{--bg:#0b0e14;--panel:#131722;--line:#232a3d;--tx:#d8dee9;--dim:#6b7590;--g:#2ecc71;--r:#ff5c5c;--a:#f0b90b}}
*{{box-sizing:border-box;margin:0}}body{{background:var(--bg);color:var(--tx);font:14px/1.45 Roboto,-apple-system,Segoe UI,sans-serif;padding:16px;max-width:820px;margin:auto}}
h1{{font-size:19px;display:flex;justify-content:space-between;align-items:baseline}}h1 small{{color:var(--dim);font-weight:400;font-size:12px}}
.top{{display:flex;gap:10px;margin:14px 0}}.stat{{flex:1;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px;text-align:center}}
.stat b{{font-size:20px;display:block}}.stat span{{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.5px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin-bottom:18px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}}
.cpair{{color:var(--a);font-weight:700;letter-spacing:.5px}}.cpx{{font-size:19px;font-weight:600;margin:4px 0}}
.crow{{font-size:12px;color:var(--dim)}}
.eblk{{display:flex;justify-content:space-between;font-size:12px;padding:2.5px 0;border-top:1px solid var(--line)}}
.eblk span{{color:var(--dim)}}.eblk b{{font-weight:600}}.crow b.dn{{color:var(--r)}}.crow b.ov{{color:var(--a)}}.g{{color:var(--g)}}.r{{color:var(--r)}}
h2{{font-size:13px;text-transform:uppercase;letter-spacing:1px;color:var(--dim);margin:18px 0 10px}}
.sig{{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--a);border-radius:10px;padding:12px;margin-bottom:10px}}
.sig.sl{{border-left-color:var(--g)}}.sig.ss{{border-left-color:var(--r)}}
.badge{{background:#232a3d;border-radius:6px;padding:2px 8px;font-size:11px;font-weight:700;margin:0 6px}}
.stype{{color:var(--dim);font-size:12px;margin:4px 0 8px}}
.sgrid{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;text-align:center;font-size:12px;color:var(--dim)}}.sgrid b{{color:var(--tx);font-size:15px}}
table{{width:100%;border-collapse:collapse;background:var(--panel);border-radius:10px;overflow:hidden;font-size:13px}}
th,td{{padding:8px 9px;text-align:left;border-bottom:1px solid var(--line)}}th{{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.5px}}
tr.sigrow td{{background:#16241c}}.dim{{color:var(--dim)}}
.twrap{{overflow-x:auto}}
.sigmore{{margin-top:8px}}
.sigmore>summary{{list-style:none;cursor:pointer;padding:9px 12px;background:var(--panel);border:1px solid var(--line);border-radius:10px;color:var(--dim);font-size:13px}}
.sigmore>summary::-webkit-details-marker{{display:none}}
.sigmore[open]>summary{{color:var(--tx)}}
.sigmore>.sig{{margin-top:8px}}
.spreadbox{{margin:4px 0}}
.dimsel{{background:#131722;color:#d8dee9;border:1px solid #232a3d;border-radius:8px;padding:5px 10px;font-size:13px;margin-left:6px}}
.sbarrow{{display:flex;align-items:center;gap:8px;margin-bottom:8px}}td.ema{{font-size:12px;white-space:nowrap}}
footer{{text-align:center;color:var(--dim);font-size:11px;margin-top:18px}}
</style></head><body>
<h1>⚡ Trade Signals <small>updated {now_myt} MYT · Neon DB</small></h1>
<div class="top">
<div class="stat"><b>{len(rows)}</b><span>rows logged</span></div>
<div class="stat"><b class="g">{len(sig_rows)}</b><span>signals fired</span></div>
<div class="stat"><b>{idle_count}</b><span>idle scans</span></div>
<div class="stat"><b class="{'r' if int(fg)<25 else ('a' if fg!='—' and int(fg)<45 else 'g')}">{fg}</b><span>fear &amp; greed</span></div>
</div>
<h2>Market snapshot — latest per pair</h2>
<div class="grid">{cards}</div>
<h2>BTC momentum — EMA9 vs EMA21 hourly spread (UTC)</h2>{spread_svg}<p class="dim" style="font-size:11px;margin:6px 0 4px">Pick a date to see that day's hourly EMA9−EMA21 difference · green = bullish, red = bearish</p><h2>Fired signals ({len(sig_rows)})</h2>{sigs}
<h2>Full log (newest 60)</h2>
<div class="twrap"><table><tr><th>Time MYT</th><th>Pair</th><th>Type</th><th>Side</th><th>Entry</th><th>RSI</th><th>E200</th><th>1h E9</th><th>1h E21</th><th>4h E9</th><th>4h E21</th><th>F&amp;G</th></tr>{logs}</table></div>
<footer>alexchangbz/trade-signals · data from Neon (trade-signal) · <span id="livestate">live via Data API</span></footer>
<script>
// ---- LIVE FETCH: re-render hero cards + log table straight from the Neon Data API ----
(function(){{
  const API = "{api}";
  const JWT = "{jwt}";
  const PAIRS = ["BTC-USD","ETH-USD","AVAX-USD","LINK-USD","XAU-USD"];
  const COLS = "id,ts_my,pair,signal_type,side,entry,stop_loss,take_profit,rsi_daily,above_ema200,funding_pct,timeframe,ema9_1h,ema21_1h,ema9_4h,ema21_4h";
  const H = {{ "Authorization": "Bearer "+JWT }};
  const fmt = (v,d=2) => v==null||isNaN(v) ? "—" : "$"+Number(v).toLocaleString("en-US",{{minimumFractionDigits:d,maximumFractionDigits:d}});
  async function get(path){{
    const r = await fetch(API+path, {{headers:H}});
    if(!r.ok) throw new Error("HTTP "+r.status);
    return r.json();
  }}
  async function refresh(){{
    try{{
      // latest per pair (order desc, we pick first occurrence of each)
      const rows = await get("/signals?select="+COLS+"&order=id.desc&limit=500");
      if(!rows.length) return;
      const latest={{}}; for(const r of rows){{ if(!(r.pair in latest)) latest[r.pair]=r; }}
      // hero cards
      const grid=document.querySelector(".grid");
      if(grid){{
        let html="";
        for(const p of PAIRS){{
          const r=latest[p]; if(!r) continue;
          const rsi=r.rsi_daily!=null?Number(r.rsi_daily):0;
          const cls=rsi<40?"dn":(rsi>60?"ov":"");
          const above=r.above_ema200==="Y";
          html+='<div class="card"><div class="cpair">'+p.replace("-USD","")+'</div>'
            +'<div class="cpx">'+fmt(r.entry)+'</div>'
            +'<div class="crow">RSI <b class="'+cls+'">'+rsi.toFixed(1)+'</b></div>'
            +'<div class="crow '+(above?"g":"r")+'">'+(above?"▲ above EMA200":"▼ below EMA200")+'</div>'
            +'<div class="eblk"><span>1h EMA9</span><b>'+fmt(r.ema9_1h)+'</b></div>'
            +'<div class="eblk"><span>1h EMA21</span><b>'+fmt(r.ema21_1h)+'</b></div>'
            +'<div class="eblk"><span>4h EMA9</span><b>'+fmt(r.ema9_4h)+'</b></div>'
            +'<div class="eblk"><span>4h EMA21</span><b>'+fmt(r.ema21_4h)+'</b></div>'
            +'<div class="crow dim">fund '+(r.funding_pct!=null?(Number(r.funding_pct)>=0?"+":"")+Number(r.funding_pct).toFixed(3)+"%/8h":"—")+'</div>'
            +'<div class="crow dim">'+(r.ts_my||"")+'</div></div>';
        }}
        grid.innerHTML=html;
      }}
      // log table (newest 60) — replace the <tr> rows after header
      const tbl=document.querySelector(".twrap table");
      if(tbl){{
        let trs="";
        for(const r of rows.slice(0,60)){{
          const isSig=(r.signal_type&&r.signal_type!=="(none)")||false;
          trs+='<tr'+(isSig?' class="sigrow"':'')+'><td class="dim">'+(r.ts_my||"")+'</td>'
            +'<td><b>'+r.pair.replace("-USD","")+'</b></td>'
            +'<td>'+(r.signal_type||"—")+'</td><td>'+(r.side||"—")+'</td>'
            +'<td>'+(r.entry?fmt(r.entry):"—")+'</td>'
            +'<td>'+(r.rsi_daily!=null?Number(r.rsi_daily).toFixed(1):"—")+'</td>'
            +'<td>'+(r.above_ema200==="Y"?"▲":"▼")+'</td>'
            +'<td class="ema">'+fmt(r.ema9_1h)+'</td><td class="ema">'+fmt(r.ema21_1h)+'</td>'
            +'<td class="ema">'+fmt(r.ema9_4h)+'</td><td class="ema">'+fmt(r.ema21_4h)+'</td>'
            +'<td>—</td></tr>';
        }}
        // keep header row, drop old data rows
        const hdr=tbl.querySelector("tr");
        tbl.innerHTML=""; if(hdr) tbl.appendChild(hdr);
        tbl.insertAdjacentHTML("beforeend",trs);
      }}
      // stat counters
      const stats=document.querySelectorAll(".stat b");
      if(stats.length>=3){{
        stats[0].textContent=rows.length;
        let sigs=0; for(const r of rows){{ if(r.signal_type&&r.signal_type!=="(none)") sigs++; }}
        stats[1].textContent=sigs; stats[2].textContent=rows.length-sigs;
      }}
      const ls=document.getElementById("livestate");
      if(ls) ls.textContent="live · "+new Date().toLocaleTimeString();
    }}catch(e){{
      const ls=document.getElementById("livestate");
      if(ls) ls.textContent="snapshot ("+(e.message||"offline")+")";
    }}
  }}
  refresh(); setInterval(refresh, 60000);   // re-fetch every 60s while page is open
}})();
</script>
</body></html>""")

def publish_dashboard():
    """Render + write index.html. Publishing to gh-pages happens in the workflow."""
    try:
        html_txt = build_dashboard_html()
        if not html_txt:
            print("[dash] no rows yet — skipped"); return False
        Path("index.html").write_text(html_txt, encoding="utf-8")
        print(f"[dash] index.html written ({len(html_txt):,} bytes)")
        return True
    except Exception as e:
        print(f"[warn] dashboard build failed ({e})")
        return False


def main():
    dry_run = "--dry-run" in sys.argv
    cfg = load_json(CONFIG_FILE, {})
    user = resolve_credentials(cfg)
    if "--send-test" in sys.argv:
        ok = send_test(user, cfg)
        print(f"[test] delivery {'OK' if ok else 'FAIL'}")
        return
    state = load_json(STATE_FILE, {"positions": {}, "last_alert": {}})
    now = datetime.now(timezone.utc)

    # --- Global crypto Fear & Greed Index (alternative.me), fetched once per run ---
    fg = fetch_fear_greed()
    if fg:
        v, lab = fg["value"], fg["label"]
        fg_line = f"{v} — {lab}"
        print(f"[feargreed] {fg_line}")
    else:
        fg_line = None
    fired_this_run = set()   # one signal per pair per run (cooldown handles cross-run dedup)

    fired = 0
    targets = [(p, "yahoo", p) for p in PAIRS] + [("XAU-USD", "binance", XAU_PROXY["symbol"])]
    for pair, source, _sym in targets:
        try:
            close = fetch_close(pair, "1d")   # daily closes for price/exits (XAU via PAXG)
        except Exception as e:
            print(f"[warn] {pair}: data fetch failed ({e})")
            continue

        # --- Strategy A timeframe scan: daily -> weekly (first TF whose RSI just crossed under ENTRY_TH wins) ---
        rsi_tf = None; last_r = prev_r = float("nan"); above = False
        rsi_hits = []   # collect every TF that has a fresh cross-under, for the board + signal
        for _tf in ("1d", "1wk"):
            try:
                _c = fetch_close(pair, _tf)   # XAU handled inside (PAXG daily/weekly resample)
            except Exception as e:
                print(f"[warn] {pair}: Strategy A {_tf} fetch failed ({e})")
                continue
            if _c is None or len(_c) < 30:
                continue
            _r = rsi(_c)
            _last = float(_r.iloc[-1])
            _prev = float(_r.iloc[-2]) if len(_r) > 1 else float("nan")
            _above = bool(float(_c.iloc[-1]) > float(ema(_c, EMA_TREND).iloc[-1]))
            rsi_hits.append({"tf": _tf, "last_r": _last, "prev_r": _prev, "above": _above})

        # primary TF for board/exits = daily if present else weekly (first available)
        _primary = rsi_hits[0] if rsi_hits else None
        if _primary:
            last_r  = _primary["last_r"]
            prev_r  = _primary["prev_r"]
            above   = _primary["above"]
            rsi_tf  = _primary["tf"].upper()

        # current spot price (from the daily series, or XAU proxy) for entries/exits
        try:
            price = float(close.iloc[-1])
        except Exception:
            price = float(_c.iloc[-1]) if (_c is not None and len(_c)) else 0.0

        # --- Derivatives sentiment overlay (OKX perp funding + OI; crypto pairs only) ---
        deriv = None
        if source != "binance":   # XAU/PAXG is spot-only, no perp funding/OI
            try:
                deriv = fetch_derivatives(pair, state)
            except Exception as e:
                print(f"[warn] {pair}: derivatives fetch failed ({e})")
        deriv_line = _deriv_line(deriv) if deriv else None
        if not dry_run:               # one-line sentiment diagnostic per pair (live runs only)
            print(f"[sentiment] {pair}: {_deriv_line(deriv) if deriv else 'n/a'}")

        # --- STATUS BOARD: every strategy's state this scan, shown on each message ---
        board = []   # list of "emoji  NAME — status_text" rows

        # RSI dip-buy (A): daily + weekly zone/trend state, one line per TF
        def _rsi_state(r_val, abv):
            if r_val != r_val:   return "\u26aa RSI n/a"          # nan guard
            trend = "above EMA200 \u2705" if abv else "below EMA200 \u26a0\ufe0f"
            if r_val < ENTRY_TH:  return f"\U0001F7e9 RSI {r_val:.0f} DIP (<{ENTRY_TH:.0f}), {trend}"
            if r_val > EXIT_TH:   return f"\U0001F534 RSI {r_val:.0f} overbought (>{EXIT_TH:.0f}) \u2014 exit zone"
            return f"\u26aa RSI {r_val:.0f} neutral ({ENTRY_TH:.0f}\u2013{EXIT_TH:.0f}), {trend}"
        for _h in rsi_hits:   # daily then weekly (in scan order)
            board.append(f"{_h['tf'].upper():>4} {_rsi_state(_h['last_r'], _h['above'])}")

        pos = state["positions"].get(pair)          # {"entry_ts","entry_price"}
        last_alert = state["last_alert"].get(pair)  # iso ts of last BUY alert

        def hours_since(iso):
            try:
                return (now - datetime.fromisoformat(iso)).total_seconds() / 3600
            except Exception:
                return 1e9

        # ── MULTI-SIGNAL COLLECTOR ─────────────────────────────────────────────
        # Each strategy evaluates independently and may emit its OWN tagged Telegram
        # message (Option 2). When Luk-lead AND Koenz-breakout agree on direction, the
        # Koenz signal is upgraded to a CONFLUENCE tag (Option 3) for higher conviction.
        signals = []   # list of (header, body_lines)

        def add_signal(header, lines, key, cool_h):
            last_s = state["last_alert"].get(key)
            ok_cool = hours_since(last_s) > cool_h if last_s else True
            if ok_cool:
                signals.append((header, lines))
                return True
            return False

        # --- Strategy A: RSI dip-buy (cross-under ENTRY_TH while above EMA200), daily -> weekly ---
        a_hits = [h for h in rsi_hits if h["prev_r"] >= ENTRY_TH and h["last_r"] < ENTRY_TH and h["above"]]
        if a_hits and pair not in fired_this_run:
            # stop = recent swing low (last 10 daily bars); TP via risk-reward
            _sl = float(np.min([float(x) for x in close.iloc[-10:]])) if len(close) >= 10 else price*0.97
            _tp = _tp_from_stop(price, _sl, "long")
            tfs = "/".join(h["tf"].upper() for h in a_hits)
            best_r = min(a_hits, key=lambda h: h["last_r"])   # lowest RSI across firing TFs
            add_signal("\U0001F5FF TRADE SIGNAL \u2014 RSI DIP-BUY",
                [f"{pair} [{tfs}] \u2014 LONG (dip-buy in uptrend)",
                 f"RSI(14): {best_r['last_r']:.1f} on {best_r['tf'].upper()} (dip zone < {ENTRY_TH:.0f}), above EMA200 OK",
                 f"\U0001F4B2 Entry: {_fmt_px(price)}",
                 f"\U0001F6D1 Stop-loss: {_fmt_px(_sl)} ({(price-_sl)/price*100:.1f}%)",
                 f"\U0001F3AF Take-profit: {_fmt_px(_tp)} (+{(_tp-price)/price*100:.1f}% / {RR_LONG:.0f}R)",
                 f"Exit guidance: RSI > {EXIT_TH:.0f} or hold {MAX_HOLD_H}h"],
                pair, COOLDOWN_H)
            state["last_alert"][pair] = now.isoformat()

        # --- Strategy A exits (only when no new buy fired) ---
        if not signals and pos:
            exit_rsi  = last_r > EXIT_TH
            exit_time = hours_since(pos.get("entry_ts", "")) > MAX_HOLD_H
            chg = (price / pos["entry_price"] - 1) * 100 if pos.get("entry_price") else 0
            if exit_rsi:
                signals.append(("\U0001F5FF TRADE SIGNAL \u2014 EXIT",
                    [f"{pair} @ {price:,.2f}", f"RSI recovered to {last_r:.1f} (> {EXIT_TH:.0f})",
                     f"P&L since entry: {chg:+.2f}%"]))
                del state["positions"][pair]
            elif exit_time:
                signals.append(("\U0001F5FF TRADE SIGNAL \u2014 EXIT (timeout)",
                    [f"{pair} @ {price:,.2f}", f"Held > {MAX_HOLD_H}h, RSI now {last_r:.1f}",
                     f"P&L since entry: {chg:+.2f}%"]))
                del state["positions"][pair]

        # --- Strategy B: Martin Luk pullback-reclaim (multi-TF: 15m/1h/4h) ---
        luk = None; luk_tf = None
        for tf, _tok in MTF_TIMEFRAMES:
            try:
                ohlc = fetch_ohlc_tf(pair, source, tf)
                if ohlc is not None and len(ohlc) >= 60:
                    res = luk_scan(ohlc)
                    if res and res["signal"]:
                        luk = res; luk_tf = tf; break   # first TF that fires wins
            except Exception as e:
                print(f"[warn] {pair}: Luk scan ({tf}) failed ({e})")

        if luk and pair not in fired_this_run:
            _sl = luk["stop"]; _tp = _tp_from_stop(price, _sl, "long", luk_tf)
            lf = add_signal("\U0001F5FF TRADE SIGNAL \u2014 LUK PULLBACK BUY",
                [f"{pair} [{luk_tf}] \u2014 LONG (lead-list pullback reclaim)",
                 f"Lead list OK (9>21>50) + reclaim of rising 9 EMA on {luk_tf}",
                 f"\U0001F4B2 Entry: {_fmt_px(price)}",
                 f"\U0001F6D1 Stop-loss: {_fmt_px(_sl)} ({luk['risk_pct']:.1f}% risk)",
                 f"\U0001F3AF Take-profit: {_fmt_px(_tp)} (+{(_tp-price)/price*100:.1f}% / {RR_LONG:.0f}R)",
                 "Trail below the 9 EMA like Martin Luk"],
                "luk:" + pair, 48)
            if lf: state["last_alert"]["luk:" + pair] = now.isoformat()

        # --- Strategy D: Koenz Elliott-Wave breakout (multi-TF: 15m/1h/4h) ---
        koz = None; koz_tf = None
        for tf, _tok in MTF_TIMEFRAMES:
            try:
                dd_k = fetch_ohlc_tf(pair, source, tf)
                if dd_k is not None and len(dd_k) >= KOENZ_RANGE_LB + 5:
                    res = koenz_scan(dd_k)
                    if res:
                        koz = res; koz_tf = tf; break   # first TF that fires wins
            except Exception as e:
                print(f"[warn] {pair}: Koenz scan ({tf}) failed ({e})")

        confluence = bool(koz and koz["side"] == "long" and luk and luk.get("lead"))
        if koz and pair not in fired_this_run:
            side  = koz["side"]; emoji = "\U0001F7E2" if side == "long" else "\U0001F534"
            hdr   = ("\U0001F525 TRADE SIGNAL \u2014 KOENZ CONFLUENCE (Luk-lead + EW breakout)"
                     if confluence and side == "long"
                     else "\U0001F680 TRADE SIGNAL \u2014 KOENZ BREAKOUT")
            _ep = koz["price"]; _sl = koz["stop"]
            _tp = _tp_from_stop(_ep, _sl, side, koz_tf)
            lines = [f"{emoji} {pair} [{koz_tf}] \u2014 {'LONG' if side=='long' else 'SHORT'} breakout",
                     f"Trigger: {koz['trigger']}" + ("  |  bias=up (range/uptrend)" if side=="long" else "  |  bias=down (wave-3-down)"),
                     f"\U0001F4B2 Entry: {_fmt_px(_ep)}",
                     f"\U0001F6D1 Stop-loss: {_fmt_px(_sl)} ({koz['risk_pct']:.1f}% risk)",
                     f"\U0001F3AF Take-profit: {_fmt_px(_tp)} ({'+' if side=='long' else '-'}{abs(_tp-_ep)/_ep*100:.1f}% / {RR_LONG if side=='long' else RR_SHORT:.1f}R)"]
            if side == "long": lines.append("Wave-count validity OK (not a deep wave-4 trap)")
            kf = add_signal(hdr, lines, "koenz:" + pair, KOENZ_COOLDOWN_H)
            state["last_alert"]["koenz:" + pair] = now.isoformat()

        # --- Strategy C: EW + Fib confluence on liquidity sweeps (multi-TF: 15m/1h/4h) ---
        ewc_res = None; ewc_tf = None
        for tf, _tok in MTF_TIMEFRAMES:
            try:
                dd = fetch_ohlc_tf(pair, source, tf)
                if dd is not None and len(dd) >= 60:
                    res = ewc_scan(dd)
                    if res:
                        ewc_res = res; ewc_tf = tf; break   # first TF that fires wins
            except Exception as e:
                print(f"[warn] {pair}: EW/Fib scan ({tf}) failed ({e})")

        if ewc_res and pair not in fired_this_run:
            side = ewc_res["side"]
            emoji = "\U0001F7E2" if side == "long" else "\U0001F534"
            label = f"LONG (sweep + fib confluence) [{ewc_tf}]" if side == "long" else f"SHORT (impulse fade) [{ewc_tf}]"
            _ep = ewc_res["price"]; _sl = ewc_res["stop"]
            _tp = _tp_from_stop(_ep, _sl, side, ewc_tf)
            lines = [f"{emoji} {pair} \u2014 {label}", f"\U0001F4B2 Entry: {_fmt_px(_ep)}",
                     f"\U0001F6D1 Stop-loss: {_fmt_px(_sl)} ({ewc_res['risk_pct']:.1f}% risk)",
                     f"\U0001F3AF Take-profit: {_fmt_px(_tp)} ({'+' if side=='long' else '-'}{abs(_tp-_ep)/_ep*100:.1f}% / {RR_LONG if side=='long' else RR_SHORT:.1f}R)"]
            if side == "long":
                lines.append(f"retrace {ewc_res['retrace']*100:.0f}% of impulse, {ewc_res['zones']} fib zones")
            add_signal("\U0001F30A TRADE SIGNAL \u2014 EW+FIB", lines, "ewc:" + pair, EWC_COOLDOWN_H)

        # Luk pullback-reclaim (B): fired or idle?
        if luk:
            board.append(f"\U0001F537 Luk [{luk_tf}] {'\u2705 lead-list reclaim' if luk.get('lead') else 'reclaim'} \u2014 signal live")
        else:
            board.append("\u26aa Luk idle (no 9-EMA reclaim this scan)")

        # Koenz EW breakout (D): fired or idle? (+ confluence note)
        if koz:
            _side = "LONG \u2705" if koz["side"] == "long" else "SHORT \U0001F534"
            board.append(f"\U0001F525 Koenz [{koz_tf}] {_side} breakout \u2014 {koz['trigger'][:40]}")
        else:
            board.append("\u26aa Koenz idle (no confirmed breakout)")

        # EW+Fib confluence (C): fired or idle?
        if ewc_res:
            _side = "LONG \u2705" if ewc_res["side"] == "long" else "SHORT \U0001F534"
            board.append(f"\U0001F30A EW+Fib [{ewc_tf}] {_side} sweep-confluence ({ewc_res['zones']} fib zones)")
        else:
            board.append("\u26aa EW+Fib idle (no liquidity-sweep confluence)")

        # Fear & Greed (global, same on every pair) — emoji keyed off the label
        if fg_line:
            _lab = fg["label"].lower()
            if "extreme fear" in _lab:   _e = "\U0001F630"     # 😰
            elif "fear"      in _lab:   _e = "\U0001F626"     # 😨
            elif "greed"     in _lab:   _e = "\U0001F600"  # 😀 greed
            elif "neutral"   in _lab:   _e = "\U0001F610"     # 😐 neutral
            else:                       _e = "\u2753"          # ❓ fallback
            board.append(f"{_e} Fear & Greed {fg['value']} \u2014 {fg['label']}")

        # ── emit every collected signal as its own Telegram message (Option 2) ──
        # Space successive sends a few seconds apart so a multi-signal scan doesn't fire them
        # sub-second back-to-back and trip CallMeBot's rapid-fire throttle (the relay accepts a
        # lone message fine, but consecutive instant calls get 403/500). First send is immediate.
        for _si, (header, lines) in enumerate(signals):
            if deriv_line and "Sentiment:" not in "\n".join(lines):
                lines = list(lines) + [f"\U0001F4CA Sentiment: {deriv_line}"]
            if fg_line and "Fear & Greed:" not in "\n".join(lines):
                lines = list(lines) + [f"\U0001F630 Fear & Greed: {fg_line}"]
            # --- Status board: all strategies' state this scan (skip on EXIT msgs, which already carry F&G/sentiment context) ---
            if "Status Board:" not in "\n".join(lines):
                lines = list(lines) + ["", "\U0001F4CB Status Board \u2014 all strategies:"]
                for row in board:
                    lines.append("  " + row)
            if _si:                      # not the first signal this scan -> let the relay breathe
                time.sleep(5)
            msg = header + "\n" + "\n".join(lines)
            ok = send_notify(msg, user, dry_run)
            tag = header.split("\u2014")[-1].strip() if "\u2014" in header else header
            print(f"[{'ok' if ok else 'FAIL'}] {pair}: {tag}")
            fired += 1

        # ── EMA 9/21 on 1h & 4h for the signal-log (best-effort; None if fetch fails) ──
        tf_emas = {}
        for _tf in ("1h", "4h"):
            try:
                _df = fetch_ohlc_tf(pair, source, _tf)
                if _df is not None and len(_df) >= 30:
                    sfx = "1h" if _tf == "1h" else "4h"
                    tf_emas["e9_" + sfx]  = round(float(ema(_df["close"], LUK_EMA_FAST).iloc[-1]), 6)
                    tf_emas["e21_" + sfx] = round(float(ema(_df["close"], LUK_EMA_MID).iloc[-1]), 6)
            except Exception as _e:
                print(f"[warn] {pair}: {_tf} EMA fetch failed ({_e})")

        # ── SIGNAL LOG: append this pair's row(s) to the Postgres signals table ──
        try:
            log_scan_rows(_log_rows(pair, price, last_r, above, luk, koz, ewc_res,
                                    signals, deriv_line, fg, tf_emas))
        except Exception as _e:
            print(f"[warn] {pair}: signal-log write failed ({_e})")

        # status line when nothing fired
        if not signals:
            kstat = ("koenz=" + koz["side"]) if koz else "koenz=-"
            lstat = "luk=LEAD" if luk and luk.get("lead") else "luk=-"
            print(f"[scan] {pair}: price={price:,.2f} RSI={last_r:.1f} aboveEMA200={'Y' if above else 'N'} pos={'open' if pos else '-'} | {lstat} {kstat}")

    STATE_FILE.write_text(json.dumps(state))
    print(f"\nScanned {len(PAIRS)} pairs. Signals fired: {fired}. Open positions tracked: {len(state['positions'])}")

    # ── DASHBOARD: render index.html from Neon data (publish step pushes to gh-pages) ──
    publish_dashboard()


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary_main()
    else:
        main()

