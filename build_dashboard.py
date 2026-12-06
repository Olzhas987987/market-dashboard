Python
"""
Market Dashboard: сигналы EMA/SMA, TCI (Triple Cross Indicator), тренд, статус рынка.

Запуск:
    pip install yfinance pandas numpy
    python build_dashboard.py            # реальные данные (Yahoo Finance)
    python build_dashboard.py --demo     # демо-данные без интернета
Результат: index.html (template.html должен лежать рядом).
"""
import sys, os, json, datetime as dt
import numpy as np
import pandas as pd

# ---------------- НАСТРОЙКИ ----------------
WATCHLIST = ["SPY", "QQQ", "IWM", "DIA", "UUP", "TLT", "GLD", "USO",
             "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]

SP500_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"

# Резервный список на случай временной недоступности CSV со списком S&P 500
FALLBACK_UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "JPM", "V",
                     "UNH", "XOM", "CVX", "JNJ", "PG", "MA", "HD", "COST", "ABBV", "MRK",
                     "PEP", "KO", "AVGO", "LLY", "WMT", "BAC", "ORCL", "CSCO", "ADBE", "CRM",
                     "NFLX", "AMD", "INTC", "DIS", "MCD", "NKE", "T", "VZ", "PFE", "BA"]

HISTORY = "3y"     # нужно >= ~1.5 года для недельного TCI (PPO 80 недель)
OUT_FILE = "index.html"
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "template.html")


def get_sp500():
    """Загружает актуальный список тикеров S&P 500."""
    try:
        df = pd.read_csv(SP500_CSV_URL)
        tickers = [str(s).strip().replace(".", "-") for s in df["Symbol"].dropna().tolist()]
        return list(dict.fromkeys(tickers)) if len(tickers) > 400 else FALLBACK_UNIVERSE
    except Exception as e:
        print(f"Предупреждение: не удалось загрузить список S&P 500 ({e}), используется резервный список.")
        return FALLBACK_UNIVERSE


# ---------------- ДАННЫЕ ----------------
def load_yahoo(tickers, chunk_size=150):
    import yfinance as yf
    data = {}
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        raw = yf.download(chunk, period=HISTORY, interval="1d", group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
        if len(chunk) == 1:
            t = chunk[0]
            df = raw.dropna()
            if len(df) > 260:
                data[t] = df[["Open", "High", "Low", "Close", "Volume"]]
            continue
        for t in chunk:
            try:
                df = raw[t].dropna()
                if len(df) > 260:
                    data[t] = df[["Open", "High", "Low", "Close", "Volume"]]
            except KeyError:
                pass
    return data


def load_demo(tickers, n=780, seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=dt.date.today(), periods=n)
    data = {}
    for t in tickers:
        drift = rng.normal(0.0003, 0.0006)
        close = 50 * rng.uniform(0.5, 4) * np.exp(np.cumsum(rng.normal(drift, 0.015, n)))
        r = close * rng.uniform(0.005, 0.025, n)
        high, low = close + r * rng.uniform(0, 1, n), close - r * rng.uniform(0, 1, n)
        data[t] = pd.DataFrame({"Open": low + (high - low) * rng.uniform(0, 1, n), "High": high,
                                "Low": low, "Close": close,
                                "Volume": rng.integers(200_000, 50_000_000, n)}, index=idx)
    return data


# ---------------- ИНДИКАТОРЫ ----------------
def macd(close):
    line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = line.ewm(span=9, adjust=False).mean()
    return line, signal, line - signal


def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def ppo(close, fast, slow):
    ef = close.ewm(span=fast, adjust=False).mean()
    es = close.ewm(span=slow, adjust=False).mean()
    return (ef - es) / es * 100


def tci(df):
    """Triple Cross Indicator:
       1) гистограмма MACD(12,26,9) выше/ниже нуля
       2) гибридный RSI = RSI(13) - RSI(65) выше/ниже нуля
       3) гибридный PPO = PPO(12,26) - PPO(55,80) выше/ниже нуля
       Сигнал: +1 (TCI+) если все три бычьи, -1 (TCI-) если все три медвежьи, иначе 0.
       Также возвращает «силу» 0..3 — сколько компонентов бычьи (для рейтинга)."""
    c = df["Close"]
    _, _, hist = macd(c)
    hyb_rsi = rsi(c, 13) - rsi(c, 65)
    hyb_ppo = ppo(c, 12, 26) - ppo(c, 55, 80)
    bull = (hist > 0) & (hyb_rsi > 0) & (hyb_ppo > 0)
    bear = (hist < 0) & (hyb_rsi < 0) & (hyb_ppo < 0)
    sig = pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=c.index)
    strength = (hist > 0).astype(int) + (hyb_rsi > 0).astype(int) + (hyb_ppo > 0).astype(int)
    return sig, strength, hyb_rsi + hyb_ppo


def weekly(df):
    return df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                    "Close": "last", "Volume": "sum"}).dropna()


def analyse(t, df):
    c = df["Close"]
    ema5, ema20, ema50 = (c.ewm(span=s, adjust=False).mean() for s in (5, 20, 50))
    sma20, sma50, sma100, sma200 = (c.rolling(s).mean() for s in (20, 50, 100, 200))
    td, td_str, td_mom = tci(df)
    tw, _, _ = tci(weekly(df))
    m_line, m_sig, m_hist = macd(c)
    w = weekly(df)["Close"]
    hi52, lo52 = c.rolling(252, min_periods=200).max(), c.rolling(252, min_periods=200).min()
    pos52 = (c - lo52) / (hi52 - lo52).replace(0, np.nan)

    def chg(n):
        return float(c.iloc[-1] / c.iloc[-1 - n] - 1) * 100 if len(c) > n else 0.0

    def trend(close, fast, slow):
        if close > fast > slow: return "sun"
        if close < fast < slow: return "rain"
        return "cloud"

    # Ранг TCI: сначала сила (0..3), внутри — величина гибридных осцилляторов
    tci_rank_val = (td_str * 1000 + td_mom.clip(-999, 999)).fillna(-1e6)
    return {
        "symbol": t,
        "price": round(float(c.iloc[-1]), 2), "chg_d": round(chg(1), 2),
        "volume": int(df["Volume"].iloc[-1]),
        "ema5_20": bool(ema5.iloc[-1] > ema20.iloc[-1]),
        "ema20_50": bool(ema20.iloc[-1] > ema50.iloc[-1]),
        "sma20_100": bool(sma20.iloc[-1] > sma100.iloc[-1]),
        "sma50_200": bool(sma50.iloc[-1] > sma200.iloc[-1]),
        "above50": bool(c.iloc[-1] > sma50.iloc[-1]),
        "above200": bool(c.iloc[-1] > sma200.iloc[-1]),
        "tci_d": int(td.iloc[-1]), "tci_w": int(tw.iloc[-1]),
        "tci_hist": tci_rank_val.tolist(),
        "trend_d": trend(c.iloc[-1], sma50.iloc[-1], sma200.iloc[-1]),
        "trend_w": trend(w.iloc[-1], w.rolling(10).mean().iloc[-1], w.rolling(40).mean().iloc[-1]),
        "week": round(chg(5), 2), "month": round(chg(21), 2),
        "adv": bool(c.iloc[-1] > c.iloc[-2]),
        "new_hi": bool(c.iloc[-1] >= hi52.iloc[-1]), "new_lo": bool(c.iloc[-1] <= lo52.iloc[-1]),
        "macd_up": bool(m_line.iloc[-1] > m_sig.iloc[-1]),
        "macd_pos": bool(m_line.iloc[-1] > 0),
        "hist_up": bool(m_hist.iloc[-1] > m_hist.iloc[-2]),
        "pos52_hist": pos52.fillna(-1).tolist(),
        "pos52": float(pos52.iloc[-1]) if pd.notna(pos52.iloc[-1]) else 0.5,
    }


# ---------------- ШИРИНА РЫНКА ----------------
def breadth(rows):
    def pair(key, neg=None):
        up = sum(r[key] for r in rows)
        down = sum((r[neg] if neg else not r[key]) for r in rows)
        return [int(up), int(down)]
    b = {
        "Div. MACD": pair("macd_up"),
        "Advancing/Declining": pair("adv"),
        "New 52-High/Low": pair("new_hi", "new_lo"),
        "MACD Histogram": pair("hist_up"),
        "MACD Line": pair("macd_pos"),
        "EMA 5x20 Above/Below": pair("ema5_20"),
        "EMA 20x50 Above/Below": pair("ema20_50"),
        "SMA 20x100 Above/Below": pair("sma20_100"),
        "SMA50 Above/Below": pair("above50"),
        "SMA200 Above/Below": pair("above200"),
        "SMA 50x200 Above/Below": pair("sma50_200"),
    }
    keys = [k for k in b if k != "New 52-High/Low"]          # 10 показателей
    bulls = sum(1 for k in keys if b[k][0] > b[k][1])
    score = bulls - (len(keys) - bulls)                       # от -10 до +10
    b["Status"] = [bulls, len(keys) - bulls]
    tci_plus = sum(r["tci_d"] == 1 for r in rows)
    tci_minus = sum(r["tci_d"] == -1 for r in rows)
    tci_pos = (tci_plus - tci_minus) / len(rows) / 2 + 0.5     # 0 = все TCI-, 1 = все TCI+
    pos_avg = float(np.mean([r["pos52"] for r in rows]))
    return b, score, tci_pos, pos_avg, [tci_plus, len(rows) - tci_plus - tci_minus, tci_minus]


def rank_table(rows, key):
    def ranks(off):
        vals = {r["symbol"]: r[key][-1 - off] for r in rows}
        order = sorted(vals, key=lambda s: -vals[s])
        return {s: i + 1 for i, s in enumerate(order)}
    now, d, w, m = ranks(0), ranks(1), ranks(5), ranks(21)
    return sorted([{"symbol": s, "pos": p, "day": d[s] - p, "week": w[s] - p, "month": m[s] - p}
                   for s, p in now.items()], key=lambda x: x["pos"])


def main():
    demo = "--demo" in sys.argv
    sp500_tickers = get_sp500()
    all_t = list(dict.fromkeys(WATCHLIST + sp500_tickers))
    data = load_demo(all_t) if demo else load_yahoo(all_t)
    rows = {t: analyse(t, df) for t, df in data.items()}
    watch = [rows[t] for t in WATCHLIST if t in rows]
    sp500_rows = [rows[t] for t in sp500_tickers if t in rows]
    b, score, tci_pos, pos_avg, tci_counts = breadth(sp500_rows)
    sectors = [rows[t] for t in WATCHLIST if t.startswith("XL") and t in rows]
    rank_tci, rank_52 = rank_table(sectors, "tci_hist"), rank_table(sectors, "pos52_hist")
    for r in rows.values():
        r.pop("tci_hist"); r.pop("pos52_hist")
    asof = max(df.index[-1] for df in data.values()).strftime("%d.%m.%y")
    status = "бычий" if score > 0 else "медвежий" if score < 0 else "нейтральный"
    payload = json.dumps({"watch": watch, "breadth": b, "score": score, "status": status,
                          "tci_pos": tci_pos, "tci_counts": tci_counts, "pos_avg": pos_avg,
                          "rank_tci": rank_tci, "rank_52": rank_52, "asof": asof}, ensure_ascii=False)
    with open(TEMPLATE, encoding="utf-8") as f:
        html = f.read().replace("/*__DATA__*/null", payload)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Готово: {OUT_FILE} | статус: {score:+d} | TCI+/0/-: {tci_counts} | S&P 500 акций: {len(sp500_rows)}")


if __name__ == "__main__":
    main()
