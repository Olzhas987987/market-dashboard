"""
Market Dashboard: сигналы EMA/SMA, TCI (Triple Cross Indicator), тренд, статус рынка и торговые уровни.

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

WATCH_NAMES = {
    "SPY": "S&P 500",
    "QQQ": "Nasdaq 100",
    "IWM": "Russell 2000",
    "DIA": "Dow Jones",
    "UUP": "Индекс доллара США",
    "TLT": "Гособлигации США 20+ лет",
    "GLD": "Золото",
    "USO": "Нефть WTI",
    "XLB": "Сырьё и материалы",
    "XLC": "Коммуникации",
    "XLE": "Энергетика",
    "XLF": "Финансы",
    "XLI": "Промышленность",
    "XLK": "Технологии",
    "XLP": "Товары 1-й необходимости",
    "XLRE": "Недвижимость",
    "XLU": "Коммунальные услуги",
    "XLV": "Здравоохранение",
    "XLY": "Потреб. товары (циклич.)",
}

SP500_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"

SECTOR_TO_ETF = {
    "Materials": "XLB",
    "Communication Services": "XLC",
    "Energy": "XLE",
    "Financials": "XLF",
    "Industrials": "XLI",
    "Information Technology": "XLK",
    "Consumer Staples": "XLP",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
    "Health Care": "XLV",
    "Consumer Discretionary": "XLY",
}

FALLBACK_UNIVERSE = {
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK", "AMZN": "XLY", "GOOGL": "XLC",
    "META": "XLC", "TSLA": "XLY", "BRK-B": "XLF", "JPM": "XLF", "V": "XLF",
    "UNH": "XLV", "XOM": "XLE", "CVX": "XLE", "JNJ": "XLV", "PG": "XLP",
    "MA": "XLF", "HD": "XLY", "COST": "XLP", "ABBV": "XLV", "MRK": "XLV",
    "PEP": "XLP", "KO": "XLP", "AVGO": "XLK", "LLY": "XLV", "WMT": "XLP",
    "BAC": "XLF", "ORCL": "XLK", "CSCO": "XLK", "ADBE": "XLK", "CRM": "XLK",
    "NFLX": "XLC", "AMD": "XLK", "INTC": "XLK", "DIS": "XLC", "MCD": "XLY",
    "NKE": "XLY", "T": "XLC", "VZ": "XLC", "PFE": "XLV", "BA": "XLI",
}

HISTORY = "3y"     # нужно >= ~1.5 года для недельного TCI (PPO 80 недель)
OUT_FILE = "index.html"
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "template.html")


def get_sp500():
    """Загружает актуальный список тикеров S&P 500 и их сектора."""
    try:
        df = pd.read_csv(SP500_CSV_URL)
        mapping = {}
        for _, row in df.dropna(subset=["Symbol"]).iterrows():
            sym = str(row["Symbol"]).strip().replace(".", "-")
            sec = str(row.get("GICS Sector", "")).strip()
            mapping[sym] = SECTOR_TO_ETF.get(sec, "")
        return mapping if len(mapping) > 400 else FALLBACK_UNIVERSE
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


def atr(df, n=14):
    h, l, c = df["High"], df["Low"], df["Close"].shift(1)
    tr = pd.concat([(h - l), (h - c).abs(), (l - c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def tci(df):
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


def analyse(t, df, sector=""):
    c = df["Close"]
    ema5, ema20, ema50 = (c.ewm(span=s, adjust=False).mean() for s in (5, 20, 50))
    sma20, sma50, sma100, sma200 = (c.rolling(s).mean() for s in (20, 50, 100, 200))
    td, td_str, td_mom = tci(df)
    w_df = weekly(df)
    tw, _, _ = tci(w_df)
    m_line, m_sig, m_hist = macd(c)
    w = w_df["Close"]
    hi52, lo52 = c.rolling(252, min_periods=200).max(), c.rolling(252, min_periods=200).min()
    pos52 = (c - lo52) / (hi52 - lo52).replace(0, np.nan)
    atr14 = float(atr(df, 14).iloc[-1])

    def chg(n):
        return float(c.iloc[-1] / c.iloc[-1 - n] - 1) * 100 if len(c) > n else 0.0

    def trend(close, fast, slow):
        if close > fast > slow: return "sun"
        if close < fast < slow: return "rain"
        return "cloud"

    last_close = float(c.iloc[-1])
    last_high = float(df["High"].iloc[-1])
    entry = round(last_high + 0.05 * atr14, 2)
    stop = round(entry - 1.5 * atr14, 2)
    target = round(entry + 3.0 * atr14, 2)

    tci_rank_val = (td_str * 1000 + td_mom.clip(-999, 999)).fillna(-1e6)
    return {
        "symbol": t,
        "name": WATCH_NAMES.get(t, ""),
        "sector": sector,
        "price": round(last_close, 2), "chg_d": round(chg(1), 2),
        "volume": int(df["Volume"].iloc[-1]),
        "atr": round(atr14, 2),
        "entry": entry,
        "stop": stop,
        "target": target,
        "ema5_20": bool(ema5.iloc[-1] > ema20.iloc[-1]),
        "ema20_50": bool(ema20.iloc[-1] > ema50.iloc[-1]),
        "sma20_100": bool(sma20.iloc[-1] > sma100.iloc[-1]),
        "sma50_200": bool(sma50.iloc[-1] > sma200.iloc[-1]),
        "ma_vals": {
            "ema5": round(float(ema5.iloc[-1]), 2),
            "ema20": round(float(ema20.iloc[-1]), 2),
            "ema50": round(float(ema50.iloc[-1]), 2),
            "sma20": round(float(sma20.iloc[-1]), 2),
            "sma50": round(float(sma50.iloc[-1]), 2),
            "sma100": round(float(sma100.iloc[-1]), 2),
            "sma200": round(float(sma200.iloc[-1]), 2),
        },
        "hi52": round(float(hi52.iloc[-1]), 2),
        "lo52": round(float(lo52.iloc[-1]), 2),
        "above50": bool(last_close > sma50.iloc[-1]),
        "above200": bool(last_close > sma200.iloc[-1]),
        "tci_d": int(td.iloc[-1]), "tci_w": int(tw.iloc[-1]),
        "tci_score": float(tci_rank_val.iloc[-1]),
        "tci_hist": tci_rank_val.tolist(),
        "trend_d": trend(last_close, sma50.iloc[-1], sma200.iloc[-1]),
        "trend_w": trend(w.iloc[-1], w.rolling(10).mean().iloc[-1], w.rolling(40).mean().iloc[-1]),
        "week": round(chg(5), 2), "month": round(chg(21), 2),
        "adv": bool(last_close > c.iloc[-2]),
        "new_hi": bool(last_close >= hi52.iloc[-1]), "new_lo": bool(last_close <= lo52.iloc[-1]),
        "macd_up": bool(m_line.iloc[-1] > m_sig.iloc[-1]),
        "macd_pos": bool(m_line.iloc[-1] > 0),
        "hist_up": bool(m_hist.iloc[-1] > m_hist.iloc[-2]),
        "pos52_hist": pos52.fillna(-1).tolist(),
        "pos52": float(pos52.iloc[-1]) if pd.notna(pos52.iloc[-1]) else 0.5,
    }


def build_weekly_chart_data(df, bars=95):
    """Формирует недельные свечи, скользящие средние и уровни поддержки для графика идеи."""
    w = weekly(df).copy()
    w["ema20"] = w["Close"].ewm(span=20, adjust=False).mean()
    w["sma50"] = w["Close"].rolling(50).mean()
    # Недельная SMA 40 соответствует дневной SMA 200
    w["sma200d"] = w["Close"].rolling(40).mean()

    tail = w.tail(bars)
    candles = []
    for idx, row in tail.iterrows():
        candles.append({
            "d": idx.strftime("%d.%m.%y"),
            "o": round(float(row["Open"]), 2),
            "h": round(float(row["High"]), 2),
            "l": round(float(row["Low"]), 2),
            "c": round(float(row["Close"]), 2),
            "e20": round(float(row["ema20"]), 2) if pd.notna(row["ema20"]) else None,
            "s50": round(float(row["sma50"]), 2) if pd.notna(row["sma50"]) else None,
            "s200": round(float(row["sma200d"]), 2) if pd.notna(row["sma200d"]) else None,
        })

    # Уровни поддержки на недельном графике (минимумы за 6, 16 и 52 недели)
    recent_6 = round(float(w["Low"].tail(6).min()), 2)
    recent_16 = round(float(w["Low"].tail(16).min()), 2)
    recent_52 = round(float(w["Low"].tail(52).min()), 2)
    res_16 = round(float(w["High"].tail(16).max()), 2)

    return {
        "candles": candles,
        "sup1": recent_6,
        "sup2": recent_16,
        "sup52": recent_52,
        "res1": res_16,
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
    keys = [k for k in b if k != "New 52-High/Low"]
    bulls = sum(1 for k in keys if b[k][0] > b[k][1])
    score = bulls - (len(keys) - bulls)
    b["Status"] = [bulls, len(keys) - bulls]
    tci_plus = sum(r["tci_d"] == 1 for r in rows)
    tci_minus = sum(r["tci_d"] == -1 for r in rows)
    tci_pos = (tci_plus - tci_minus) / len(rows) / 2 + 0.5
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


def pick_ideas(sp500_rows, raw_data, rank_tci, limit=15):
    """Отбирает акции в устойчивом аптренде с бычьим сигналом и прикрепляет недельный график."""
    sec_pos = {r["symbol"]: r["pos"] for r in rank_tci}
    candidates = []
    for r in sp500_rows:
        if r["entry"] <= r["stop"] or r["atr"] <= 0:
            continue
        in_uptrend = r["above50"] and r["above200"] and r["sma50_200"] and r["trend_w"] == "sun"
        has_signal = (r["tci_d"] == 1) or (r["ema5_20"] and r["adv"] and r["hist_up"])
        if in_uptrend and has_signal:
            s_rank = sec_pos.get(r["sector"], 99)
            candidates.append((s_rank, -r["tci_score"], r))
    candidates.sort(key=lambda x: (x[0], x[1]))
    ideas = []
    for s_rank, _, r in candidates[:limit]:
        chart = build_weekly_chart_data(raw_data[r["symbol"]], bars=95)
        ideas.append({
            "symbol": r["symbol"],
            "sector": r["sector"] or "-",
            "sec_rank": s_rank if s_rank < 99 else "-",
            "price": r["price"],
            "chg_d": r["chg_d"],
            "tci_d": r["tci_d"],
            "tci_w": r["tci_w"],
            "atr": r["atr"],
            "entry": r["entry"],
            "stop": r["stop"],
            "target": r["target"],
            "ema5_20": r["ema5_20"],
            "ema20_50": r["ema20_50"],
            "sma20_100": r["sma20_100"],
            "sma50_200": r["sma50_200"],
            "ma_vals": r["ma_vals"],
            "hi52": r["hi52"],
            "lo52": r["lo52"],
            "chart": chart,
        })
    return ideas


def main():
    demo = "--demo" in sys.argv
    sp500_map = get_sp500()
    sp500_tickers = list(sp500_map.keys())
    all_t = list(dict.fromkeys(WATCHLIST + sp500_tickers))
    data = load_demo(all_t) if demo else load_yahoo(all_t)
    rows = {t: analyse(t, df, sp500_map.get(t, "")) for t, df in data.items()}
    sectors = [rows[t] for t in WATCHLIST if t.startswith("XL") and t in rows]
    rank_tci, rank_52 = rank_table(sectors, "tci_hist"), rank_table(sectors, "pos52_hist")
    sec_pos = {r["symbol"]: r["pos"] for r in rank_tci}
    watch = []
    for t in WATCHLIST:
        if t in rows:
            item = dict(rows[t])
            item["sec_rank"] = sec_pos.get(t, 99)
            watch.append(item)
    sp500_rows = [rows[t] for t in sp500_tickers if t in rows]
    b, score, tci_pos, pos_avg, tci_counts = breadth(sp500_rows)
    ideas = pick_ideas(sp500_rows, data, rank_tci, limit=15)
    for r in watch:
        r.pop("tci_hist", None); r.pop("pos52_hist", None)
    for r in rows.values():
        r.pop("tci_hist", None); r.pop("pos52_hist", None)
    asof = max(df.index[-1] for df in data.values()).strftime("%d.%m.%y")
    status = "бычий" if score > 0 else "медвежий" if score < 0 else "нейтральный"
    payload = json.dumps({"watch": watch, "breadth": b, "score": score, "status": status,
                          "tci_pos": tci_pos, "tci_counts": tci_counts, "pos_avg": pos_avg,
                          "rank_tci": rank_tci, "rank_52": rank_52, "ideas": ideas,
                          "asof": asof}, ensure_ascii=False)
    with open(TEMPLATE, encoding="utf-8") as f:
        html = f.read().replace("/*__DATA__*/null", payload)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Готово: {OUT_FILE} | статус: {score:+d} | TCI+/0/-: {tci_counts} | S&P 500: {len(sp500_rows)} | идей: {len(ideas)}")


if __name__ == "__main__":
    main()
