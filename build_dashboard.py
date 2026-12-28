"""
Market Dashboard: сигналы EMA/SMA, TCI (Triple Cross Indicator), SCTR, тренд, объёмы, фигуры ТА,
календарь отчётов (Earnings), историческая «машина времени» и дневные/недельные графики.

Запуск:
    pip install yfinance pandas numpy
    python build_dashboard.py            # реальные данные (Yahoo Finance)
    python build_dashboard.py --demo     # демо-данные без интернета
Результат: index.html (template.html должен лежать рядом).
"""
import sys, os, json, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import numpy as np
import pandas as pd

# ---------------- НАСТРОЙКИ ----------------
# Фильтры качества для «Идей на покупку»
MIN_SCTR = 65.0                # минимальный рейтинг силы SCTR (0–99.9)
MAX_EMA20_EXT = 0.06           # макс. отрыв цены вверх от EMA 20 (+6%)
MAX_PER_SECTOR = 3             # не более 3 акций из одного сектора в топе
EXCLUDE_NEAR_EARNINGS = False  # True — вырезать отчёты <= 7 дн. ещё на этапе Python

# Классы акций одной компании (в топ попадёт только один тикер — с лучшим RVOL/SCTR)
SHARE_CLASS_GROUPS = {
    "FOXA": "FOX", "FOX": "FOX",
    "GOOGL": "GOOG", "GOOG": "GOOG",
    "NWSA": "NWS", "NWS": "NWS",
    "BRK-A": "BRK", "BRK-B": "BRK",
    "LEN": "LEN", "LEN-B": "LEN",
    "BF-A": "BF", "BF-B": "BF",
}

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

HISTORY = "3y"
MAX_SNAPSHOTS = 380
OUT_FILE = "index.html"
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "template.html")

MCAP_CACHE = {}
EARNINGS_CACHE = {}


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


def get_market_cap(symbol, demo=False):
    """Возвращает рыночную капитализацию в долларах США (с кэшированием)."""
    if symbol in MCAP_CACHE:
        return MCAP_CACHE[symbol]
    if demo:
        rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
        val = float(rng.choice([4.5e9, 8.2e9, 18.5e9, 42.0e9, 115.0e9]))
        MCAP_CACHE[symbol] = val
        return val
    try:
        import yfinance as yf
        tk = yf.Ticker(symbol)
        mcap = tk.fast_info.get("marketCap")
        if mcap and mcap > 0:
            MCAP_CACHE[symbol] = float(mcap)
            return MCAP_CACHE[symbol]
        info_cap = tk.info.get("marketCap")
        val = float(info_cap) if info_cap and info_cap > 0 else 0.0
        MCAP_CACHE[symbol] = val
        return val
    except Exception:
        MCAP_CACHE[symbol] = 0.0
        return 0.0


def fetch_earnings_dates_for_symbol(symbol, demo=False):
    """Возвращает отсортированный список ISO-дат квартальных отчётов по тикеру."""
    if symbol in EARNINGS_CACHE:
        return EARNINGS_CACHE[symbol]
    if demo:
        rng = np.random.default_rng(abs(hash(symbol + "_earn")) % (2**32))
        offset = int(rng.integers(3, 85))
        base = dt.date.today()
        dates = sorted([(base + dt.timedelta(days=offset - 91 * k)).strftime("%Y-%m-%d") for k in range(-1, 6)])
        EARNINGS_CACHE[symbol] = dates
        return dates

    dates_set = set()
    try:
        import yfinance as yf
        tk = yf.Ticker(symbol)
        ed = tk.get_earnings_dates(limit=10)
        if ed is not None and not ed.empty:
            for idx in ed.index:
                dates_set.add(pd.Timestamp(idx).strftime("%Y-%m-%d"))
    except Exception:
        pass

    if not dates_set:
        try:
            import yfinance as yf
            tk = yf.Ticker(symbol)
            cal = tk.calendar
            if isinstance(cal, dict) and "Earnings Date" in cal:
                for d_item in cal["Earnings Date"]:
                    dates_set.add(pd.Timestamp(d_item).strftime("%Y-%m-%d"))
        except Exception:
            pass

    res = sorted(dates_set)
    EARNINGS_CACHE[symbol] = res
    return res


def preload_all_earnings(tickers, demo=False):
    """Параллельно загружает календарь отчётов для списка акций S&P 500."""
    if demo:
        for t in tickers:
            fetch_earnings_dates_for_symbol(t, demo=True)
        return
    print(f"Загрузка календаря квартальных отчётов ({len(tickers)} тикеров)...")
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda s: fetch_earnings_dates_for_symbol(s, demo=False), tickers))


def get_next_earnings_info(symbol, asof_date):
    """Возвращает ближайшую дату отчёта >= asof_date и число торговых дней до него."""
    e_dates = EARNINGS_CACHE.get(symbol, [])
    if not e_dates:
        return None, None
    asof_iso = asof_date.strftime("%Y-%m-%d")
    for d_iso in e_dates:
        if d_iso >= asof_iso:
            target_d = dt.date.fromisoformat(d_iso)
            base_d = asof_date.date() if hasattr(asof_date, "date") else asof_date
            bdays = int(np.busday_count(base_d.isoformat(), target_d.isoformat()))
            return d_iso, max(0, bdays)
    return None, None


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


def cmf(df, n=20):
    """Chaikin Money Flow (денежный поток Чайкина) за n дней."""
    hl = (df["High"] - df["Low"]).replace(0, np.nan)
    mf_mult = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / hl
    mf_vol = mf_mult.fillna(0) * df["Volume"]
    vol_sum = df["Volume"].rolling(n).sum().replace(0, np.nan)
    return mf_vol.rolling(n).sum() / vol_sum


def sctr_raw_series(close):
    """Вектор сырого балла StockCharts Technical Rank (SCTR) по всей истории."""
    ema200 = close.ewm(span=200, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    lt_ema = ((close - ema200) / ema200.replace(0, np.nan)) * 100
    lt_roc = ((close / close.shift(126)) - 1) * 100
    mt_ema = ((close - ema50) / ema50.replace(0, np.nan)) * 100
    mt_roc = ((close / close.shift(21)) - 1) * 100
    st_rsi = rsi(close, 14).fillna(50.0)

    ppo_line = ppo(close, 12, 26)
    ppo_hist = ppo_line - ppo_line.ewm(span=9, adjust=False).mean()
    ppo_slope = (ppo_hist - ppo_hist.shift(3)) / 3.0
    st_ppo = (50.0 + ppo_slope * 25.0).clip(0.0, 100.0).fillna(50.0)

    raw = 0.30 * lt_ema + 0.30 * lt_roc + 0.15 * mt_ema + 0.15 * mt_roc + 0.05 * st_rsi + 0.05 * st_ppo
    return raw.fillna(0.0)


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


# ---------------- РАСПОЗНАВАНИЕ ФИГУР ТА ----------------
def detect_patterns(df_slice):
    df_clean = df_slice.dropna(subset=["Close", "High", "Low", "Volume"])
    patterns = []
    if len(df_clean) < 140:
        return patterns

    close = df_clean["Close"].to_numpy()
    high = df_clean["High"].to_numpy()
    low = df_clean["Low"].to_numpy()
    vol = df_clean["Volume"].to_numpy()
    cur = close[-1]
    if cur <= 0:
        return patterns

    # 1. VCP (Volatility Contraction Pattern)
    w1_rng = (high[-30:-15].max() - low[-30:-15].min()) / cur
    w2_rng = (high[-15:-5].max() - low[-15:-5].min()) / cur
    w3_rng = (high[-5:].max() - low[-5:].min()) / cur
    vol_dry = vol[-5:].mean() < vol[-30:-5].mean() * 0.92
    near_high = cur >= high[-30:].max() * 0.955
    if (w1_rng > w2_rng * 1.15) and (w2_rng > w3_rng * 1.1) and (w3_rng < 0.065) and near_high and vol_dry:
        patterns.append({"code": "VCP", "short": "VCP", "name": "Сжатие волатильности (VCP)"})

    # 2. Cup & Handle (Чашка с ручкой)
    win = df_clean.iloc[-130:]
    h_arr, l_arr, v_arr = win["High"].to_numpy(), win["Low"].to_numpy(), win["Volume"].to_numpy()
    left_peak_idx = int(np.argmax(h_arr[:45]))
    left_rim = h_arr[left_peak_idx]
    if left_peak_idx < 35 and left_rim > 0:
        cup_slice_l = l_arr[left_peak_idx + 5:-12]
        if len(cup_slice_l) >= 20:
            bottom_rel = int(np.argmin(cup_slice_l))
            bottom_idx = left_peak_idx + 5 + bottom_rel
            cup_low = l_arr[bottom_idx]
            depth = (left_rim - cup_low) / left_rim
            right_rim = h_arr[bottom_idx + 5:-4].max() if bottom_idx + 5 < len(h_arr) - 4 else 0
            handle_low = l_arr[-12:].min()
            handle_depth = (right_rim - handle_low) / right_rim if right_rim > 0 else 1
            rim_match = abs(left_rim - right_rim) / left_rim <= 0.045
            handle_vol_low = v_arr[-10:].mean() < v_arr[left_peak_idx:bottom_idx + 1].mean()
            if (0.12 <= depth <= 0.35) and rim_match and (0.02 <= handle_depth <= 0.12) and (cur >= right_rim * 0.94) and handle_vol_low:
                patterns.append({"code": "Cup&Handle", "short": "Чашка", "name": "Чашка с ручкой"})

    # 3. Double Bottom (Двойное дно W)
    sub = df_clean.iloc[-90:]
    sl, sh = sub["Low"].to_numpy(), sub["High"].to_numpy()
    mid = len(sl) // 2
    idx1 = int(np.argmin(sl[:mid - 5]))
    idx2 = mid + 5 + int(np.argmin(sl[mid + 5:-5])) if mid + 5 < len(sl) - 5 else -1
    if idx2 > idx1 + 12:
        l1, l2 = sl[idx1], sl[idx2]
        neckline = sh[idx1:idx2].max()
        if min(l1, l2) > 0 and neckline > 0:
            lows_similar = abs(l1 - l2) / min(l1, l2) <= 0.04
            w_height = (neckline - min(l1, l2)) / neckline
            if lows_similar and (w_height >= 0.08) and (neckline * 0.94 <= cur <= neckline * 1.04):
                patterns.append({"code": "DoubleBottom", "short": "Дв. дно", "name": "Двойное дно (W)"})

    # 4. Ascending Triangle (Восходящий треугольник)
    t_sub = df_clean.iloc[-60:]
    th, tl = t_sub["High"].to_numpy(), t_sub["Low"].to_numpy()
    res_lvl = th.max()
    touches = int(np.sum(th >= res_lvl * 0.985))
    l_part1, l_part2, l_part3 = tl[:20].min(), tl[20:40].min(), tl[40:].min()
    if (touches >= 3) and (l_part3 > l_part2 > l_part1) and (cur >= res_lvl * 0.965):
        patterns.append({"code": "AscTriangle", "short": "Треуг-к", "name": "Восходящий треугольник"})

    return patterns

def detect_reversal(st, i):
    """
    Проверяет 5 сигналов разворота строго на индекс торгового дня i.
    Возвращает словарь:
      {"dir": "up" | "down" | None, "score": int, "signals": [str, ...]}
    Значок выводится при совпадении минимум 3 из 5 сигналов.
    """
    if i < 40:
        return {"dir": None, "score": 0, "signals": []}

    close = st["close"]
    high = st["high"]
    low = st["low"]
    op = st["df"]["Open"].to_numpy()
    rvol = st["rvol"]
    cmf = st["cmf"]
    m_hist = st["m_hist"]
    ema5 = st["ema5"]
    ema20 = st["ema20"]
    sma50 = st["sma50"]
    sma200 = st["sma200"]

    c_now = float(close[i])
    o_now = float(op[i])
    h_now = float(high[i])
    l_now = float(low[i])
    if np.isnan(c_now) or np.isnan(o_now) or np.isnan(h_now) or np.isnan(l_now):
        return {"dir": None, "score": 0, "signals": []}

    # --- 1. Дивергенция цены и гистограммы MACD (последние 10 дн. vs предыдущие 20 дн.) ---
    l_prev = float(np.nanmin(low[i - 30:i - 10]))
    l_rec = float(np.nanmin(low[i - 10:i + 1]))
    h_prev_hist_l = float(np.nanmin(m_hist[i - 30:i - 10]))
    h_rec_hist_l = float(np.nanmin(m_hist[i - 10:i + 1]))
    bull_div = (l_rec <= l_prev * 1.005) and (h_rec_hist_l > h_prev_hist_l)

    h_prev = float(np.nanmax(high[i - 30:i - 10]))
    h_rec = float(np.nanmax(high[i - 10:i + 1]))
    h_prev_hist_h = float(np.nanmax(m_hist[i - 30:i - 10]))
    h_rec_hist_h = float(np.nanmax(m_hist[i - 10:i + 1]))
    bear_div = (h_rec >= h_prev * 0.995) and (h_rec_hist_h < h_prev_hist_h)

    # --- 2. Свечной сигнал у важного уровня + всплеск RVOL (>= 1.5x за последние 3 дня) ---
    vol_spike = float(np.nanmax(rvol[i - 2:i + 1])) >= 1.5
    rng = max(1e-6, h_now - l_now)
    body = abs(c_now - o_now)
    lower_wick = min(o_now, c_now) - l_now
    upper_wick = h_now - max(o_now, c_now)

    # Бычьи/медвежьи свечи за текущий день (молот/падающая звезда или поглощение)
    bull_engulf = (c_now > o_now) and (close[i - 1] < op[i - 1]) and (c_now >= op[i - 1]) and (o_now <= close[i - 1])
    bear_engulf = (c_now < o_now) and (close[i - 1] > op[i - 1]) and (c_now <= op[i - 1]) and (o_now >= close[i - 1])
    hammer = (lower_wick >= body * 1.8) and (lower_wick >= rng * 0.45)
    shooting_star = (upper_wick >= body * 1.8) and (upper_wick >= rng * 0.45)

    # Проверка близости к SMA50 / SMA200 или локальному экстремуму (в пределах 2.5%)
    near_support = (
        (not np.isnan(sma50[i]) and abs(l_now / sma50[i] - 1) <= 0.025) or
        (not np.isnan(sma200[i]) and abs(l_now / sma200[i] - 1) <= 0.025) or
        (l_now <= float(np.nanmin(low[i - 20:i])) * 1.015)
    )
    near_resist = (
        (not np.isnan(sma50[i]) and abs(h_now / sma50[i] - 1) <= 0.025) or
        (h_now >= float(np.nanmax(high[i - 20:i])) * 0.985)
    )

    bull_candle_vol = vol_spike and near_support and (hammer or bull_engulf)
    bear_candle_vol = vol_spike and near_resist and (shooting_star or bear_engulf)

    # --- 3. Разворот денежного потока CMF(20) ---
    cmf_now = float(cmf[i]) if not np.isnan(cmf[i]) else 0.0
    cmf_5 = float(cmf[i - 5]) if not np.isnan(cmf[i - 5]) else 0.0
    bull_cmf = (cmf_now > cmf_5 + 0.03) and (cmf_now >= -0.02)
    bear_cmf = (cmf_now < cmf_5 - 0.03) and (cmf_now <= 0.02)

    # --- 4. Слом структуры (Change of Character) ---
    prev_swing_hi = float(np.nanmax(high[i - 15:i - 1]))
    prev_swing_lo = float(np.nanmin(low[i - 15:i - 1]))
    bull_choch = c_now > prev_swing_hi
    bear_choch = c_now < prev_swing_lo

    # --- 5. Подтверждение скользящими EMA 5 и EMA 20 ---
    bull_ma = (c_now > ema20[i]) and (ema5[i] > ema20[i]) and (close[i - 3] <= ema20[i - 3] or ema5[i - 3] <= ema20[i - 3])
    bear_ma = (c_now < ema20[i]) and (ema5[i] < ema20[i]) and (close[i - 3] >= ema20[i - 3] or ema5[i - 3] >= ema20[i - 3])

    bull_sigs = []
    if bull_div: bull_sigs.append("дивергенция MACD ↑")
    if bull_candle_vol: bull_sigs.append("свеча+RVOL у подд.")
    if bull_cmf: bull_sigs.append("CMF разворот ↑")
    if bull_choch: bull_sigs.append("слом структуры ↑")
    if bull_ma: bull_sigs.append("пересечение EMA5/20 ↑")

    bear_sigs = []
    if bear_div: bear_sigs.append("дивергенция MACD ↓")
    if bear_candle_vol: bear_sigs.append("свеча+RVOL у сопр.")
    if bear_cmf: bear_sigs.append("CMF разворот ↓")
    if bear_choch: bear_sigs.append("слом структуры ↓")
    if bear_ma: bear_sigs.append("пересечение EMA5/20 ↓")

    if len(bull_sigs) >= 3 and len(bull_sigs) > len(bear_sigs):
        return {"dir": "up", "score": len(bull_sigs), "signals": bull_sigs}
    if len(bear_sigs) >= 3 and len(bear_sigs) > len(bull_sigs):
        return {"dir": "down", "score": len(bear_sigs), "signals": bear_sigs}

    return {"dir": None, "score": max(len(bull_sigs), len(bear_sigs)), "signals": []}

def precompute_series(t, df, sector=""):
    """Предрассчитывает все временные ряды индикаторов по тикеру для быстрого среза на любую дату."""
    c = df["Close"]
    v = df["Volume"]
    ema5, ema20, ema50 = (c.ewm(span=s, adjust=False).mean() for s in (5, 20, 50))
    sma20, sma50, sma100, sma200 = (c.rolling(s).mean() for s in (20, 50, 100, 200))
    td, td_str, td_mom = tci(df)

    w_df = weekly(df.dropna(subset=["Close"]))
    tw_s, _, _ = tci(w_df)
    wc = w_df["Close"]
    w_sma10 = wc.rolling(10).mean()
    w_sma40 = wc.rolling(40).mean()
    w_trend_s = pd.Series(
        np.where((wc > w_sma10) & (w_sma10 > w_sma40), "sun",
                 np.where((wc < w_sma10) & (w_sma10 < w_sma40), "rain", "cloud")),
        index=w_df.index
    )
    tw_daily = tw_s.reindex(df.index, method="pad").fillna(0).astype(int)
    w_trend_daily = w_trend_s.reindex(df.index, method="pad").fillna("cloud")

    m_line, m_sig, m_hist = macd(c)
    hi52 = c.rolling(252, min_periods=200).max()
    lo52 = c.rolling(252, min_periods=200).min()
    pos52 = ((c - lo52) / (hi52 - lo52).replace(0, np.nan)).fillna(0.5)
    atr14 = atr(df, 14)

    vol_sma20 = v.rolling(20).mean()
    rvol_s = (v / vol_sma20.replace(0, np.nan)).fillna(1.0)
    dollar_vol_s = ((c * v).rolling(20).mean() / 1e6).fillna(0.0)
    cmf20_s = cmf(df, 20).fillna(0.0)
    sctr_raw_s = sctr_raw_series(c)
    tci_rank_s = (td_str * 1000 + td_mom.clip(-999, 999)).fillna(-1e6)

    return {
        "symbol": t,
        "name": WATCH_NAMES.get(t, ""),
        "sector": sector,
        "df": df,
        "close": c.to_numpy(),
        "high": df["High"].to_numpy(),
        "low": df["Low"].to_numpy(),
        "vol": v.to_numpy(),
        "ema5": ema5.to_numpy(),
        "ema20": ema20.to_numpy(),
        "ema50": ema50.to_numpy(),
        "sma20": sma20.to_numpy(),
        "sma50": sma50.to_numpy(),
        "sma100": sma100.to_numpy(),
        "sma200": sma200.to_numpy(),
        "td": td.to_numpy(),
        "tw": tw_daily.to_numpy(),
        "tci_score": tci_rank_s.to_numpy(),
        "trend_w": w_trend_daily.to_numpy(),
        "m_line": m_line.to_numpy(),
        "m_sig": m_sig.to_numpy(),
        "m_hist": m_hist.to_numpy(),
        "hi52": hi52.to_numpy(),
        "lo52": lo52.to_numpy(),
        "pos52": pos52.to_numpy(),
        "atr": atr14.to_numpy(),
        "rvol": rvol_s.to_numpy(),
        "dollar_vol": dollar_vol_s.to_numpy(),
        "cmf": cmf20_s.to_numpy(),
        "sctr_raw": sctr_raw_s.to_numpy(),
    }


def slice_row(st, i):
    """Формирует срез показателей тикера st строго на индекс торгового дня i (или None, если акция ещё не торговалась)."""
    c = st["close"]
    last_close = float(c[i])
    s50 = float(st["sma50"][i])
    s200 = float(st["sma200"][i])
    vol_raw = st["vol"][i]

    if np.isnan(last_close) or np.isnan(s50) or np.isnan(s200) or np.isnan(vol_raw):
        return None

    last_high = float(st["high"][i]) if not np.isnan(st["high"][i]) else last_close
    atr14 = float(st["atr"][i]) if not np.isnan(st["atr"][i]) else 0.0
    entry = round(last_high + 0.05 * atr14, 2)
    stop = round(entry - 1.5 * atr14, 2)
    target = round(entry + 3.0 * atr14, 2)

    if last_close > s50 > s200:
        trend_d = "sun"
    elif last_close < s50 < s200:
        trend_d = "rain"
    else:
        trend_d = "cloud"

    prev_1 = float(c[i - 1]) if i >= 1 and not np.isnan(c[i - 1]) else np.nan
    prev_5 = float(c[i - 5]) if i >= 5 and not np.isnan(c[i - 5]) else np.nan
    prev_21 = float(c[i - 21]) if i >= 21 and not np.isnan(c[i - 21]) else np.nan

    chg_1 = (last_close / prev_1 - 1) * 100 if prev_1 > 0 else 0.0
    chg_5 = (last_close / prev_5 - 1) * 100 if prev_5 > 0 else 0.0
    chg_21 = (last_close / prev_21 - 1) * 100 if prev_21 > 0 else 0.0

    hi52_v = float(st["hi52"][i]) if not np.isnan(st["hi52"][i]) else last_close
    lo52_v = float(st["lo52"][i]) if not np.isnan(st["lo52"][i]) else last_close

    return {
        "symbol": st["symbol"],
        "name": st["name"],
        "sector": st["sector"],
        "price": round(last_close, 2),
        "chg_d": round(chg_1, 2),
        "volume": int(vol_raw),
        "rvol": round(float(st["rvol"][i]), 2) if not np.isnan(st["rvol"][i]) else 1.0,
        "dollar_vol": round(float(st["dollar_vol"][i]), 1) if not np.isnan(st["dollar_vol"][i]) else 0.0,
        "cmf": round(float(st["cmf"][i]), 2) if not np.isnan(st["cmf"][i]) else 0.0,
        "sctr_raw": float(st["sctr_raw"][i]) if not np.isnan(st["sctr_raw"][i]) else 0.0,
        "sctr": 50.0,
        "atr": round(atr14, 2),
        "entry": entry,
        "stop": stop,
        "target": target,
        "ema5_20": bool(st["ema5"][i] > st["ema20"][i]),
        "ema20_50": bool(st["ema20"][i] > st["ema50"][i]),
        "sma20_100": bool(st["sma20"][i] > st["sma100"][i]),
        "sma50_200": bool(s50 > s200),
        "ma_vals": {
            "ema5": round(float(st["ema5"][i]), 2),
            "ema20": round(float(st["ema20"][i]), 2),
            "ema50": round(float(st["ema50"][i]), 2),
            "sma20": round(float(st["sma20"][i]), 2),
            "sma50": round(s50, 2),
            "sma100": round(float(st["sma100"][i]), 2),
            "sma200": round(s200, 2),
        },
        "hi52": round(hi52_v, 2),
        "lo52": round(lo52_v, 2),
        "above50": bool(last_close > s50),
        "above200": bool(last_close > s200),
        "tci_d": int(st["td"][i]),
        "tci_w": int(st["tw"][i]),
        "tci_score": float(st["tci_score"][i]),
        "trend_d": trend_d,
        "trend_w": str(st["trend_w"][i]),
        "week": round(chg_5, 2),
        "month": round(chg_21, 2),
        "adv": bool(last_close > prev_1) if not np.isnan(prev_1) else False,
        "new_hi": bool(last_close >= hi52_v),
        "new_lo": bool(last_close <= lo52_v),
        "macd_up": bool(st["m_line"][i] > st["m_sig"][i]),
        "macd_pos": bool(st["m_line"][i] > 0),
        "hist_up": bool(st["m_hist"][i] > st["m_hist"][i - 1]) if i >= 1 else False,
        "pos52": float(st["pos52"][i]) if not np.isnan(st["pos52"][i]) else 0.5,
    }


def assign_sctr_percentiles(sp500_rows):
    """Присваивает каждой акции S&P 500 процентильный рейтинг SCTR от 0.0 до 99.9."""
    if not sp500_rows:
        return
    ordered = sorted(sp500_rows, key=lambda r: r["sctr_raw"])
    n = len(ordered)
    for idx, r in enumerate(ordered):
        r["sctr"] = round((idx / max(1, n - 1)) * 99.9, 1)


def build_compact_weekly_candles(df, max_weeks=155):
    """Формирует компактные массивы недельных свечей для всех акций S&P 500."""
    w = weekly(df.dropna(subset=["Close"])).copy()
    w["ema20"] = w["Close"].ewm(span=20, adjust=False).mean()
    w["sma50"] = w["Close"].rolling(50).mean()
    w["sma200d"] = w["Close"].rolling(40).mean()
    w["vsma20"] = w["Volume"].rolling(20).mean()
    w = w.iloc[-max_weeks:]

    candles = []
    for idx, row in w.iterrows():
        if pd.isna(row["Close"]):
            continue
        candles.append([
            idx.strftime("%Y-%m-%d"),
            idx.strftime("%d.%m.%y"),
            round(float(row["Open"]), 2),
            round(float(row["High"]), 2),
            round(float(row["Low"]), 2),
            round(float(row["Close"]), 2),
            int(row["Volume"]) if pd.notna(row["Volume"]) else 0,
            int(row["vsma20"]) if pd.notna(row["vsma20"]) else None,
            round(float(row["ema20"]), 2) if pd.notna(row["ema20"]) else None,
            round(float(row["sma50"]), 2) if pd.notna(row["sma50"]) else None,
            round(float(row["sma200d"]), 2) if pd.notna(row["sma200d"]) else None,
        ])
    return candles


def build_compact_daily_candles(df, max_days=420):
    """Формирует компактные массивы дневных свечей для переключателя Неделя/День в окне графика."""
    d_df = df.dropna(subset=["Close"]).copy()
    d_df["ema20"] = d_df["Close"].ewm(span=20, adjust=False).mean()
    d_df["sma50"] = d_df["Close"].rolling(50).mean()
    d_df["sma200"] = d_df["Close"].rolling(200).mean()
    d_df["vsma20"] = d_df["Volume"].rolling(20).mean()
    d_df = d_df.iloc[-max_days:]

    candles = []
    for idx, row in d_df.iterrows():
        if pd.isna(row["Close"]):
            continue
        candles.append([
            idx.strftime("%Y-%m-%d"),
            idx.strftime("%d.%m.%y"),
            round(float(row["Open"]), 2),
            round(float(row["High"]), 2),
            round(float(row["Low"]), 2),
            round(float(row["Close"]), 2),
            int(row["Volume"]) if pd.notna(row["Volume"]) else 0,
            int(row["vsma20"]) if pd.notna(row["vsma20"]) else None,
            round(float(row["ema20"]), 2) if pd.notna(row["ema20"]) else None,
            round(float(row["sma50"]), 2) if pd.notna(row["sma50"]) else None,
            round(float(row["sma200"]), 2) if pd.notna(row["sma200"]) else None,
        ])
    return candles


def build_idea_analysis(r, s_rank, pats, earn_days=None):
    """Формирует плюсы, минусы (включая близость отчёта) и итоговое обоснование."""
    pros = []
    if s_rank <= 3:
        pros.append(f"топ-сектор #{s_rank} ({r['sector']})")
    elif s_rank <= 5:
        pros.append(f"сильный сектор #{s_rank}")

    if r["sctr"] >= 80:
        pros.append(f"высокий SCTR {r['sctr']}")
    elif r["sctr"] >= 65:
        pros.append(f"SCTR {r['sctr']}")

    pat_codes = {p["code"] for p in pats}
    if "Cup&Handle" in pat_codes:
        pros.append("база «Чашка»")
    elif "VCP" in pat_codes:
        pros.append("сжатие VCP")
    elif "DoubleBottom" in pat_codes:
        pros.append("«Двойное дно»")
    elif "AscTriangle" in pat_codes:
        pros.append("поджатие к уровню")

    if r["tci_d"] == 1 and r["tci_w"] == 1:
        pros.append("TCI+ (Д и Н)")
    elif r["tci_d"] == 1:
        pros.append("импульс tci.d+")
    elif r["tci_w"] == 1:
        pros.append("недельный tci.w+")

    if r["ema5_20"] and r["ema20_50"] and r["sma20_100"] and r["sma50_200"]:
        pros.append("все 4 MA вверх")

    if r["rvol"] >= 1.2:
        pros.append(f"объём RVOL {r['rvol']:.2f}x")
    elif r["cmf"] >= 0.10:
        pros.append(f"приток CMF +{r['cmf']:.2f}")

    if not pros:
        pros.append("аптренд выше SMA50/200")

    cons = []
    if earn_days is not None and earn_days <= 7:
        cons.append(f"отчёт через {earn_days} дн. (риск гэпа!)")

    if r["tci_d"] == -1:
        cons.append("tci.d в минусе")
    elif r["tci_d"] == 0:
        cons.append("нет сигнала tci.d")

    if r["rvol"] < 0.75:
        cons.append(f"очень слабый RVOL {r['rvol']:.2f}x")
    elif r["rvol"] < 1.0:
        cons.append(f"слабый RVOL {r['rvol']:.2f}x")

    if r["sctr"] < 60:
        cons.append(f"низкий SCTR {r['sctr']}")
    elif r["sctr"] < 75:
        cons.append(f"средний SCTR {r['sctr']}")

    if r["cmf"] < -0.02:
        cons.append(f"отток CMF {r['cmf']:.2f}")

    if not r["ema5_20"]:
        cons.append("ema5 < ema20")
    if not r["ema20_50"]:
        cons.append("ema20 < ema50")
    if not r["sma20_100"]:
        cons.append("sma20 < sma100")

    if not pats:
        cons.append("без чёткой фигуры")

    atr_pct = (r["atr"] / r["price"] * 100) if r["price"] > 0 else 0
    if atr_pct >= 3.5:
        cons.append(f"высокий ATR {atr_pct:.1f}%")

    if not cons:
        cons.append("явных технических минусов нет")

    if earn_days is not None and earn_days <= 7:
        verdict = (
            f"Технически сильный тренд в лидирующем секторе, но до квартального отчёта всего {earn_days} торг. дн. — "
            "высокий риск утреннего гэпа мимо стопа; безопаснее дождаться выхода цифр."
        )
    elif pats and r["rvol"] < 1.0:
        verdict = (
            "Цена ещё сжата в фигуре до пробоя — низкий объём в консолидации нормален. "
            "Отложенный ордер Entry сработает только при реальном выходе вверх по тренду сильного сектора."
        )
    elif r["tci_d"] <= 0 and r["ema5_20"]:
        verdict = (
            "Краткосрочные средние уже развернулись вверх в растущей отрасли; "
            "вход по пробою Entry отсечёт фальстарт, если импульс tci.d не подключится."
        )
    elif r["sctr"] < 70:
        verdict = (
            "Акция только начинает догонять свой сильный сектор после коррекции — "
            "сохраняет аптренд выше SMA50/200 и даёт запас хода при R/R 2:1."
        )
    elif r["rvol"] >= 1.2 and r["tci_d"] == 1:
        verdict = (
            "Сильное совпадение факторов: тренд сектора, импульс tci.d+ и приток объёма "
            "подтверждают выход вверх с контролируемым риском 1.5×ATR."
        )
    else:
        verdict = (
            "Устойчивый недельный аптренд и лидерство сектора перевешивают локальные минусы; "
            "ордер на пробой Entry и стоп 1.5×ATR защищают от ложного движения."
        )

    return pros[:3], cons[:3], verdict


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
    n_tot = max(1, len(rows))
    tci_pos = (tci_plus - tci_minus) / n_tot / 2 + 0.5
    pos_avg = float(np.mean([r["pos52"] for r in rows]))
    return b, score, round(tci_pos, 4), round(pos_avg, 4), [tci_plus, len(rows) - tci_plus - tci_minus, tci_minus]


def rank_table_at(sector_states, i, key):
    def ranks(off):
        idx = max(0, i - off)
        vals = {st["symbol"]: float(st[key][idx]) for st in sector_states}
        order = sorted(vals, key=lambda s: -vals[s])
        return {s: pos + 1 for pos, s in enumerate(order)}
    now, d, w, m = ranks(0), ranks(1), ranks(5), ranks(21)
    return sorted([{"symbol": s, "pos": p, "day": d[s] - p, "week": w[s] - p, "month": m[s] - p}
                   for s, p in now.items()], key=lambda x: x["pos"])


def pick_ideas_at(sp500_rows, states, i, d_ts, rank_tci, demo=False, limit=15):
    """Отбирает идеи на покупку строго на индекс i с фильтрами качества и диверсификации."""
    sec_pos = {r["symbol"]: r["pos"] for r in rank_tci}
    candidates = []

    for r in sp500_rows:
        if r["entry"] <= r["stop"] or r["atr"] <= 0:
            continue

        # 1. Базовый аптренд и сигнал
        in_uptrend = r["above50"] and r["above200"] and r["sma50_200"] and r["trend_w"] == "sun"
        has_signal = (r["tci_d"] == 1) or (r["ema5_20"] and r["adv"] and r["hist_up"])
        if not (in_uptrend and has_signal):
            continue

        # 2. Жёсткий фильтр по силе (SCTR)
        if r["sctr"] < MIN_SCTR:
            continue

        # 3. Фильтр перегретости: защита от покупки на пике (отрыв от EMA 20)
        ema20 = r["ma_vals"].get("ema20", 0)
        if not ema20 or ema20 <= 0:
            continue
        dist_ema20 = (r["price"] / ema20) - 1.0
        if dist_ema20 > MAX_EMA20_EXT:
            continue

        # 4. Проверка отчётности (опциональное жёсткое исключение)
        e_iso, e_days = get_next_earnings_info(r["symbol"], d_ts)
        if EXCLUDE_NEAR_EARNINGS and e_days is not None and e_days <= 7:
            continue

        df_slice = states[r["symbol"]]["df"].iloc[:i + 1]
        pats = detect_patterns(df_slice)
        s_rank = sec_pos.get(r["sector"], 99)

        # Сначала лучшие по силе (SCTR), наличию фигуры и сектору
        candidates.append((s_rank, -len(pats), -r["sctr"], -r["tci_score"], r, pats, e_iso, e_days, dist_ema20))

    candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    # 5. Ограничение на сектор и склейка дублей одной компании
    ideas = []
    seen_companies = set()
    sector_counts = {}

    for s_rank, _, _, _, r, pats, e_iso, e_days, dist_ema20 in candidates:
        if len(ideas) >= limit:
            break

        comp_key = SHARE_CLASS_GROUPS.get(r["symbol"], r["symbol"])
        if comp_key in seen_companies:
            continue

        sec = r["sector"] or "-"
        if sector_counts.get(sec, 0) >= MAX_PER_SECTOR:
            continue

        seen_companies.add(comp_key)
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

        mcap = get_market_cap(r["symbol"], demo=demo)
        pros, cons, verdict = build_idea_analysis(r, s_rank, pats, earn_days=e_days)
        if dist_ema20 <= 0.03:
            pros.insert(0, f"рядом с EMA20 (+{dist_ema20*100:.1f}%)")

        rev = detect_reversal(states[r["symbol"]], i)
        
        ideas.append({
            "symbol": r["symbol"],
            "sector": sec,
            "sec_rank": s_rank if s_rank < 99 else "-",
            "market_cap": mcap,
            "sctr": r["sctr"],
            "earnings": e_iso,
            "earn_days": e_days,
            "dist_ema20": round(dist_ema20 * 100, 1),
            "reversal": rev,
            "patterns": pats,
            "pros": pros[:3],
            "cons": cons[:3],
            "why": verdict,
            "price": r["price"],
            "chg_d": r["chg_d"],
            "rvol": r["rvol"],
            "cmf": r["cmf"],
            "dollar_vol": r["dollar_vol"],
            "tci_d": r["tci_d"],
            "tci_w": r["tci_w"],
            "atr": r["atr"],
            "entry": r["entry"],
            "stop": r["stop"],
            "target": r["target"],
            "stop_wide": round(r["entry"] - 2.0 * r["atr"], 2),
            "target_wide": round(r["entry"] + 4.0 * r["atr"], 2),
            "ema5_20": r["ema5_20"],
            "ema20_50": r["ema20_50"],
            "sma20_100": r["sma20_100"],
            "sma50_200": r["sma50_200"],
            "ma_vals": r["ma_vals"],
            "hi52": r["hi52"],
            "lo52": r["lo52"],
        })

    return ideas
def pick_reversals_at(sp500_rows, states, i, d_ts, rank_tci, demo=False, limit=6):
    """
    Отбирает до 6 акций с сигналом бычьего разворота (rev['dir'] == 'up'),
    строго по 1 бумаге из разных лидирующих (трендовых) секторов,
    со всеми критериями таблицы «Идеи на покупку».
    """
    sec_pos = {r["symbol"]: r["pos"] for r in rank_tci}
    candidates = []

    for r in sp500_rows:
        if r["entry"] <= r["stop"] or r["atr"] <= 0:
            continue

        rev = detect_reversal(states[r["symbol"]], i)
        if rev["dir"] != "up":
            continue

        # Отрыв от EMA 20 (защита от перегретости)
        ema20 = r["ma_vals"].get("ema20", 0)
        if not ema20 or ema20 <= 0:
            continue
        dist_ema20 = (r["price"] / ema20) - 1.0
        if dist_ema20 > MAX_EMA20_EXT:
            continue

        # Отчётность (опциональное жёсткое исключение)
        e_iso, e_days = get_next_earnings_info(r["symbol"], d_ts)
        if EXCLUDE_NEAR_EARNINGS and e_days is not None and e_days <= 7:
            continue

        df_slice = states[r["symbol"]]["df"].iloc[:i + 1]
        pats = detect_patterns(df_slice)
        s_rank = sec_pos.get(r["sector"], 99)

        # Сначала лидирующие сектора, затем сила разворота (score/5), наличие фигуры и SCTR
        candidates.append((s_rank, -rev["score"], -len(pats), -r["sctr"], r, pats, rev, e_iso, e_days, dist_ema20))

    candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    ideas = []
    seen_companies = set()
    seen_sectors = set()

    for s_rank, _, _, _, r, pats, rev, e_iso, e_days, dist_ema20 in candidates:
        if len(ideas) >= limit:
            break

        comp_key = SHARE_CLASS_GROUPS.get(r["symbol"], r["symbol"])
        if comp_key in seen_companies:
            continue

        sec = r["sector"] or "-"
        # Строго 1 акция из одного сектора
        if sec in seen_sectors:
            continue

        seen_companies.add(comp_key)
        seen_sectors.add(sec)

        mcap = get_market_cap(r["symbol"], demo=demo)
        pros, cons, verdict = build_idea_analysis(r, s_rank, pats, earn_days=e_days)
        pros.insert(0, f"разворот ↑ ({rev['score']}/5): {', '.join(rev['signals'])}")
        if dist_ema20 <= 0.03:
            pros.insert(1, f"рядом с EMA20 (+{dist_ema20*100:.1f}%)")

        ideas.append({
            "symbol": r["symbol"],
            "sector": sec,
            "sec_rank": s_rank if s_rank < 99 else "-",
            "market_cap": mcap,
            "sctr": r["sctr"],
            "earnings": e_iso,
            "earn_days": e_days,
            "dist_ema20": round(dist_ema20 * 100, 1),
            "patterns": pats,
            "reversal": rev,
            "pros": pros[:3],
            "cons": cons[:3],
            "why": verdict,
            "price": r["price"],
            "chg_d": r["chg_d"],
            "rvol": r["rvol"],
            "cmf": r["cmf"],
            "dollar_vol": r["dollar_vol"],
            "tci_d": r["tci_d"],
            "tci_w": r["tci_w"],
            "atr": r["atr"],
            "entry": r["entry"],
            "stop": r["stop"],
            "target": r["target"],
            "stop_wide": round(r["entry"] - 2.0 * r["atr"], 2),
            "target_wide": round(r["entry"] + 4.0 * r["atr"], 2),
            "ema5_20": r["ema5_20"],
            "ema20_50": r["ema20_50"],
            "sma20_100": r["sma20_100"],
            "sma50_200": r["sma50_200"],
            "ma_vals": r["ma_vals"],
            "hi52": r["hi52"],
            "lo52": r["lo52"],
        })

    return ideas

def generate_ai_analysis(latest_snap, open_trades):
    """Один запрос к ИИ только для последнего дня. При ошибке сборка не падает."""
    api_key = os.environ.get("AI_API_KEY")
    if not api_key:
        print("AI_API_KEY не задан — ИИ-разбор пропущен.")
        return None

    compact_payload = {
        "date": latest_snap.get("asof"),
        "market_status": latest_snap.get("status"),
        "market_score": latest_snap.get("score"),
        "sectors_rank": [
            {
                "sym": s.get("symbol"),
                "pos": s.get("pos"),
                "score": s.get("score") or s.get("tci_score"),
                "tci_d": s.get("tci_d"),
                "tci_w": s.get("tci_w"),
            }
            for s in latest_snap.get("rank_tci", [])
        ],
        "ideas": [
            {
                "sym": r["symbol"], "sec": r["sector"], "sctr": r["sctr"],
                "dist_ema20": r.get("dist_ema20"), "rvol": r["rvol"],
                "patterns": r.get("patterns", []),
                "rev": (r.get("reversal") or {}).get("dir"),
            }
            for r in latest_snap.get("ideas", [])[:10]
        ],
        "reversals": [
            {
                "sym": r["symbol"], "sec": r["sector"], "sctr": r["sctr"],
                "signals": (r.get("reversal") or {}).get("signals", []),
            }
            for r in latest_snap.get("reversals", [])[:6]
        ],
        "open_trades": [
            {"sym": t["symbol"], "entry": t["entry"], "stop": t["stop"]}
            for t in (open_trades or []) if t.get("status") == "open"
        ],
    }

    prompt = (
        "Ты — строгий риск-ориентированный свинг-трейд аналитик. "
        "На основе переданного JSON дай краткий разбор на русском языке (без воды, по делу). "
        "Верни СТРОГО валидный JSON с ключами:\n"
        "- market: 2-3 предложения о состоянии рынка и уместном риске;\n"
        "- rotation: 2-3 предложения о перетоке денег по секторам;\n"
        "- portfolio: 1-2 предложения о рисках открытых сделок (концентрация, дубли, стопы);\n"
        "- notes: объект {TICKER: '1 короткое предложение: главный плюс и главный риск'} "
        "для переданных ideas и reversals.\n\n"
        f"Данные:\n{json.dumps(compact_payload, ensure_ascii=False)}"
    )

    import urllib.error

try:
        # 1. Получаем список моделей, доступных вашему ключу
        list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        with urllib.request.urlopen(list_url, timeout=15) as r_list:
            models_data = json.loads(r_list.read().decode("utf-8"))

        available = [
            m["name"] for m in models_data.get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
        ]

        # Исключаем озвучку (tts), картинки, аудио и т.д.
        excluded = ("tts", "image", "audio", "embed", "live", "aqa", "imagen", "veo")
        text_models = [
            name for name in available
            if not any(word in name.lower() for word in excluded)
        ]

        preferred = [
            "models/gemini-2.5-flash",
            "models/gemini-2.0-flash",
            "models/gemini-1.5-flash",
        ]
        model_name = next((m for m in preferred if m in text_models), None)
        if not model_name:
            flash_models = [name for name in text_models if "flash" in name.lower()]
            model_name = flash_models[0] if flash_models else (text_models[0] if text_models else None)

        if not model_name:
            print("Предупреждение: AI-анализ пропущен (нет доступных текстовых моделей)")
            return None

        print(f"Используется модель Gemini: {model_name}")

        # 2. Отправляем запрос на выбранную модель
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={api_key}"
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        print(f"Предупреждение: AI-анализ пропущен ({e}): {err_body[:400]}")
        return None
    except Exception as e:
        print(f"Предупреждение: AI-анализ пропущен ({e})")
        return None

        print(f"Используется модель Gemini: {model_name}")

        # 2. Отправляем запрос на найденную модель (model_name уже содержит 'models/...')
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={api_key}"
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        print(f"Предупреждение: AI-анализ пропущен ({e}): {err_body[:400]}")
        return None
    except Exception as e:
        print(f"Предупреждение: AI-анализ пропущен ({e})")
        return None

def main():
    demo = "--demo" in sys.argv
    sp500_map = get_sp500()
    sp500_tickers = list(sp500_map.keys())
    all_t = list(dict.fromkeys(WATCHLIST + sp500_tickers))
    data = load_demo(all_t) if demo else load_yahoo(all_t)

    ref_sym = "SPY" if "SPY" in data else next(iter(data))
    ref_index = data[ref_sym].index
    states = {}
    for t, df in data.items():
        aligned = df.reindex(ref_index).ffill()
        if aligned["Close"].notna().sum() > 260:
            states[t] = precompute_series(t, aligned, sp500_map.get(t, ""))

    sp500_active = [t for t in sp500_tickers if t in states]
    preload_all_earnings(sp500_active, demo=demo)

    n_bars = len(ref_index)
    start_idx = max(255, n_bars - MAX_SNAPSHOTS)
    sector_states = [states[t] for t in WATCHLIST if t.startswith("XL") and t in states]

    snapshots = {}
    dates_iso = []
    latest_universe = {}

    print(f"Формирование исторических срезов ({n_bars - start_idx} торговых дней)...")
    for i in range(start_idx, n_bars):
        d_ts = ref_index[i]
        d_iso = d_ts.strftime("%Y-%m-%d")
        d_ru = d_ts.strftime("%d.%m.%y")

        sp500_rows = []
        for t in sp500_active:
            row = slice_row(states[t], i)
            if row is not None:
                sp500_rows.append(row)
        assign_sctr_percentiles(sp500_rows)

        rank_tci = rank_table_at(sector_states, i, "tci_score")
        rank_52 = rank_table_at(sector_states, i, "pos52")
        sec_pos = {r["symbol"]: r["pos"] for r in rank_tci}

        watch = []
        for t in WATCHLIST:
            if t in states:
                w_item = slice_row(states[t], i)
                if w_item is not None:
                    w_item["sec_rank"] = sec_pos.get(t, 99)
                    if i == n_bars - 1:
                        latest_universe[t] = {
                            "symbol": t,
                            "sector": t if t.startswith("XL") else "ETF",
                            "sec_rank": sec_pos.get(t, "-"),
                            "sctr": 50.0,
                            "earnings": None,
                            "earn_days": None,
                            "reversal": detect_reversal(states[t], i),  
                            "price": w_item["price"],
                            "chg_d": w_item["chg_d"],
                            "rvol": w_item["rvol"],
                            "cmf": w_item["cmf"],
                            "dollar_vol": w_item["dollar_vol"],
                            "tci_d": w_item["tci_d"],
                            "tci_w": w_item["tci_w"],
                            "trend_d": w_item["trend_d"],
                            "trend_w": w_item["trend_w"],
                            "ema5_20": w_item["ema5_20"],
                            "ema20_50": w_item["ema20_50"],
                            "sma20_100": w_item["sma20_100"],
                            "sma50_200": w_item["sma50_200"],
                            "ma_vals": w_item["ma_vals"],
                            "hi52": w_item["hi52"],
                            "lo52": w_item["lo52"],
                            "atr": w_item["atr"],
                            "entry": w_item["entry"],
                            "stop": w_item["stop"],
                            "target": w_item["target"],
                        }
                    for k in ("sctr_raw", "sctr", "atr", "entry", "stop", "target", "ma_vals", "hi52", "lo52"):
                        w_item.pop(k, None)
                    watch.append(w_item)

        if i == n_bars - 1:
            for r in sp500_rows:
                e_iso, e_days = get_next_earnings_info(r["symbol"], d_ts)
                latest_universe[r["symbol"]] = {
                    "symbol": r["symbol"],
                    "sector": r["sector"] or "-",
                    "sec_rank": sec_pos.get(r["sector"], "-"),
                    "sctr": r["sctr"],
                    "reversal": detect_reversal(states[r["symbol"]], i),
                    "earnings": e_iso,
                    "earn_days": e_days,
                    "price": r["price"],
                    "chg_d": r["chg_d"],
                    "rvol": r["rvol"],
                    "cmf": r["cmf"],
                    "dollar_vol": r["dollar_vol"],
                    "tci_d": r["tci_d"],
                    "tci_w": r["tci_w"],
                    "trend_d": r["trend_d"],
                    "trend_w": r["trend_w"],
                    "ema5_20": r["ema5_20"],
                    "ema20_50": r["ema20_50"],
                    "sma20_100": r["sma20_100"],
                    "sma50_200": r["sma50_200"],
                    "ma_vals": r["ma_vals"],
                    "hi52": r["hi52"],
                    "lo52": r["lo52"],
                    "atr": r["atr"],
                    "entry": r["entry"],
                    "stop": r["stop"],
                    "target": r["target"],
                }

        b, score, tci_pos, pos_avg, tci_counts = breadth(sp500_rows)
        ideas = pick_ideas_at(sp500_rows, states, i, d_ts, rank_tci, demo=demo, limit=15)
        reversals = pick_reversals_at(sp500_rows, states, i, d_ts, rank_tci, demo=demo, limit=6)

        status = "бычий" if score > 0 else "медвежий" if score < 0 else "нейтральный"
        snapshots[d_iso] = {
            "asof": d_ru,
            "watch": watch,
            "breadth": b,
            "score": score,
            "status": status,
            "tci_pos": tci_pos,
            "tci_counts": tci_counts,
            "pos_avg": pos_avg,
            "rank_tci": rank_tci,
            "rank_52": rank_52,
            "ideas": ideas,
            "reversals": reversals,
        }
        dates_iso.append(d_iso)

    charts = {}
    dcharts = {}
    for sym in sorted(latest_universe.keys()):
        if sym in states:
            charts[sym] = build_compact_weekly_candles(states[sym]["df"], max_weeks=155)
            dcharts[sym] = build_compact_daily_candles(states[sym]["df"], max_days=420)

    latest_iso = dates_iso[-1]
    latest_snap = snapshots[latest_iso]
    trades_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trades.json")
    default_trades = []
    if os.path.exists(trades_path):
        try:
            with open(trades_path, encoding="utf-8") as tf:
                loaded = json.load(tf)
                if isinstance(loaded, list):
                    default_trades = loaded
        except Exception as e:
            print(f"Предупреждение: не удалось прочитать trades.json ({e})")
        ai_block = generate_ai_analysis(snapshots[latest_iso], default_trades)
    if ai_block:
        snapshots[latest_iso]["ai"] = ai_block
    payload = json.dumps({
        "dates": dates_iso,
        "latest": latest_iso,
        "snapshots": snapshots,
        "universe": latest_universe,
        "charts": charts,
        "dcharts": dcharts,
        "trades": default_trades,
    }, ensure_ascii=False, separators=(",", ":"))

    with open(TEMPLATE, encoding="utf-8") as f:
        html = f.read().replace("/*__DATA__*/null", payload)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Готово: {OUT_FILE} | дней: {len(dates_iso)} | тикеров: {len(latest_universe)} | идей: {len(latest_snap['ideas'])}")


if __name__ == "__main__":
    main()
