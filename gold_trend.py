#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gold Trend (D1) — إشارات على الذهب على الشمعة اليومية: صفقات قليلة، RR كبير، مخاطرة محدودة.
ما يتاجرش وحدو: يبعثلك على Telegram الأوامر (Buy/Sell Stop + SL) تحطها في MT5.

علاش D1؟ (1) التكلفة (spread) تصغر برشا، (2) تأخير GitHub (دقايق ولا ساعات) ما يضرش،
(3) الأمر يستنى عند الوسيط، ما تحتاجش alert في الثانية.

القاعدة (Donchian breakout + ATR stop + trailing)، تتحسب على شموع مكمّلة برك:
  دخول : السعر يكسر أعلى/أدنى N يوم (Buy/Sell Stop) ، وكان الـ filter مفعّل: في اتجاه EMA
  SL    : k × ATR(14) من سعر الدخول
  خروج  : trailing على أدنى/أعلى M يوم (ولا target ثابت RR كان rr محدد)
  صفقة وحدة في المرة. 6 نسخ ثابتة (A..F) تتختبر، ولا نسخة تتداول كان ما نجحتش في الـ backtest.

استعمال:
  python gold_trend.py backtest        # يختبر 6 نسخ على كل التاريخ، يبعث النتيجة على Telegram
  python gold_trend.py plan            # خطة الجلسة الجاية (الـ GitHub Actions يشغّلو وحدو)
  python gold_trend.py plan --demo     # يبعث الخطة توا (تجربة، بلا dedupe)
  python gold_trend.py plan --dry      # يطبع برك
  python gold_trend.py --test-telegram

Secrets: TELEGRAM_TOKEN + TELEGRAM_CHAT_ID (لازمين) ، METAAPI_TOKEN + METAAPI_ACCOUNT_ID (اختياري: سعر الوسيط)
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

SOURCES = ["XAUUSD=X", "GC=F"]          # spot أولاً (نفس سعر الوسيط)، وإلا futures
MIN_BARS = 2500                         # ~10 سنين شموع يومية
RISK = 0.01                             # مخاطرة 1% للصفقة في الإحصائيات
COST_RT = float(os.environ.get("GT_COST") or "0.60")        # $/oz ذهاب وإياب (spread + slippage)
SWAP_DAY = float(os.environ.get("GT_SWAP") or "0.00015")    # swap: كسر من السعر لكل يوم احتفاظ
STATE = os.environ.get("GT_STATE") or "gt_state.json"
VARIANT = (os.environ.get("GT_VARIANT") or "C").strip().upper()
PLACEBO_RUNS = int(os.environ.get("GT_PLACEBO_RUNS") or "200")

# نسخ ثابتة (مكتوبة قبل النتيجة): N=كسر دخول، M=قناة خروج، rr=target ثابت (None=trailing)، k=مضاعف ATR، F=EMA filter
VARIANTS = {
    "A": dict(name="Donchian 20/10", N=20, M=10, rr=None, k=2.0, F=0, sides="both"),
    "B": dict(name="Donchian 55/20", N=55, M=20, rr=None, k=2.0, F=0, sides="both"),
    "C": dict(name="Donchian 55/20 + EMA200", N=55, M=20, rr=None, k=2.0, F=200, sides="both"),
    "D": dict(name="Breakout 20 + RR3 + EMA100", N=20, M=10, rr=3.0, k=2.0, F=100, sides="both"),
    "E": dict(name="Donchian 100/50 + EMA200", N=100, M=50, rr=None, k=3.0, F=200, sides="both"),
    "F": dict(name="Donchian 55/20 + EMA200 (long فقط)", N=55, M=20, rr=None, k=2.0, F=200, sides="long"),
}
# معايير النجاح (مكتوبة قبل النتيجة)
PASS_N, PASS_PF, PASS_AVGR, PASS_P, PASS_DD = 40, 1.25, 0.10, 0.10, -0.30

GOLD_NAMES = ["XAUUSD", "GOLD", "XAUUSDM", "XAUUSD.A", "XAUUSD.", "XAUUSDPRO", "GOLD."]


def env(*names):
    for n in names:
        v = os.environ.get(n, "").strip()
        if v:
            return v
    return ""


# ───────────────────────── Telegram ─────────────────────────
def tg_send(text):
    tok = env("TG_TOKEN", "TELEGRAM_TOKEN", "TELEGRAM_BOT_TOKEN", "BOT_TOKEN")
    chat = env("TG_CHAT_ID", "TELEGRAM_CHAT_ID", "CHAT_ID")
    if not tok or not chat:
        print("!! Telegram secrets ناقصين (TELEGRAM_TOKEN / TELEGRAM_CHAT_ID)")
        return False
    data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    try:
        req = urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendMessage", data=data)
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status == 200
    except Exception as e:
        print("!! Telegram error:", e)
        return False


# ───────────────────────── Broker price (MetaApi, اختياري) ─────────────────────────
def get_json(url, token, timeout=15):
    req = urllib.request.Request(url, headers={"auth-token": token, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def pick_symbol(names):
    up = {n.upper(): n for n in names}
    for c in GOLD_NAMES:
        if c in up:
            return up[c]
    for n in names:
        if "XAUUSD" in n.upper() or n.upper().startswith("GOLD"):
            return n
    return None


def broker_quote():
    """سعر الوسيط من MetaApi. None = مش مربوط، {'err':..} = فشل، {'sym','bid','ask'} = OK."""
    tok = env("METAAPI_TOKEN", "META_API_TOKEN", "METAAPI_AUTH_TOKEN")
    acc = env("METAAPI_ACCOUNT_ID", "META_API_ACCOUNT_ID", "METAAPI_ACCOUNT")
    if not tok or not acc:
        return None
    sym, err, tried = env("GT_BROKER_SYMBOL", "NB_BROKER_SYMBOL"), "?", []
    for rg in [env("METAAPI_REGION") or "new-york", "new-york", "london", "singapore"]:
        if rg in tried:
            continue
        tried.append(rg)
        base = f"https://mt-client-api-v1.{rg}.agiliumtrade.ai/users/current/accounts/{acc}"
        try:
            if not sym:
                sym = pick_symbol(get_json(base + "/symbols", tok))
                if not sym:
                    return {"err": "ما لقيتش XAUUSD عند الوسيط، حط GT_BROKER_SYMBOL"}
            q = get_json(f"{base}/symbols/{urllib.parse.quote(sym)}/current-price?keepSubscription=true", tok)
            return {"sym": sym, "bid": float(q["bid"]), "ask": float(q["ask"])}
        except Exception as e:
            err = str(e)
    return {"err": err[:80]}


# ───────────────────────── Data ─────────────────────────
def fetch_daily(ticker, tries=3):
    import yfinance as yf
    for k in range(tries):
        try:
            d = yf.Ticker(ticker).history(period="max", interval="1d", auto_adjust=False)
            if len(d):
                return d
        except Exception as e:
            print(f"yahoo retry {k + 1}/{tries} ({ticker}): {e}")
            time.sleep(3 * (k + 1))
    return None


def clean(raw):
    """OHLC يومي نظيف: index = تواريخ python، بلا شموع فاسدة."""
    d = raw[["Open", "High", "Low", "Close"]].copy()
    d.columns = list("ohlc")
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    d.index = idx.normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d = d[(d.l > 0) & (d.h > d.l) & (d.h / d.l < 1.15)]
    d = d[(d.o <= d.h * 1.0005) & (d.o >= d.l * 0.9995) & (d.c <= d.h * 1.0005) & (d.c >= d.l * 0.9995)]
    d.index = pd.Index(d.index.date, name="date")
    return d


def load_data():
    best = None
    for src in SOURCES:
        raw = fetch_daily(src)
        if raw is None:
            print(f"{src}: ما جاش")
            continue
        d = clean(raw)
        print(f"{src}: {len(d)} شمعة" + (f" {d.index[0]} → {d.index[-1]}" if len(d) else ""))
        if len(d) >= MIN_BARS:
            return src, d
        if len(d) > 300 and (best is None or len(d) > len(best[1])):
            best = (src, d)
    if best:
        return best
    raise RuntimeError("Yahoo ما عطاش data كافية (rate limit؟) — عاود بعد شوية")


def add_atr(d, n=14):
    d = d.copy()
    pc = d.c.shift(1)
    tr = pd.concat([d.h - d.l, (d.h - pc).abs(), (d.l - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / n, adjust=False).mean()
    return d


# ───────────────────────── Engine ─────────────────────────
def simulate(d, p, rnd=None):
    """يرجّع (trades, open_pos). كل القرارات بمعلومات الأيام اللي فاتت برك؛ الدخول بـ stop order؛
    نفس اليوم SL قبل TP (تشاؤم)؛ gap يتنفّذ في الـ open. rnd=(rng,q) للـ placebo (دخول عشوائي)."""
    o, h, l, c = (d[x].to_numpy(float) for x in "ohlc")
    n, dates = len(d), list(d.index)
    atr = d["atr"].to_numpy(float)
    atr_p = np.r_[np.nan, atr[:-1]]
    N, M, rr, k, F, sides = p["N"], p["M"], p["rr"], p["k"], p["F"], p["sides"]
    hiN = pd.Series(h).rolling(N).max().shift(1).to_numpy()
    loN = pd.Series(l).rolling(N).min().shift(1).to_numpy()
    loM = pd.Series(l).rolling(M).min().to_numpy()
    hiM = pd.Series(h).rolling(M).max().to_numpy()
    c_p = np.r_[np.nan, c[:-1]]
    if F:
        ema = pd.Series(c).ewm(span=F, adjust=False).mean().to_numpy()
        ema_p = np.r_[np.nan, ema[:-1]]
    start = max(N, M, F, 20) + 1
    trades, pos = [], None

    def close_trade(t, px, why):
        nonlocal pos
        days = (dates[t] - pos["d0"]).days
        pnl = (px - pos["entry"]) * pos["side"] - COST_RT - pos["entry"] * SWAP_DAY * days
        trades.append(dict(open=pos["d0"], close=dates[t], side=pos["side"], entry=pos["entry"], exit=px,
                           R=pnl / pos["R"], why=why, days=days, bars=t - pos["t0"] + 1))
        pos = None

    for t in range(start, n):
        if pos is not None:                              # يوم احتفاظ
            s, side, tg = pos["stop"], pos["side"], pos["target"]
            if (side == 1 and o[t] <= s) or (side == -1 and o[t] >= s):
                close_trade(t, o[t], "gap-stop")
                continue
            if tg is not None and ((side == 1 and o[t] >= tg) or (side == -1 and o[t] <= tg)):
                close_trade(t, o[t], "gap-target")
                continue
            if (l[t] <= s) if side == 1 else (h[t] >= s):
                close_trade(t, s, "stop")
                continue
            if tg is not None and ((h[t] >= tg) if side == 1 else (l[t] <= tg)):
                close_trade(t, tg, "target")
                continue
            if rr is None:                               # trailing: آخر النهار
                pos["stop"] = max(s, loM[t]) if side == 1 else min(s, hiM[t])
            continue
        # flat
        if np.isnan(atr_p[t]) or np.isnan(hiN[t]) or np.isnan(loN[t]):
            continue
        if rnd is not None:
            rng, q = rnd
            if rng.random() >= q:
                continue
            side = 1 if rng.random() < 0.5 else -1
            entry = o[t]
        else:
            al = sides in ("both", "long") and (not F or c_p[t] > ema_p[t])
            sh = sides in ("both", "short") and (not F or c_p[t] < ema_p[t])
            tl, ts = al and h[t] >= hiN[t], sh and l[t] <= loN[t]
            if tl == ts:                                 # ولا واحد، ولا زوز (غامض)
                continue
            side = 1 if tl else -1
            entry = max(o[t], hiN[t]) if side == 1 else min(o[t], loN[t])
        R = k * atr_p[t]
        pos = dict(side=side, entry=entry, R=R, stop=entry - side * R,
                   target=(entry + side * rr * R) if rr else None, t0=t, d0=dates[t])
        s, tg = pos["stop"], pos["target"]
        if (l[t] <= s) if side == 1 else (h[t] >= s):    # نفس اليوم: أسوأ ترتيب
            close_trade(t, s, "stop-same-day")
            continue
        if tg is not None and ((h[t] >= tg) if side == 1 else (l[t] <= tg)):
            close_trade(t, tg, "target-same-day")
            continue
        if rr is None:
            pos["stop"] = max(s, loM[t]) if side == 1 else min(s, hiM[t])
    return trades, pos


def stats(trades):
    n = len(trades)
    if n == 0:
        return dict(n=0)
    R = np.array([t["R"] for t in trades])
    w, ls = R[R > 0], R[R <= 0]
    pf = float(w.sum() / -ls.sum()) if ls.sum() < 0 else float("inf")
    eq = np.cumprod(1 + RISK * R)
    dd = float(((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)).min())
    half = n // 2
    streak = cur = 0
    for r in R:
        cur = cur + 1 if r <= 0 else 0
        streak = max(streak, cur)
    years = {}
    for t in trades:
        years[t["close"].year] = years.get(t["close"].year, 0.0) + t["R"]
    return dict(n=n, win=100.0 * len(w) / n, avgR=float(R.mean()), pf=pf, dd=dd, ret=float(eq[-1] - 1),
                h2=float(R[half:].mean()), streak=streak, years=years)


def placebo(d, p, trades, runs=PLACEBO_RUNS, seed=7):
    """دخول عشوائي (وقت واتجاه) بنفس قواعد الخروج: كم مرة عمل مثل القاعدة ولا أحسن."""
    n = len(trades)
    if n < 10:
        return 1.0
    valid = len(d) - (max(p["N"], p["M"], p["F"], 20) + 1)
    hold = float(np.mean([t["bars"] for t in trades]))
    q = min(1.0, n / max(1.0, valid - n * hold))
    real = float(np.mean([t["R"] for t in trades]))
    rng, cnt = np.random.default_rng(seed), 0
    for _ in range(runs):
        tr, _ = simulate(d, p, rnd=(rng, q))
        if tr and float(np.mean([t["R"] for t in tr])) >= real:
            cnt += 1
    return (cnt + 1) / (runs + 1)


def verdict(s, pv):
    return (s["n"] >= PASS_N and s["pf"] >= PASS_PF and s["avgR"] >= PASS_AVGR
            and s["h2"] > 0 and pv <= PASS_P and s["dd"] >= PASS_DD)


# ───────────────────────── Backtest report ─────────────────────────
def run_backtest(send=tg_send, load=load_data):
    src, d = load()
    d = add_atr(d)
    rows = []
    for key, p in VARIANTS.items():
        tr, _ = simulate(d, p)
        s = stats(tr)
        pv = placebo(d, p, tr) if s["n"] else 1.0
        rows.append((key, p["name"], s, pv, bool(s["n"]) and verdict(s, pv)))
    lines = [f"📊 Gold Trend D1 · backtest ({src})",
             f"{d.index[0]} → {d.index[-1]} · {len(d)} يوم",
             f"بعد التكاليف ({COST_RT:.2f}$ + swap {100 * SWAP_DAY:.3f}%/يوم) · مخاطرة {100 * RISK:.0f}%/صفقة", ""]
    for key, name, s, pv, ok in rows:
        if not s["n"]:
            lines.append(f"❌ {key} {name}: ما فماش صفقات")
            continue
        lines.append(f"{'✅' if ok else '❌'} {key} {name}\n"
                     f"   n={s['n']} ربح {s['win']:.0f}% avgR {s['avgR']:+.2f} PF {s['pf']:.2f}\n"
                     f"   DD {100 * s['dd']:.0f}% | نص ثاني {s['h2']:+.2f} | p={pv:.2f}")
    passed = [r[0] for r in rows if r[4]]
    lines += ["", ("✅ نجحو: " + ", ".join(passed)) if passed else "❌ ما نجح حتى واحد: ما نتداولوش بيهم.",
              f"المعايير: n≥{PASS_N}، PF≥{PASS_PF}، avgR≥{PASS_AVGR}، النص الثاني>0، p≤{PASS_P}، DD≥{100 * PASS_DD:.0f}%",
              "الماضي ما يضمنش المستقبل."]
    text = "\n".join(lines)
    print(text)
    send(text)
    best = next((r for r in rows if r[4]), None) or max((r for r in rows if r[2]["n"]), key=lambda r: r[2]["avgR"], default=None)
    if best:
        ys = sorted(best[2]["years"].items())[-10:]
        send(f"السنين (مجموع R) · {best[0]} {best[1]}\n" + " | ".join(f"{y}:{v:+.1f}" for y, v in ys))
    st = load_state()
    st["verdict"] = {"date": str(date.today()), "src": src, "pass": {r[0]: r[4] for r in rows}}
    save_state(st)
    return 0


# ───────────────────────── State ─────────────────────────
def load_state():
    try:
        with open(STATE, encoding="utf-8") as f:
            st = json.load(f)
    except Exception:
        st = {}
    st.setdefault("sent", {})
    return st


def save_state(st):
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(st, f)


# ───────────────────────── Plan (live) ─────────────────────────
def lots_per_100(R):
    """حجم lot لمخاطرة 100$ (XAUUSD: 1 lot = 100 oz)."""
    return max(0.01, math.floor(100.0 / (R * 100.0) * 100) / 100)


def next_orders(d, p):
    """أوامر الجلسة الجاية من آخر شمعة مكمّلة (نفس منطق الـ engine)."""
    N, k, rr, F = p["N"], p["k"], p["rr"], p["F"]
    c, atr = float(d.c.iloc[-1]), float(d.atr.iloc[-1])
    ema = float(d.c.ewm(span=F, adjust=False).mean().iloc[-1]) if F else None
    R, orders = k * atr, []
    for side, level, ok in ((1, float(d.h.iloc[-N:].max()), p["sides"] in ("both", "long") and (not F or c > ema)),
                            (-1, float(d.l.iloc[-N:].min()), p["sides"] in ("both", "short") and (not F or c < ema))):
        if ok:
            orders.append(dict(side=side, level=level, stop=level - side * R, R=R,
                               target=(level + side * rr * R) if rr else None))
    trend = "—" if not F else ("طالع" if c > ema else "نازل")
    return dict(close=c, atr=atr, trend=trend, orders=orders)


def q_line(q, side=None):
    if q is None:
        return ""
    if "err" in q:
        return f"سعر الوسيط ما جاش: {q['err']}"
    return f"سعر الوسيط {q['sym']}: bid {q['bid']:.2f} / ask {q['ask']:.2f}"


def fmt_orders(asof, key, p, nd, q, warn, src, tag=""):
    L = [f"{tag}📅 Gold Trend D1 · {asof} [{key}]",
         f"سعر {nd['close']:.1f} | ATR {nd['atr']:.1f}$ | ترند EMA{p['F']}: {nd['trend']}" if p["F"]
         else f"سعر {nd['close']:.1f} | ATR {nd['atr']:.1f}$"]
    if warn:
        L.append(warn)
    if not nd["orders"]:
        L.append("ما فماش أمر اليوم (الفلتر ما يسمحش). نستناو.")
    for o in nd["orders"]:
        buy = o["side"] == 1
        tp = f"TP {o['target']:.1f}" if o["target"] else "بلا TP: trailing (نحرّكو نهار بنهار)"
        L.append(f"{'🟢 Buy Stop' if buy else '🔴 Sell Stop'}: {o['level']:.1f}\n"
                 f"   SL {o['stop']:.1f} (−{o['R']:.0f}$) · {tp}\n"
                 f"   لكل 100$ مخاطرة: {lots_per_100(o['R']):.2f} lot")
    ql = q_line(q)
    if ql:
        L.append(ql)
    if src != "XAUUSD=X":
        L.append("⚠️ المستويات على GC=F (futures): فرق ~10–20$ عن XAUUSD. شوف سعر وسيطك قبل ما تحط الأمر.")
    if nd["orders"]:
        L.append(f"كان السعر فات المستوى قبل ما تحطّو: ادخل market برك كان الفرق < {0.5 * nd['atr']:.0f}$.")
    return "\n".join(L)


def fmt_open(asof, key, pos, q, warn, tag=""):
    side = "LONG" if pos["side"] == 1 else "SHORT"
    new = "دخل اليوم" if pos["d0"] == asof else f"من {pos['d0']}"
    L = [f"{tag}{'🟢' if pos['side'] == 1 else '🔴'} Gold Trend {side} [{key}] · {new} @ {pos['entry']:.1f}",
         f"SL توا (بعد شمعة {asof}): {pos['stop']:.1f} (حرّكو في MT5)"]
    L.append(f"TP: {pos['target']:.1f}" if pos["target"] else "بلا TP: trailing")
    if warn:
        L.append(warn)
    ql = q_line(q)
    if ql:
        L.append(ql)
    L.append("(إذا كنت داخل بالأمر متاع الخطة)")
    return "\n".join(L)


def fmt_closed(tr, key, tag=""):
    side = "LONG" if tr["side"] == 1 else "SHORT"
    return f"{tag}⚪ Gold Trend [{key}]: اسكّر الـ {side} @ {tr['exit']:.1f} ({tr['why']}) · {tr['R']:+.2f}R"


def verdict_warning(st, key):
    v = st.get("verdict")
    if not v:
        return "⚠️ ما عملتش backtest بعد: شغّلو قبل ما تثق في الإشارات."
    if not v["pass"].get(key):
        return f"⚠️ {key} ما نجحش في الـ backtest ({v['date']}): demo برك، موش فلوس حقيقية."
    return ""


def run_plan(now, load=load_data, send=tg_send, quote=broker_quote, dry=False, demo=False):
    key = VARIANT if VARIANT in VARIANTS else "C"
    p = VARIANTS[key]
    src, d = load()
    d = add_atr(d)
    d = d[d.index < now.astimezone(timezone.utc).date()]       # شموع مكمّلة برك
    if len(d) < 300:
        print("data قليلة برشا")
        return 1
    trades, pos = simulate(d, p)
    asof = d.index[-1]
    st = load_state()
    warn = verdict_warning(st, key)
    q = None if dry else quote()
    tag = "🧪 تجربة\n" if demo else ""
    msgs = []
    if trades and trades[-1]["close"] == asof:
        msgs.append((f"{asof}|closed", fmt_closed(trades[-1], key, tag)))
    if pos is not None:
        msgs.append((f"{asof}|pos|{pos['stop']:.1f}", fmt_open(asof, key, pos, q, warn, tag)))
    else:
        msgs.append((f"{asof}|plan", fmt_orders(asof, key, p, next_orders(d, p), q, warn, src, tag)))
    if dry:
        print("\n\n".join(m for _, m in msgs))
        return 0
    sent = 0
    for k_, text in msgs:
        if not demo and k_ in st["sent"]:
            continue
        if send(text):
            sent += 1
            if not demo:
                st["sent"][k_] = 1
    if not demo:
        st["sent"] = dict(list(st["sent"].items())[-30:])
        save_state(st)
    print(f"messages sent: {sent}/{len(msgs)}")
    return 0 if sent or not msgs else 1


def main():
    ap = argparse.ArgumentParser(description="Gold Trend D1")
    ap.add_argument("mode", nargs="?", choices=["backtest", "plan"])
    ap.add_argument("--demo", action="store_true", help="يبعث الخطة توا (بلا dedupe)")
    ap.add_argument("--dry", action="store_true", help="يطبع برك")
    ap.add_argument("--test-telegram", action="store_true")
    a = ap.parse_args()
    if a.test_telegram:
        ok = tg_send("✅ Gold Trend bot شغّال")
        print("Telegram:", "OK" if ok else "فشل")
        return 0 if ok else 1
    if a.mode == "backtest":
        return run_backtest()
    if a.mode == "plan":
        return run_plan(datetime.now(timezone.utc), dry=a.dry, demo=a.demo)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
