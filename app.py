
import os
import json
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from openai import OpenAI

try:
    from transformers import pipeline
except Exception:
    pipeline = None


# =====================================================
# App 설정
# =====================================================

st.set_page_config(
    page_title="LLM 기반 주식투자 리포트",
    page_icon="📈",
    layout="wide"
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
        color: #f5f7fa;
    }
    [data-testid="stSidebar"] {
        background-color: #111827;
    }
    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 14px;
        border-radius: 14px;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #f5f7fa;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #161b22;
        border-radius: 10px;
        color: #f5f7fa;
        padding: 8px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

DEFAULT_MODEL = "gpt-5.4-mini"
FACTCHAT_BASE_URL = "https://factchat-cloud.mindlogic.ai/v1/gateway"


# =====================================================
# 유틸
# =====================================================

def safe_get(obj, key, default=np.nan):
    try:
        value = obj.get(key, default)
        return default if value is None else value
    except Exception:
        return default


def to_float(x, default=np.nan):
    try:
        if x is None:
            return default
        if isinstance(x, str):
            x = x.replace(",", "").replace("%", "")
        return float(x)
    except Exception:
        return default


def normalize_rate(x):
    x = to_float(x)
    if pd.isna(x):
        return np.nan
    if abs(x) > 2:
        return x / 100
    return x


def clamp(value, low, high):
    if pd.isna(value):
        return np.nan
    return max(low, min(high, value))


def fmt_num(x, digits=3):
    if x is None or pd.isna(x):
        return "N/A"
    try:
        return f"{float(x):,.{digits}f}"
    except Exception:
        return str(x)


def fmt_money(x, currency="USD", digits=3):
    if x is None or pd.isna(x):
        return "N/A"
    return f"{float(x):,.{digits}f} {currency}"


def fmt_pct(x, digits=3):
    if x is None or pd.isna(x):
        return "N/A"
    return f"{float(x):.{digits}%}"


def latest_statement_value(df, candidates):
    if df is None or df.empty:
        return np.nan
    for name in candidates:
        if name in df.index:
            row = df.loc[name].dropna()
            if len(row) > 0:
                return to_float(row.iloc[0])
    return np.nan


def weighted_average(values, weights):
    clean_values = []
    clean_weights = []
    for v, w in zip(values, weights):
        if pd.notna(v) and v > 0 and pd.notna(w) and w > 0:
            clean_values.append(v)
            clean_weights.append(w)

    if not clean_values:
        return np.nan

    clean_values = np.array(clean_values, dtype=float)
    clean_weights = np.array(clean_weights, dtype=float)
    return float(np.sum(clean_values * clean_weights) / np.sum(clean_weights))


def rating_from_upside(upside):
    if pd.isna(upside):
        return "판단 불가"
    if upside >= 0.30:
        return "강한 매수 후보"
    if upside >= 0.15:
        return "매수 후보"
    if upside >= 0.05:
        return "보유 우위"
    if upside >= -0.05:
        return "중립"
    if upside >= -0.15:
        return "비중 축소 검토"
    return "고평가 / 주의"


def table_value(name, value):
    pct_words = [
        "성장률", "이익률", "ROE", "ROA", "Yield", "상승여력",
        "보정률", "마진", "변동성", "비중", "차이율", "위치", "감성점수", "신뢰도"
    ]
    if isinstance(value, str):
        return value
    if any(w in name for w in pct_words):
        return fmt_pct(value)
    return fmt_num(value)


def table_df(rows):
    df = pd.DataFrame(rows, columns=["항목", "원값", "해석/설명"])
    df["값"] = df.apply(lambda r: table_value(r["항목"], r["원값"]), axis=1)
    return df[["항목", "값", "해석/설명"]]


def simple_table_df(rows):
    df = pd.DataFrame(rows, columns=["항목", "원값"])
    df["값"] = df.apply(lambda r: table_value(r["항목"], r["원값"]), axis=1)
    return df[["항목", "값"]]


def show_df(df, **kwargs):
    try:
        st.dataframe(df, hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(df, **kwargs)


def format_financial_statement(df):
    """
    재무제표 원본 테이블 숫자에 천 단위 콤마와 소수점 3자리를 적용한다.
    Streamlit에서 보기 쉽게 문자열로 변환한다.
    """
    if df is None or df.empty:
        return df

    formatted = df.copy()

    for col in formatted.columns:
        formatted[col] = formatted[col].apply(
            lambda x: f"{float(x):,.3f}" if pd.notna(x) and isinstance(x, (int, float, np.integer, np.floating)) else x
        )

    return formatted


def show_financial_statement_note(statement_name, currency):
    notes = {
        "income": f"손익계산서: 매출, 비용, 영업이익, 순이익 등 일정 기간의 수익성과 비용 구조를 보여주는 데이터입니다. 단위는 일반적으로 {currency} 기준 원문 재무제표 단위이며, yfinance가 제공하는 값은 보통 실제 금액 단위입니다.",
        "balance": f"재무상태표: 자산, 부채, 자본 등 특정 시점의 재무 상태를 보여주는 데이터입니다. 단위는 일반적으로 {currency} 기준 원문 재무제표 단위이며, yfinance가 제공하는 값은 보통 실제 금액 단위입니다.",
        "cashflow": f"현금흐름표: 영업·투자·재무활동에서 실제 현금이 어떻게 유입·유출되었는지 보여주는 데이터입니다. 단위는 일반적으로 {currency} 기준 원문 재무제표 단위이며, yfinance가 제공하는 값은 보통 실제 금액 단위입니다.",
    }
    st.caption(notes.get(statement_name, ""))


def make_analysis_key(symbol, months):
    return f"{symbol}_{months}"



TICKER_CANDIDATES = [
    ("AAPL", "Apple"),
    ("MSFT", "Microsoft"),
    ("NVDA", "NVIDIA"),
    ("TSLA", "Tesla"),
    ("AMZN", "Amazon"),
    ("GOOGL", "Alphabet Class A"),
    ("GOOG", "Alphabet Class C"),
    ("META", "Meta Platforms"),
    ("NFLX", "Netflix"),
    ("AMD", "Advanced Micro Devices"),
    ("INTC", "Intel"),
    ("MU", "Micron Technology"),
    ("AVGO", "Broadcom"),
    ("ORCL", "Oracle"),
    ("CRM", "Salesforce"),
    ("ADBE", "Adobe"),
    ("IBM", "IBM"),
    ("QCOM", "Qualcomm"),
    ("PLTR", "Palantir"),
    ("SMCI", "Super Micro Computer"),
    ("RKLB", "Rocket Lab"),
    ("OKLO", "Oklo"),
    ("IONQ", "IonQ"),
    ("QBTS", "D-Wave Quantum"),
    ("RGTI", "Rigetti Computing"),
    ("COIN", "Coinbase"),
    ("HOOD", "Robinhood"),
    ("JPM", "JPMorgan Chase"),
    ("BAC", "Bank of America"),
    ("GS", "Goldman Sachs"),
    ("MS", "Morgan Stanley"),
    ("V", "Visa"),
    ("MA", "Mastercard"),
    ("PYPL", "PayPal"),
    ("UNH", "UnitedHealth"),
    ("LLY", "Eli Lilly"),
    ("NVO", "Novo Nordisk"),
    ("PFE", "Pfizer"),
    ("JNJ", "Johnson & Johnson"),
    ("XOM", "Exxon Mobil"),
    ("CVX", "Chevron"),
    ("WMT", "Walmart"),
    ("COST", "Costco"),
    ("HD", "Home Depot"),
    ("DIS", "Disney"),
    ("T", "AT&T"),
    ("TMUS", "T-Mobile US"),
    ("VZ", "Verizon"),
    ("005930.KS", "Samsung Electronics"),
    ("000660.KS", "SK hynix"),
    ("035420.KS", "NAVER"),
    ("035720.KS", "Kakao"),
    ("005380.KS", "Hyundai Motor"),
    ("373220.KS", "LG Energy Solution"),
]


def get_ticker_suggestions(query, limit=10):
    query = (query or "").strip().upper()
    if not query:
        return TICKER_CANDIDATES[:limit]

    matched = []
    for ticker, name in TICKER_CANDIDATES:
        if ticker.upper().startswith(query) or name.upper().startswith(query) or query in name.upper():
            matched.append((ticker, name))

    return matched[:limit]


def format_suggestion(ticker, name):
    return f"{name} : {ticker}"


def normalize_recommendation_summary(summary):
    """
    컨센서스 추천 의견을 Strong Buy, Buy, Hold, Sell, Strong Sell 순서로 고정.
    """
    return pd.DataFrame([
        {"의견": "Strong Buy", "개수": int(summary.get("strongBuy", 0) or 0)},
        {"의견": "Buy", "개수": int(summary.get("buy", 0) or 0)},
        {"의견": "Hold", "개수": int(summary.get("hold", 0) or 0)},
        {"의견": "Sell", "개수": int(summary.get("sell", 0) or 0)},
        {"의견": "Strong Sell", "개수": int(summary.get("strongSell", 0) or 0)},
    ])


def format_upgrades_downgrades_table(df):
    """
    업그레이드/다운그레이드 테이블 컬럼 및 등급을 한국어로 변환.
    Firm 값은 운용사/증권사 이름이므로 영어 원문 유지.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return df

    out = df.copy().reset_index()

    column_map = {
        "index": "날짜",
        "Date": "날짜",
        "Firm": "기관",
        "ToGrade": "변경 후 등급",
        "FromGrade": "변경 전 등급",
        "Action": "조정 내용",
    }

    out = out.rename(columns={c: column_map.get(c, c) for c in out.columns})

    grade_map = {
        "Buy": "매수",
        "Strong Buy": "강한 매수",
        "Outperform": "시장수익률 상회",
        "Overweight": "비중확대",
        "Positive": "긍정적",
        "Neutral": "중립",
        "Hold": "보유",
        "Market Perform": "시장수익률",
        "Equal-Weight": "동일비중",
        "Sector Perform": "섹터수익률",
        "Underperform": "시장수익률 하회",
        "Underweight": "비중축소",
        "Sell": "매도",
        "Strong Sell": "강한 매도",
        "Negative": "부정적",
        "Reduce": "축소",
        "Accumulate": "비중확대",
        "Add": "추가매수",
    }

    action_map = {
        "up": "상향",
        "down": "하향",
        "main": "유지/개시",
        "init": "신규 제시",
        "reiterated": "유지",
        "reit": "유지",
        "upgrade": "상향",
        "downgrade": "하향",
    }

    for col in ["변경 후 등급", "변경 전 등급"]:
        if col in out.columns:
            out[col] = out[col].apply(lambda x: grade_map.get(str(x), x) if pd.notna(x) else x)

    if "조정 내용" in out.columns:
        out["조정 내용"] = out["조정 내용"].apply(lambda x: action_map.get(str(x).lower(), x) if pd.notna(x) else x)

    preferred_cols = ["날짜", "기관", "변경 전 등급", "변경 후 등급"]
    cols = [c for c in preferred_cols if c in out.columns] + [c for c in out.columns if c not in preferred_cols]
    return out[cols].drop(columns=["조정 내용"], errors="ignore")


def llm_display_value(llm_result, key):
    if not llm_result:
        return "연결에러"
    value = llm_result.get(key)
    if value is None:
        return "연결에러"
    try:
        if isinstance(value, float) and pd.isna(value):
            return "연결에러"
    except Exception:
        pass
    return value


# =====================================================
# 데이터 수집
# =====================================================

@st.cache_data(ttl=60 * 30, show_spinner=False)
def fetch_data(symbol, months=12):
    symbol = symbol.strip().upper()
    period = f"{months}mo" if months < 12 else f"{max(1, months // 12)}y"

    ticker = yf.Ticker(symbol)

    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    try:
        fast_info = dict(ticker.fast_info)
    except Exception:
        fast_info = {}

    try:
        hist = ticker.history(period=period, auto_adjust=True)
    except Exception:
        hist = pd.DataFrame()

    try:
        hist_long = ticker.history(period="5y", auto_adjust=True)
    except Exception:
        hist_long = pd.DataFrame()

    try:
        income = ticker.income_stmt
    except Exception:
        income = pd.DataFrame()

    try:
        balance = ticker.balance_sheet
    except Exception:
        balance = pd.DataFrame()

    try:
        cashflow = ticker.cashflow
    except Exception:
        cashflow = pd.DataFrame()

    try:
        news = ticker.get_news(count=12, tab="news")
    except Exception:
        try:
            news = ticker.news
        except Exception:
            news = []

    try:
        analyst_targets = ticker.get_analyst_price_targets()
        if hasattr(analyst_targets, "to_dict"):
            analyst_targets = analyst_targets.to_dict()
        if not isinstance(analyst_targets, dict):
            analyst_targets = {}
    except Exception:
        analyst_targets = {}

    try:
        recommendations = ticker.recommendations
    except Exception:
        recommendations = pd.DataFrame()

    try:
        upgrades_downgrades = ticker.upgrades_downgrades
    except Exception:
        upgrades_downgrades = pd.DataFrame()

    clean_news = [item for item in (news or []) if isinstance(item, dict)]

    return {
        "symbol": symbol,
        "months": months,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "info": dict(info) if isinstance(info, dict) else {},
        "fast_info": dict(fast_info) if isinstance(fast_info, dict) else {},
        "history": hist,
        "history_long": hist_long,
        "income": income,
        "balance": balance,
        "cashflow": cashflow,
        "news": clean_news,
        "analyst_targets": dict(analyst_targets) if isinstance(analyst_targets, dict) else {},
        "recommendations": recommendations,
        "upgrades_downgrades": upgrades_downgrades,
    }


def parse_news(news, symbol):
    rows = []
    for item in news:
        content = item.get("content", item)
        provider = content.get("provider")
        canonical_url = content.get("canonicalUrl")

        title = content.get("title") or item.get("title") or ""
        summary = content.get("summary") or item.get("summary") or ""

        publisher = None
        if isinstance(provider, dict):
            publisher = provider.get("displayName")
        if not publisher:
            publisher = item.get("publisher") or item.get("source")

        url = None
        if isinstance(canonical_url, dict):
            url = canonical_url.get("url")
        if not url:
            url = content.get("link") or item.get("link") or item.get("url")

        published_time = content.get("pubDate") or content.get("displayTime") or item.get("providerPublishTime")

        rows.append({
            "symbol": symbol,
            "title": title,
            "summary": summary,
            "publisher": publisher,
            "published_time": str(published_time) if published_time is not None else None,
            "url": url,
        })

    return pd.DataFrame(rows)


# =====================================================
# 지표 계산
# =====================================================

def calculate_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def build_features(data):
    info = data["info"]
    fast_info = data["fast_info"]
    hist = data["history"]
    hist_long = data["history_long"]
    income = data["income"]
    balance = data["balance"]
    cashflow = data["cashflow"]

    symbol = data["symbol"]

    current_price = to_float(safe_get(fast_info, "lastPrice", safe_get(info, "currentPrice")))
    if (pd.isna(current_price) or current_price <= 0) and not hist.empty:
        current_price = float(hist["Close"].dropna().iloc[-1])

    market_cap = to_float(safe_get(fast_info, "marketCap", safe_get(info, "marketCap")))
    enterprise_value = to_float(safe_get(info, "enterpriseValue"))
    shares = to_float(safe_get(info, "sharesOutstanding"))
    beta = to_float(safe_get(info, "beta", 1.0))

    total_revenue = latest_statement_value(income, ["Total Revenue", "Operating Revenue"])
    operating_income = latest_statement_value(income, ["Operating Income"])
    net_income = latest_statement_value(income, ["Net Income", "Net Income Common Stockholders"])
    ebitda = latest_statement_value(income, ["EBITDA", "Normalized EBITDA"])
    if pd.isna(ebitda):
        ebitda = to_float(safe_get(info, "ebitda"))

    trailing_eps = to_float(safe_get(info, "trailingEps"))
    forward_eps = to_float(safe_get(info, "forwardEps"))

    total_assets = latest_statement_value(balance, ["Total Assets"])
    equity = latest_statement_value(balance, ["Stockholders Equity", "Total Equity Gross Minority Interest"])
    cash = latest_statement_value(balance, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])
    debt = latest_statement_value(balance, ["Total Debt"])

    if pd.isna(cash):
        cash = to_float(safe_get(info, "totalCash"))
    if pd.isna(debt):
        debt = to_float(safe_get(info, "totalDebt"))

    net_debt = debt - cash if pd.notna(debt) and pd.notna(cash) else np.nan

    ocf = latest_statement_value(cashflow, ["Operating Cash Flow", "Total Cash From Operating Activities"])
    capex = latest_statement_value(cashflow, ["Capital Expenditure", "Capital Expenditures"])
    fcf = latest_statement_value(cashflow, ["Free Cash Flow"])
    if pd.isna(fcf):
        if pd.notna(ocf) and pd.notna(capex):
            fcf = ocf + capex
        else:
            fcf = to_float(safe_get(info, "freeCashflow"))

    trailing_pe = to_float(safe_get(info, "trailingPE"))
    forward_pe = to_float(safe_get(info, "forwardPE"))
    pbr = to_float(safe_get(info, "priceToBook"))
    psr = to_float(safe_get(info, "priceToSalesTrailing12Months"))
    ev_revenue = to_float(safe_get(info, "enterpriseToRevenue"))
    ev_ebitda = to_float(safe_get(info, "enterpriseToEbitda"))

    if pd.isna(psr) and pd.notna(market_cap) and pd.notna(total_revenue) and total_revenue > 0:
        psr = market_cap / total_revenue
    if pd.isna(ev_revenue) and pd.notna(enterprise_value) and pd.notna(total_revenue) and total_revenue > 0:
        ev_revenue = enterprise_value / total_revenue
    if pd.isna(ev_ebitda) and pd.notna(enterprise_value) and pd.notna(ebitda) and ebitda > 0:
        ev_ebitda = enterprise_value / ebitda

    revenue_growth = normalize_rate(safe_get(info, "revenueGrowth"))
    earnings_growth = normalize_rate(safe_get(info, "earningsGrowth"))
    operating_margin = normalize_rate(safe_get(info, "operatingMargins"))
    profit_margin = normalize_rate(safe_get(info, "profitMargins"))
    roe = normalize_rate(safe_get(info, "returnOnEquity"))
    roa = normalize_rate(safe_get(info, "returnOnAssets"))

    if pd.isna(operating_margin) and pd.notna(operating_income) and pd.notna(total_revenue) and total_revenue > 0:
        operating_margin = operating_income / total_revenue
    if pd.isna(profit_margin) and pd.notna(net_income) and pd.notna(total_revenue) and total_revenue > 0:
        profit_margin = net_income / total_revenue
    if pd.isna(roe) and pd.notna(net_income) and pd.notna(equity) and equity > 0:
        roe = net_income / equity
    if pd.isna(roa) and pd.notna(net_income) and pd.notna(total_assets) and total_assets > 0:
        roa = net_income / total_assets

    debt_to_equity = to_float(safe_get(info, "debtToEquity"))
    if pd.notna(debt_to_equity) and debt_to_equity > 10:
        debt_to_equity = debt_to_equity / 100

    net_debt_to_ebitda = net_debt / ebitda if pd.notna(net_debt) and pd.notna(ebitda) and ebitda > 0 else np.nan
    fcf_yield = fcf / market_cap if pd.notna(fcf) and pd.notna(market_cap) and market_cap > 0 else np.nan
    fcf_margin = fcf / total_revenue if pd.notna(fcf) and pd.notna(total_revenue) and total_revenue > 0 else np.nan

    technical = {}
    if not hist_long.empty and "Close" in hist_long.columns:
        close = hist_long["Close"].dropna()
        returns = close.pct_change().dropna()
        if len(close) > 0:
            high_52 = float(close.tail(252).max()) if len(close) >= 252 else float(close.max())
            low_52 = float(close.tail(252).min()) if len(close) >= 252 else float(close.min())
            ma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else np.nan
            ma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else np.nan
            rsi14 = float(calculate_rsi(close, 14).iloc[-1]) if len(close) >= 15 else np.nan
            volatility = float(returns.std() * np.sqrt(252)) if len(returns) > 2 else np.nan
            week_pos = (current_price - low_52) / (high_52 - low_52) if high_52 != low_52 else np.nan
            price_vs_ma200 = (current_price - ma200) / ma200 if pd.notna(ma200) and ma200 > 0 else np.nan

            technical = {
                "high_52": high_52,
                "low_52": low_52,
                "ma50": ma50,
                "ma200": ma200,
                "rsi14": rsi14,
                "volatility": volatility,
                "week_52_position": week_pos,
                "price_vs_ma200": price_vs_ma200,
            }

    return {
        "symbol": symbol,
        "company_name": safe_get(info, "longName", symbol),
        "sector": safe_get(info, "sector", "N/A"),
        "industry": safe_get(info, "industry", "N/A"),
        "currency": safe_get(info, "currency", "USD"),
        "current_price": current_price,
        "market_cap": market_cap,
        "enterprise_value": enterprise_value,
        "shares": shares,
        "beta": beta,
        "total_revenue": total_revenue,
        "operating_income": operating_income,
        "net_income": net_income,
        "ebitda": ebitda,
        "trailing_eps": trailing_eps,
        "forward_eps": forward_eps,
        "cash": cash,
        "debt": debt,
        "net_debt": net_debt,
        "fcf": fcf,
        "trailing_pe": trailing_pe,
        "forward_pe": forward_pe,
        "pbr": pbr,
        "psr": psr,
        "ev_revenue": ev_revenue,
        "ev_ebitda": ev_ebitda,
        "revenue_growth": revenue_growth,
        "earnings_growth": earnings_growth,
        "operating_margin": operating_margin,
        "profit_margin": profit_margin,
        "roe": roe,
        "roa": roa,
        "debt_to_equity": debt_to_equity,
        "net_debt_to_ebitda": net_debt_to_ebitda,
        "fcf_yield": fcf_yield,
        "fcf_margin": fcf_margin,
        "technical": technical,
    }


# =====================================================
# 뉴스 점수 및 자체 밸류에이션
# =====================================================

@st.cache_resource(show_spinner=False)
def load_finbert_pipeline():
    """
    FinBERT 모델 로딩.
    최초 실행 시 Hugging Face에서 모델을 다운로드하므로 시간이 걸릴 수 있다.
    """
    if pipeline is None:
        return None

    try:
        return pipeline(
            "sentiment-analysis",
            model="ProsusAI/finbert",
            top_k=None,
            truncation=True,
        )
    except Exception:
        return None


def keyword_fallback_sentiment(news_df):
    """
    FinBERT 로딩 실패 시 사용하는 키워드 기반 fallback.
    """
    if news_df is None or news_df.empty:
        return {
            "positive_count": 0,
            "neutral_count": 0,
            "negative_count": 0,
            "news_score": 0.0,
            "news_label": "뉴스 없음",
            "method": "none",
            "news_items": [],
        }

    pos_words = ["beat", "beats", "surge", "surges", "rise", "rises", "gain", "gains", "growth", "record", "upgrade", "strong", "profit", "approval", "expands", "partnership", "launch", "outperform"]
    neg_words = ["miss", "misses", "fall", "falls", "drop", "drops", "cut", "cuts", "slowing", "weak", "downgrade", "lawsuit", "probe", "investigation", "recall", "risk", "loss", "decline", "pressure"]

    positive = negative = neutral = 0
    items = []

    for _, row in news_df.iterrows():
        title = row.get("title", "")
        text = f"{title} {row.get('summary', '')}".lower()
        p = sum(1 for w in pos_words if w in text)
        n = sum(1 for w in neg_words if w in text)

        if p > n:
            sentiment = "positive"
            positive += 1
            each_score = 1.0
        elif n > p:
            sentiment = "negative"
            negative += 1
            each_score = -1.0
        else:
            sentiment = "neutral"
            neutral += 1
            each_score = 0.0

        items.append({
            "title": title,
            "sentiment": sentiment,
            "positive_score": np.nan,
            "neutral_score": np.nan,
            "negative_score": np.nan,
            "sentiment_score": each_score,
            "method": "keyword_fallback",
        })

    total = positive + neutral + negative
    score = (positive - negative) / total if total else 0.0
    label = "긍정적" if score >= 0.25 else "부정적" if score <= -0.25 else "중립적"

    return {
        "positive_count": positive,
        "neutral_count": neutral,
        "negative_count": negative,
        "news_score": score,
        "news_label": label,
        "method": "keyword_fallback",
        "news_items": items,
    }


def keyword_news_sentiment(news_df):
    """
    뉴스 감성분석 전용 FinBERT 적용 함수.
    - 뉴스 제목 + 요약만 FinBERT에 입력
    - 나머지 밸류에이션/기술적 분석/LLM 분석은 기존 로직 유지
    - FinBERT 실패 시 keyword_fallback_sentiment로 자동 대체
    """
    if news_df is None or news_df.empty:
        return {
            "positive_count": 0,
            "neutral_count": 0,
            "negative_count": 0,
            "news_score": 0.0,
            "news_label": "뉴스 없음",
            "method": "finbert",
            "news_items": [],
        }

    finbert = load_finbert_pipeline()

    if finbert is None:
        return keyword_fallback_sentiment(news_df)

    texts = []
    titles = []

    for _, row in news_df.iterrows():
        title = row.get("title") or ""
        summary = row.get("summary") or ""
        text = f"{title}. {summary}" if summary else title
        text = text[:512]
        texts.append(text)
        titles.append(title)

    try:
        results = finbert(texts, batch_size=8, truncation=True)
    except Exception:
        return keyword_fallback_sentiment(news_df)

    positive = negative = neutral = 0
    item_rows = []
    score_values = []

    for title, result in zip(titles, results):
        score_dict = {item["label"].lower(): float(item["score"]) for item in result}

        pos = score_dict.get("positive", 0.0)
        neu = score_dict.get("neutral", 0.0)
        neg = score_dict.get("negative", 0.0)

        sentiment = max(score_dict, key=score_dict.get)
        sentiment_score = pos - neg

        if sentiment == "positive":
            positive += 1
        elif sentiment == "negative":
            negative += 1
        else:
            neutral += 1

        score_values.append(sentiment_score)

        item_rows.append({
            "title": title,
            "sentiment": sentiment,
            "positive_score": pos,
            "neutral_score": neu,
            "negative_score": neg,
            "sentiment_score": sentiment_score,
            "method": "finbert",
        })

    score = float(np.mean(score_values)) if score_values else 0.0
    label = "긍정적" if score >= 0.25 else "부정적" if score <= -0.25 else "중립적"

    return {
        "positive_count": positive,
        "neutral_count": neutral,
        "negative_count": negative,
        "news_score": score,
        "news_label": label,
        "method": "finbert",
        "news_items": item_rows,
    }


def calculate_formula_valuation(features, news_score_info):
    current = features["current_price"]
    shares = features["shares"]
    fcf = features["fcf"]
    cash = features["cash"]
    debt = features["debt"]
    beta = features["beta"]
    eps = features["forward_eps"] if pd.notna(features["forward_eps"]) and features["forward_eps"] > 0 else features["trailing_eps"]

    growths = [x for x in [features["revenue_growth"], features["earnings_growth"]] if pd.notna(x)]
    blended_growth = np.mean(growths) if growths else np.nan

    dcf_price = np.nan
    discount_rate = np.nan
    terminal_growth = np.nan

    if pd.notna(fcf) and fcf > 0 and pd.notna(shares) and shares > 0:
        initial_growth = clamp(blended_growth if pd.notna(blended_growth) else 0.03, -0.03, 0.18)
        beta_use = 1.0 if pd.isna(beta) or beta <= 0 else clamp(beta, 0.7, 2.0)
        discount_rate = clamp(0.045 + beta_use * 0.055, 0.075, 0.16)
        terminal_growth = 0.025 if initial_growth >= 0 else 0.015

        years = 5
        fcf_now = fcf
        projected = []
        for year in range(1, years + 1):
            fade = year / years
            g = initial_growth * (1 - fade) + terminal_growth * fade
            fcf_now *= (1 + g)
            projected.append(fcf_now)

        pv_fcfs = [projected[i] / ((1 + discount_rate) ** (i + 1)) for i in range(years)]
        terminal_value = projected[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
        pv_terminal = terminal_value / ((1 + discount_rate) ** years)
        enterprise_value = sum(pv_fcfs) + pv_terminal
        equity_value = enterprise_value + (0 if pd.isna(cash) else cash) - (0 if pd.isna(debt) else debt)
        dcf_price = equity_value / shares

        if pd.notna(current) and current > 0:
            dcf_price = clamp(dcf_price, current * 0.5, current * 2.0)

    per_price = np.nan
    fair_pe = np.nan
    if pd.notna(eps) and eps > 0:
        current_forward_pe = features["forward_pe"] if pd.notna(features["forward_pe"]) and features["forward_pe"] > 0 else features["trailing_pe"]

        if pd.isna(blended_growth):
            growth_pe = 18
        elif blended_growth >= 0.20:
            growth_pe = 32
        elif blended_growth >= 0.10:
            growth_pe = 26
        elif blended_growth >= 0.03:
            growth_pe = 20
        else:
            growth_pe = 13

        if pd.notna(current_forward_pe) and current_forward_pe > 0:
            fair_pe = 0.50 * clamp(current_forward_pe, 6, 45) + 0.50 * clamp(growth_pe, 6, 45)
        else:
            fair_pe = clamp(growth_pe, 6, 45)

        per_price = eps * fair_pe

    ev_ebitda_price = np.nan
    if pd.notna(features["ebitda"]) and features["ebitda"] > 0 and pd.notna(features["ev_ebitda"]) and features["ev_ebitda"] > 0 and pd.notna(shares) and shares > 0:
        fair_ev_ebitda = clamp(features["ev_ebitda"], 5, 25)
        target_ev = features["ebitda"] * fair_ev_ebitda
        equity_value = target_ev - (0 if pd.isna(features["net_debt"]) else features["net_debt"])
        ev_ebitda_price = equity_value / shares

    psr_price = np.nan
    if pd.notna(features["total_revenue"]) and features["total_revenue"] > 0 and pd.notna(features["psr"]) and features["psr"] > 0 and pd.notna(shares) and shares > 0:
        fair_psr = clamp(features["psr"], 0.3, 18)
        psr_price = features["total_revenue"] * fair_psr / shares

    relative_price = weighted_average([per_price, ev_ebitda_price, psr_price], [0.45, 0.35, 0.20])

    growth_price = np.nan
    if pd.notna(eps) and eps > 0 and pd.notna(blended_growth):
        fair_growth_pe = clamp(max(blended_growth * 100, 1) * 1.15, 8, 40)
        growth_price = eps * fair_growth_pe

    base_target = weighted_average([dcf_price, relative_price, growth_price], [0.35, 0.45, 0.20])

    quality_adj = 0.0
    q_reasons = []
    if pd.notna(features["roe"]):
        if features["roe"] >= 0.20:
            quality_adj += 0.02
            q_reasons.append("ROE 우수")
        elif features["roe"] < 0:
            quality_adj -= 0.03
            q_reasons.append("ROE 음수")

    if pd.notna(features["fcf_yield"]):
        if features["fcf_yield"] >= 0.04:
            quality_adj += 0.02
            q_reasons.append("FCF Yield 양호")
        elif features["fcf_yield"] < 0:
            quality_adj -= 0.03
            q_reasons.append("FCF Yield 음수")

    if pd.notna(features["net_debt_to_ebitda"]):
        if features["net_debt_to_ebitda"] > 4:
            quality_adj -= 0.03
            q_reasons.append("부채 부담 높음")
        elif features["net_debt_to_ebitda"] < 1:
            quality_adj += 0.01
            q_reasons.append("부채 부담 낮음")

    quality_adj = clamp(quality_adj, -0.05, 0.05)
    news_adj = clamp(news_score_info["news_score"] * 0.05, -0.05, 0.05)

    tech = features.get("technical", {})
    tech_adj = 0.0
    tech_reasons = []

    week_pos = tech.get("week_52_position", np.nan)
    rsi = tech.get("rsi14", np.nan)
    price_vs_ma200 = tech.get("price_vs_ma200", np.nan)

    if pd.notna(week_pos):
        if week_pos >= 0.85:
            tech_adj -= 0.04
            tech_reasons.append("52주 상단권")
        elif week_pos <= 0.20:
            tech_adj += 0.04
            tech_reasons.append("52주 하단권")

    if pd.notna(rsi):
        if rsi >= 70:
            tech_adj -= 0.03
            tech_reasons.append("RSI 과매수")
        elif rsi <= 30:
            tech_adj += 0.03
            tech_reasons.append("RSI 과매도")

    if pd.notna(price_vs_ma200):
        if price_vs_ma200 >= 0.20:
            tech_adj -= 0.03
            tech_reasons.append("200일선 대비 과도한 상승")
        elif price_vs_ma200 <= -0.20:
            tech_adj += 0.03
            tech_reasons.append("200일선 대비 과도한 하락")

    tech_adj = clamp(tech_adj, -0.10, 0.10)
    total_adj = clamp(quality_adj + news_adj + tech_adj, -0.15, 0.15)
    formula_target = base_target * (1 + total_adj) if pd.notna(base_target) else np.nan
    formula_upside = (formula_target - current) / current if pd.notna(formula_target) and pd.notna(current) and current > 0 else np.nan

    return {
        "dcf_price": dcf_price,
        "per_price": per_price,
        "ev_ebitda_price": ev_ebitda_price,
        "psr_price": psr_price,
        "relative_price": relative_price,
        "growth_price": growth_price,
        "base_target": base_target,
        "quality_adjustment": quality_adj,
        "quality_reason": "; ".join(q_reasons) if q_reasons else "중립",
        "news_adjustment": news_adj,
        "news_reason": news_score_info["news_label"],
        "technical_adjustment": tech_adj,
        "technical_reason": "; ".join(tech_reasons) if tech_reasons else "중립",
        "total_adjustment": total_adj,
        "formula_target": formula_target,
        "formula_upside": formula_upside,
        "formula_opinion": rating_from_upside(formula_upside),
        "discount_rate": discount_rate,
        "terminal_growth": terminal_growth,
        "fair_pe": fair_pe,
    }


# =====================================================
# 컨센서스, LLM, 차트
# =====================================================

def build_consensus(data, features, formula_target):
    info = data["info"]
    targets = data.get("analyst_targets") or {}

    def get_target(*keys):
        for k in keys:
            if isinstance(targets, dict):
                v = to_float(targets.get(k, np.nan))
                if pd.notna(v):
                    return v
        for k in keys:
            v = to_float(safe_get(info, k, np.nan))
            if pd.notna(v):
                return v
        return np.nan

    low = get_target("low", "targetLowPrice")
    high = get_target("high", "targetHighPrice")
    mean = get_target("mean", "targetMeanPrice")
    median = get_target("median", "targetMedianPrice")
    count = to_float(safe_get(info, "numberOfAnalystOpinions"))

    midpoint = (low + high) / 2 if pd.notna(low) and pd.notna(high) and high >= low else np.nan
    current = features["current_price"]
    mean_upside = (mean - current) / current if pd.notna(mean) and pd.notna(current) and current > 0 else np.nan

    if pd.notna(formula_target) and pd.notna(midpoint) and midpoint > 0:
        diff = formula_target - midpoint
        diff_pct = diff / midpoint
        half_range = (high - low) / 2 if pd.notna(high) and pd.notna(low) else np.nan
        if pd.notna(half_range) and half_range > 0:
            agreement = clamp(100 - 50 * abs(formula_target - midpoint) / half_range, 0, 100)
        else:
            agreement = clamp(100 - abs(diff_pct) * 200, 0, 100)
    else:
        diff = np.nan
        diff_pct = np.nan
        agreement = np.nan

    if pd.isna(agreement):
        level = "판단 불가"
    elif agreement >= 85:
        level = "매우 높음"
    elif agreement >= 70:
        level = "높음"
    elif agreement >= 50:
        level = "보통"
    elif agreement >= 30:
        level = "낮음"
    else:
        level = "매우 낮음"

    recs = data.get("recommendations")
    rec_summary = {}
    if isinstance(recs, pd.DataFrame) and not recs.empty:
        try:
            latest = recs.iloc[-1]
            for k in ["strongBuy", "buy", "hold", "sell", "strongSell"]:
                if k in latest.index:
                    rec_summary[k] = int(latest.get(k, 0) or 0)
        except Exception:
            pass

    total = sum(rec_summary.values()) if rec_summary else 0
    buy_ratio = (rec_summary.get("strongBuy", 0) + rec_summary.get("buy", 0)) / total if total else np.nan
    hold_ratio = rec_summary.get("hold", 0) / total if total else np.nan
    sell_ratio = (rec_summary.get("sell", 0) + rec_summary.get("strongSell", 0)) / total if total else np.nan

    return {
        "low": low, "high": high, "mean": mean, "median": median, "midpoint": midpoint,
        "count": count, "mean_upside": mean_upside, "diff": diff, "diff_pct": diff_pct,
        "agreement": agreement, "level": level, "rec_summary": rec_summary,
        "buy_ratio": buy_ratio, "hold_ratio": hold_ratio, "sell_ratio": sell_ratio,
        "recommendations": recs, "upgrades_downgrades": data.get("upgrades_downgrades")
    }


def get_api_key():
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass
    return os.getenv("OPENAI_API_KEY", "")


@st.cache_data(ttl=60 * 30, show_spinner=False)
def list_gateway_openai_models(api_key):
    if not api_key:
        return []
    try:
        client = OpenAI(api_key=api_key, base_url=FACTCHAT_BASE_URL)
        models = client.models.list()
        result = []
        for m in models.data:
            model_id = getattr(m, "id", None)
            owned_by = getattr(m, "owned_by", "")
            if model_id and str(owned_by).lower() == "openai":
                result.append(model_id)
        return result
    except Exception:
        return []


def get_gateway_model_name():
    try:
        if "MODEL_NAME_OPENAI" in st.secrets:
            return st.secrets["MODEL_NAME_OPENAI"]
    except Exception:
        pass

    env_model = os.getenv("MODEL_NAME_OPENAI")
    if env_model:
        return env_model

    openai_models = list_gateway_openai_models(get_api_key())
    preferred = ["gpt-5.4-mini", "gpt-5.4", "gpt-5.4-nano", "gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"]
    for model in preferred:
        if model in openai_models:
            return model
    if openai_models:
        return openai_models[0]
    return DEFAULT_MODEL



def build_news_context_for_llm(news_df):
    """
    LLM 뉴스 감성분석용 입력.
    URL은 제외하고 제목/요약/출처/발행시각만 전달한다.
    """
    if news_df is None or news_df.empty:
        return []

    rows = []
    for _, row in news_df.head(12).iterrows():
        rows.append({
            "title": row.get("title", ""),
            "summary": row.get("summary", ""),
            "publisher": row.get("publisher", ""),
            "published_time": row.get("published_time", ""),
        })
    return rows


def generate_llm_news_sentiment(news_df):
    """
    FinBERT와 비교하기 위한 LLM 기반 뉴스 감성분석.
    뉴스 분석만 수행하고, URL은 사용하지 않는다.
    """
    if news_df is None or news_df.empty:
        return {
            "positive_count": 0,
            "neutral_count": 0,
            "negative_count": 0,
            "news_score": 0.0,
            "news_label": "뉴스 없음",
            "method": "llm",
            "summary": "뉴스 없음",
            "news_items": [],
        }

    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(".streamlit/secrets.toml 또는 환경변수에 OPENAI_API_KEY가 없습니다.")

    client = OpenAI(api_key=api_key, base_url=FACTCHAT_BASE_URL)
    selected_model = get_gateway_model_name()
    news_payload = build_news_context_for_llm(news_df)

    system_msg = """
너는 금융 뉴스 감성분석 전문가다.
입력된 뉴스 제목과 요약만 보고 각 뉴스가 해당 종목 주가에 미칠 감성을 positive, neutral, negative 중 하나로 분류한다.
출력은 반드시 JSON 객체 하나로만 한다.
URL은 사용하지 않는다.
"""

    user_msg = f"""
아래 뉴스 목록을 분석하라.

필수 JSON 스키마:
{{
  "positive_count": number,
  "neutral_count": number,
  "negative_count": number,
  "news_score": number,
  "news_label": "긍정적|중립적|부정적|뉴스 없음",
  "summary": "string",
  "news_items": [
    {{
      "title": "string",
      "sentiment": "positive|neutral|negative",
      "confidence": number,
      "reason": "string",
      "sentiment_score": number
    }}
  ]
}}

계산 기준:
- positive = +1, neutral = 0, negative = -1
- news_score = 각 뉴스 sentiment_score 평균
- confidence는 0~1 사이
- summary에는 전체 뉴스 분위기를 한국어로 2~3문장 요약

뉴스:
{json.dumps(news_payload, ensure_ascii=False, indent=2, default=str)}
"""

    try:
        response = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
    except Exception:
        response = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": system_msg + "\n반드시 순수 JSON 객체만 출력하라."},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
        )

    result = extract_json(response.choices[0].message.content)

    items = result.get("news_items", [])
    positive = int(result.get("positive_count", 0) or 0)
    neutral = int(result.get("neutral_count", 0) or 0)
    negative = int(result.get("negative_count", 0) or 0)

    # 카운트가 비어 있으면 items 기준으로 재계산
    if items and (positive + neutral + negative == 0):
        positive = sum(1 for item in items if item.get("sentiment") == "positive")
        neutral = sum(1 for item in items if item.get("sentiment") == "neutral")
        negative = sum(1 for item in items if item.get("sentiment") == "negative")

    score_values = []
    clean_items = []
    for item in items:
        sentiment = item.get("sentiment", "neutral")
        if sentiment == "positive":
            each_score = 1.0
        elif sentiment == "negative":
            each_score = -1.0
        else:
            each_score = 0.0

        if "sentiment_score" in item:
            each_score = to_float(item.get("sentiment_score"), each_score)

        score_values.append(each_score)
        clean_items.append({
            "title": item.get("title", ""),
            "sentiment": sentiment,
            "confidence": to_float(item.get("confidence"), np.nan),
            "reason": item.get("reason", ""),
            "sentiment_score": each_score,
            "method": "llm",
        })

    score = float(np.mean(score_values)) if score_values else to_float(result.get("news_score"), 0.0)

    if score >= 0.25:
        label = "긍정적"
    elif score <= -0.25:
        label = "부정적"
    else:
        label = "중립적"

    return {
        "positive_count": positive,
        "neutral_count": neutral,
        "negative_count": negative,
        "news_score": score,
        "news_label": result.get("news_label", label) or label,
        "method": "llm",
        "summary": result.get("summary", ""),
        "news_items": clean_items,
    }


def llm_news_error_result(error_message):
    return {
        "positive_count": "연결에러",
        "neutral_count": "연결에러",
        "negative_count": "연결에러",
        "news_score": "연결에러",
        "news_label": "연결에러",
        "method": "llm",
        "summary": f"연결에러: {error_message}",
        "news_items": [],
    }


def make_context(features, formula, consensus, news_df, news_score):
    top_news = news_df.head(10).to_dict(orient="records") if news_df is not None and not news_df.empty else []
    return {
        "metadata": {
            "symbol": features["symbol"],
            "company_name": features["company_name"],
            "sector": features["sector"],
            "industry": features["industry"],
            "data_as_of": datetime.now(timezone.utc).isoformat(),
        },
        "market": {
            "current_price": features["current_price"],
            "market_cap": features["market_cap"],
            "enterprise_value": features["enterprise_value"],
            "beta": features["beta"],
            "currency": features["currency"],
        },
        "financials": {
            "total_revenue": features["total_revenue"],
            "operating_income": features["operating_income"],
            "net_income": features["net_income"],
            "ebitda": features["ebitda"],
            "free_cash_flow": features["fcf"],
            "cash": features["cash"],
            "debt": features["debt"],
            "net_debt": features["net_debt"],
        },
        "multiples": {
            "trailing_pe": features["trailing_pe"],
            "forward_pe": features["forward_pe"],
            "pbr": features["pbr"],
            "psr": features["psr"],
            "ev_revenue": features["ev_revenue"],
            "ev_ebitda": features["ev_ebitda"],
        },
        "growth_profitability": {
            "revenue_growth": features["revenue_growth"],
            "earnings_growth": features["earnings_growth"],
            "operating_margin": features["operating_margin"],
            "profit_margin": features["profit_margin"],
            "roe": features["roe"],
            "roa": features["roa"],
            "fcf_yield": features["fcf_yield"],
            "fcf_margin": features["fcf_margin"],
        },
        "technical": features["technical"],
        "formula_valuation": formula,
        "analyst_consensus": {
            "low": consensus["low"],
            "high": consensus["high"],
            "mean": consensus["mean"],
            "median": consensus["median"],
            "midpoint": consensus["midpoint"],
            "mean_upside": consensus["mean_upside"],
            "agreement_score": consensus["agreement"],
            "agreement_level": consensus["level"],
            "buy_ratio": consensus["buy_ratio"],
            "hold_ratio": consensus["hold_ratio"],
            "sell_ratio": consensus["sell_ratio"],
        },
        "news_sentiment_keyword": news_score,
        "recent_news": top_news,
    }


def extract_json(text):
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}
    return {}


def generate_llm_analysis(context):
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(".streamlit/secrets.toml 또는 환경변수에 OPENAI_API_KEY가 없습니다.")

    client = OpenAI(api_key=api_key, base_url=FACTCHAT_BASE_URL)

    system_msg = """
너는 금융 리서치 애널리스트다.
제공된 JSON 데이터만 사용해서 주식 분석을 수행한다.
숫자를 임의로 만들지 않는다.
데이터가 없으면 데이터 부족이라고 쓴다.
formula_valuation은 자체 밸류에이션 결과이며, 너는 별도의 LLM 관점 목표주가와 투자의견을 산출한다.
최종 출력은 반드시 JSON 객체 하나로만 한다.
"""

    user_msg = f"""
아래 데이터를 바탕으로 LLM 관점의 주식분석 결과를 JSON으로 작성하라.

필수 JSON 스키마:
{{
  "llm_target_price": number,
  "llm_upside": number,
  "llm_opinion": "강한 매수 후보|매수 후보|보유 우위|중립|비중 축소 검토|고평가 / 주의|판단 불가",
  "confidence": number,
  "summary": "string",
  "bull_points": ["string"],
  "bear_points": ["string"],
  "key_risks": ["string"],
  "comparison_to_formula": "string",
  "report_markdown": "string"
}}

작성 기준:
- llm_target_price는 현재가, 재무, 성장성, 밸류에이션, 기술적 지표, 뉴스, 애널리스트 컨센서스를 종합한 너의 독립적 판단값이다.
- formula_valuation의 목표가는 그대로 베끼지 말고, 차이가 난다면 이유를 comparison_to_formula에 설명한다.
- llm_upside = (llm_target_price - current_price) / current_price 로 계산한다.
- confidence는 0~1 사이.
- report_markdown은 한국어 Markdown 형식의 간단 리포트다.

데이터:
{json.dumps(context, ensure_ascii=False, indent=2, default=str)}
"""

    selected_model = get_gateway_model_name()

    try:
        response = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
    except Exception:
        response = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": system_msg + "\n반드시 순수 JSON 객체만 출력하라."},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
        )

    content = response.choices[0].message.content
    result = extract_json(content)

    if "llm_target_price" in result and "llm_upside" not in result:
        cur = context["market"]["current_price"]
        target = to_float(result["llm_target_price"])
        result["llm_upside"] = (target - cur) / cur if pd.notna(target) and pd.notna(cur) and cur > 0 else np.nan

    return result


def filter_history_by_months(hist, months):
    """
    전체 12개월 기본 수집 데이터에서 차트 표시 기간만 별도로 조정.
    24/60개월 선택 시 현재 저장된 history 범위가 부족하면 가능한 범위만 표시.
    """
    if hist is None or hist.empty:
        return hist

    try:
        end_date = hist.index.max()
        start_date = end_date - pd.DateOffset(months=int(months))
        return hist[hist.index >= start_date]
    except Exception:
        return hist


def make_chart(hist, symbol, formula, consensus, llm_result):
    if hist is None or hist.empty:
        return None

    fig = go.Figure()

    close_values = hist["Close"].dropna().tolist()
    y_values = list(close_values)

    fig.add_trace(go.Scatter(
        x=hist.index,
        y=hist["Close"],
        mode="lines",
        name="종가",
        line=dict(color="#4fc3f7", width=2.8)
    ))

    if len(hist) >= 50:
        ma50 = hist["Close"].rolling(50).mean()
        y_values += ma50.dropna().tolist()
        fig.add_trace(go.Scatter(
            x=hist.index,
            y=ma50,
            mode="lines",
            name="MA50",
            line=dict(color="#00e5ff", width=2, dash="dot")
        ))

    if len(hist) >= 200:
        ma200 = hist["Close"].rolling(200).mean()
        y_values += ma200.dropna().tolist()
        fig.add_trace(go.Scatter(
            x=hist.index,
            y=ma200,
            mode="lines",
            name="MA200",
            line=dict(color="#76ff03", width=2, dash="dot")
        ))

    target_lines = [
        ("자체 밸류에이션 목표주가", formula.get("formula_target"), "#ff4081", "dash", 3.2),
        ("LLM 목표주가", to_float(llm_result.get("llm_target_price")) if llm_result else np.nan, "#ffff00", "solid", 3.8),
        ("애널리스트 평균 목표가", consensus.get("mean"), "#e040fb", "dot", 3.2),
    ]

    for name, value, color, dash, width in target_lines:
        if pd.notna(value) and value > 0:
            y_values.append(float(value))
            fig.add_hline(
                y=value,
                line_dash=dash,
                line_width=width,
                line_color=color,
                annotation_text=f"{name}: {fmt_num(value)}",
                annotation_position="top left",
                annotation_font_color=color,
                annotation_bgcolor="rgba(14,17,23,0.85)",
            )

    if y_values:
        y_min = min(y_values)
        y_max = max(y_values)
        y_pad = (y_max - y_min) * 0.20 if y_max > y_min else max(y_max * 0.20, 1)
        y_range = [max(0, y_min - y_pad), y_max + y_pad]
    else:
        y_range = None

    fig.update_layout(
        title=f"{symbol} 가격 추이 및 목표주가 비교",
        height=620,
        hovermode="x unified",
        legend=dict(orientation="h", font=dict(color="#f5f7fa")),
        margin=dict(l=20, r=20, t=80, b=20),
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font=dict(color="#f5f7fa"),
        xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d"),
        yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", range=y_range),
    )
    return fig


# =====================================================
# UI
# =====================================================

st.title("📈 LLM 기반 주식투자 리포트 생성 대시보드")
st.caption("티커 검색만으로 자체 밸류에이션, 뉴스 감성분석, LLM 리포트를 자동 생성합니다.")

st.markdown("### 종목 검색")

search_col, button_col = st.columns([5, 1])

with search_col:
    input_symbol = st.text_input(
        "주식 티커 또는 회사명 입력",
        value=st.session_state.get("search_input", ""),
        placeholder="예: AAPL, Apple, TSLA, Tesla, 005930.KS",
        label_visibility="collapsed",
    )

with button_col:
    submitted = st.button("검색", type="primary", use_container_width=True)

st.session_state["search_input"] = input_symbol

suggestions = get_ticker_suggestions(input_symbol)

if suggestions and not st.session_state.get("active_symbol"):
    st.caption("추천 검색어")
    sug_cols = st.columns(min(len(suggestions), 5))
    for i, (ticker, name) in enumerate(suggestions[:5]):
        with sug_cols[i % len(sug_cols)]:
            if st.button(format_suggestion(ticker, name), key=f"init_sug_{ticker}", use_container_width=True):
                st.session_state["active_symbol"] = ticker
                st.session_state["search_input"] = ticker
                st.session_state["months"] = 12
                st.session_state.pop("llm_result", None)
                st.session_state.pop("llm_error", None)
                st.session_state.pop("llm_news_score", None)
                st.session_state.pop("llm_news_error", None)
                st.session_state.pop("llm_news_analysis_key", None)
                st.session_state["auto_run_llm"] = True
                st.rerun()
elif suggestions:
    with st.expander("추천 검색어 보기", expanded=False):
        sug_cols = st.columns(min(len(suggestions), 5))
        for i, (ticker, name) in enumerate(suggestions[:10]):
            with sug_cols[i % len(sug_cols)]:
                if st.button(format_suggestion(ticker, name), key=f"sug_{ticker}_{i}", use_container_width=True):
                    st.session_state["active_symbol"] = ticker
                    st.session_state["search_input"] = ticker
                    st.session_state["months"] = 12
                    st.session_state.pop("llm_result", None)
                    st.session_state.pop("llm_error", None)
                    st.session_state.pop("llm_news_score", None)
                    st.session_state.pop("llm_news_error", None)
                    st.session_state.pop("llm_news_analysis_key", None)
                    st.session_state["auto_run_llm"] = True
                    st.rerun()

if submitted:
    cleaned_symbol = input_symbol.strip().upper()
    if cleaned_symbol:
        # 입력값이 추천 목록의 회사명일 경우 첫 번째 매칭 티커 사용
        matched = get_ticker_suggestions(cleaned_symbol, limit=1)
        if matched and not cleaned_symbol.endswith(".KS") and not any(ch.isdigit() for ch in cleaned_symbol):
            # 회사명으로 검색한 경우 매칭 티커 사용
            selected = matched[0][0]
        else:
            selected = cleaned_symbol

        st.session_state["active_symbol"] = selected
        st.session_state["search_input"] = selected
        st.session_state["months"] = 12
        st.session_state.pop("llm_result", None)
        st.session_state.pop("llm_error", None)
        st.session_state.pop("llm_news_score", None)
        st.session_state.pop("llm_news_error", None)
        st.session_state.pop("llm_news_analysis_key", None)
        st.session_state["auto_run_llm"] = True
        st.rerun()
    else:
        st.warning("티커를 입력하세요.")

if "active_symbol" not in st.session_state or not st.session_state.get("active_symbol"):
    st.info("상단 검색창에 티커 또는 회사명을 입력하거나 추천 검색어를 선택하세요.")
    st.stop()

symbol = st.session_state.get("active_symbol", "").upper()
months = 12

with st.spinner(f"{symbol} 데이터 수집 및 자체 밸류에이션 분석 중..."):
    data = fetch_data(symbol, months)
    features = build_features(data)
    news_df = parse_news(data["news"], symbol)
    news_score = keyword_news_sentiment(news_df)

    news_analysis_key = f"news_{symbol}_{months}"
    if st.session_state.get("llm_news_analysis_key") != news_analysis_key:
        try:
            with st.spinner("LLM 뉴스 감성분석 중..."):
                st.session_state["llm_news_score"] = generate_llm_news_sentiment(news_df)
                st.session_state["llm_news_error"] = None
                st.session_state["llm_news_analysis_key"] = news_analysis_key
        except Exception as e:
            st.session_state["llm_news_score"] = llm_news_error_result(str(e))
            st.session_state["llm_news_error"] = str(e)
            st.session_state["llm_news_analysis_key"] = news_analysis_key

    llm_news_score = st.session_state.get("llm_news_score", llm_news_error_result("미실행"))

    formula = calculate_formula_valuation(features, news_score)
    consensus = build_consensus(data, features, formula.get("formula_target"))
    context = make_context(features, formula, consensus, news_df, news_score)

current_analysis_key = make_analysis_key(symbol, months)

if st.session_state.get("auto_run_llm") or st.session_state.get("llm_analysis_key") != current_analysis_key:
    try:
        with st.spinner("LLM 리포트 자동 조회 중..."):
            st.session_state["llm_result"] = generate_llm_analysis(context)
            st.session_state["llm_error"] = None
            st.session_state["llm_analysis_key"] = current_analysis_key
            st.session_state["auto_run_llm"] = False
    except Exception as e:
        st.session_state["llm_result"] = {
            "llm_target_price": None,
            "llm_upside": None,
            "llm_opinion": "연결에러",
            "confidence": None,
            "summary": "연결에러",
            "comparison_to_formula": "연결에러",
            "report_markdown": "연결에러",
        }
        st.session_state["llm_error"] = str(e)
        st.session_state["llm_analysis_key"] = current_analysis_key
        st.session_state["auto_run_llm"] = False

if features["company_name"] == symbol and (pd.isna(features["current_price"]) or features["current_price"] <= 0):
    st.error("데이터를 찾을 수 없습니다. 티커를 다시 확인하세요.")
    st.stop()

llm_result = st.session_state.get("llm_result", {})

st.subheader(f"{features['company_name']} ({symbol})")
st.caption(f"데이터 수집 시각 UTC: {data['fetched_at']}")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("현재가", fmt_money(features["current_price"], features["currency"]))
c2.metric("자체 밸류에이션 목표주가", fmt_money(formula["formula_target"], features["currency"]))
c3.metric("자체 밸류에이션 상승여력", fmt_pct(formula["formula_upside"]))
c4.metric("LLM 목표주가", fmt_money(to_float(llm_result.get("llm_target_price")), features["currency"]) if llm_result and llm_result.get("llm_target_price") is not None else "연결에러")
c5.metric("LLM 투자의견", llm_result.get("llm_opinion", "연결에러") if llm_result else "연결에러")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 종합 비교",
    "🧮 수집 데이터/지표",
    "👥 애널리스트 컨센서스",
    "📰 뉴스",
    "🧾 JSON"
])

with tab1:
    chart_top_col, _ = st.columns([1, 3])
    with chart_top_col:
        chart_months = st.selectbox(
            "차트 표시 기간",
            [3, 6, 12, 24, 60],
            index=2,
            key=f"chart_months_{symbol}",
            help="차트에 표시할 가격 데이터 기간입니다."
        )

    chart_hist = filter_history_by_months(data["history_long"], chart_months)
    fig = make_chart(chart_hist, symbol, formula, consensus, llm_result)
    if fig:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("차트 데이터가 없습니다.")

    st.markdown("### 자체 밸류에이션 vs LLM 분석 결과")
    left_cmp, right_cmp = st.columns(2)

    with left_cmp:
        st.markdown("#### 자체 밸류에이션")
        show_df(table_df([
            ("현재가", features["current_price"], "분석 기준 가격"),
            ("자체 밸류에이션 목표주가", formula["formula_target"], "밸류에이션 + 뉴스 + 기술적 분석 기반"),
            ("자체 밸류에이션 상승여력", formula["formula_upside"], "자체 밸류에이션 목표주가 기준"),
            ("자체 밸류에이션 투자의견", formula["formula_opinion"], "상승여력 기준 등급"),
            ("애널리스트 평균 목표가", consensus["mean"], "시장 컨센서스 평균"),
            ("애널리스트 중간 목표가", consensus["midpoint"], "최저/최고 목표가의 중간값"),
        ]), use_container_width=True)

    with right_cmp:
        st.markdown("#### LLM 분석 결과")
        llm_target = llm_display_value(llm_result, "llm_target_price")
        llm_upside = llm_display_value(llm_result, "llm_upside")
        llm_confidence = llm_display_value(llm_result, "confidence")
        show_df(table_df([
            ("현재가", features["current_price"], "분석 기준 가격"),
            ("LLM 목표주가", to_float(llm_target) if llm_target != "연결에러" else "연결에러", "LLM이 원자료를 종합해 산출한 독립 목표가"),
            ("LLM 상승여력", to_float(llm_upside) if llm_upside != "연결에러" else "연결에러", "LLM 목표주가 기준"),
            ("투자의견", llm_result.get("llm_opinion", "연결에러") if llm_result else "연결에러", "LLM 종합 의견"),
            ("신뢰도", to_float(llm_confidence) if llm_confidence != "연결에러" else "연결에러", "LLM 응답 신뢰도"),
        ]), use_container_width=True)

    st.markdown("### 자체 밸류에이션 세부 구성")
    show_df(table_df([
        ("DCF 목표주가", formula["dcf_price"], "미래 FCF 할인 기반. FCF가 안정적일수록 신뢰도가 높음"),
        ("PER 기반 목표주가", formula["per_price"], "EPS와 적정 PER을 적용. PER이 높으면 고평가 가능성이 있음"),
        ("EV/EBITDA 목표주가", formula["ev_ebitda_price"], "영업현금창출력 대비 기업가치 평가"),
        ("PSR 목표주가", formula["psr_price"], "매출 대비 시가총액. 적자기업 보조 지표로 활용 가능"),
        ("상대가치 목표주가", formula["relative_price"], "PER, EV/EBITDA, PSR 종합"),
        ("성장성 목표주가", formula["growth_price"], "매출·이익 성장률 기반 성장 프리미엄 반영"),
        ("기본 목표주가", formula["base_target"], "DCF 35% + 상대가치 45% + 성장성 20%"),
        ("품질 보정률", formula["quality_adjustment"], formula["quality_reason"]),
        ("뉴스 보정률", formula["news_adjustment"], formula["news_reason"]),
        ("기술적 보정률", formula["technical_adjustment"], formula["technical_reason"]),
        ("총 보정률", formula["total_adjustment"], "품질 + 뉴스 + 기술적 보정을 -15%~+15%로 제한"),
    ]), use_container_width=True)

    st.markdown("### LLM 종합 리포트")
    if st.session_state.get("llm_error"):
        st.warning(f"LLM 연결 오류: {st.session_state.get('llm_error')}")

    if llm_result:
        show_df(table_df([
            ("LLM 목표주가", to_float(llm_result.get("llm_target_price")) if llm_result.get("llm_target_price") is not None else "연결에러", "LLM이 데이터 전체를 보고 산출한 독립 목표가"),
            ("LLM 상승여력", to_float(llm_result.get("llm_upside")) if llm_result.get("llm_upside") is not None else "연결에러", "LLM 목표가 기준 상승여력"),
            ("LLM 투자의견", llm_result.get("llm_opinion", "연결에러"), "LLM 종합 판단"),
            ("LLM 신뢰도", to_float(llm_result.get("confidence")) if llm_result.get("confidence") is not None else "연결에러", "LLM 응답 신뢰도"),
        ]), use_container_width=True)

        weighting = llm_result.get("valuation_weighting", {}) if isinstance(llm_result.get("valuation_weighting", {}), dict) else {}
        if weighting:
            st.markdown("#### 종목 특성별 가중치 판단")
            show_df(table_df([
                ("가치평가 가중치", weighting.get("value_weight", np.nan), "PER, EV/EBITDA, PSR, DCF 등 전통 밸류에이션 비중"),
                ("성장성 가중치", weighting.get("growth_weight", np.nan), "매출·이익 성장률, 시장 확대 가능성 비중"),
                ("수익성/품질 가중치", weighting.get("quality_weight", np.nan), "ROE, 마진, FCF 등 기업의 질 비중"),
                ("기술적 분석 가중치", weighting.get("technical_weight", np.nan), "추세, RSI, 이동평균 등 시장 흐름 비중"),
                ("뉴스 가중치", weighting.get("news_weight", np.nan), "최근 뉴스와 이벤트 민감도 비중"),
                ("컨센서스 가중치", weighting.get("analyst_consensus_weight", np.nan), "애널리스트 목표가와 의견 비중"),
            ]), use_container_width=True)
            st.write(weighting.get("weighting_reason", ""))

        st.markdown("#### LLM 요약")
        st.write(llm_result.get("summary", "연결에러"))

        st.markdown("#### LLM 리포트")
        st.markdown(llm_result.get("report_markdown", "연결에러"))

        st.download_button(
            "LLM 분석 JSON 다운로드",
            data=json.dumps(llm_result, ensure_ascii=False, indent=2, default=str),
            file_name=f"{symbol}_llm_analysis.json",
            mime="application/json",
        )
    else:
        st.info("LLM 분석 결과가 아직 없습니다. 검색 실행 시 자동 조회됩니다.")

with tab2:
    st.markdown("### 주요 수집 데이터 및 해석")
    show_df(table_df([
        ("현재가", features["current_price"], "현재 시장에서 거래되는 가격. 목표주가와 비교해 상승여력을 계산"),
        ("시가총액", features["market_cap"], "기업의 시장가치. 대형주는 안정적이나 성장률이 둔화될 수 있음"),
        ("EV", features["enterprise_value"], "시가총액에 순부채를 반영한 기업가치"),
        ("PER", features["trailing_pe"], "순이익 대비 주가 수준. 높으면 고평가 가능성이 있으나 성장주에는 높게 형성될 수 있음"),
        ("Forward PER", features["forward_pe"], "예상 EPS 기준 PER. 현재 PER보다 낮으면 이익 성장 기대가 반영된 것일 수 있음"),
        ("PBR", features["pbr"], "순자산 대비 주가. 금융·자산주에서 중요하며 높으면 자산 대비 비싸게 평가될 수 있음"),
        ("PSR", features["psr"], "매출 대비 주가. 적자기업이나 성장기업 평가에 보조적으로 사용"),
        ("EV/EBITDA", features["ev_ebitda"], "영업현금창출력 대비 기업가치. 낮으면 상대적 저평가 가능성"),
        ("매출 성장률", features["revenue_growth"], "높을수록 성장성은 좋지만, 성장 둔화 시 멀티플 하락 가능"),
        ("이익 성장률", features["earnings_growth"], "이익 증가 속도. 매출보다 이익 성장이 더 중요하게 평가될 수 있음"),
        ("영업이익률", features["operating_margin"], "본업의 수익성. 높을수록 가격 결정력과 비용 효율성이 좋다고 해석"),
        ("순이익률", features["profit_margin"], "최종 수익성. 낮거나 음수면 비용·세금·금융비용 부담 확인 필요"),
        ("ROE", features["roe"], "자본 대비 이익창출력. 높을수록 효율적이지만 과도한 부채 때문인지 확인 필요"),
        ("FCF Yield", features["fcf_yield"], "시가총액 대비 잉여현금흐름. 높을수록 현금창출력 대비 저평가 가능성"),
        ("FCF 마진", features["fcf_margin"], "매출 중 실제 현금으로 남는 비율. 높을수록 질 좋은 이익 가능성"),
        ("순부채/EBITDA", features["net_debt_to_ebitda"], "부채 상환 부담. 높을수록 재무 리스크 확대"),
        ("베타", features["beta"], "시장 대비 변동성. 1보다 크면 시장보다 민감하게 움직이는 경향"),
        ("RSI", features["technical"].get("rsi14", np.nan), "70 이상은 과매수, 30 이하는 과매도 참고"),
        ("52주 위치", features["technical"].get("week_52_position", np.nan), "1에 가까우면 52주 고점권, 0에 가까우면 저점권"),
        ("200일선 대비 위치", features["technical"].get("price_vs_ma200", np.nan), "장기 추세 대비 현재가 위치. 과도하게 높으면 단기 과열 가능"),
        ("연환산 변동성", features["technical"].get("volatility", np.nan), "주가 변동 위험. 높을수록 리스크가 큼"),
    ]), use_container_width=True)

    st.markdown("### 재무제표 원본")
    s1, s2, s3 = st.tabs(["손익계산서", "재무상태표", "현금흐름표"])
    with s1:
        show_financial_statement_note("income", features["currency"])
        show_df(format_financial_statement(data["income"]), use_container_width=True)
    with s2:
        show_financial_statement_note("balance", features["currency"])
        show_df(format_financial_statement(data["balance"]), use_container_width=True)
    with s3:
        show_financial_statement_note("cashflow", features["currency"])
        show_df(format_financial_statement(data["cashflow"]), use_container_width=True)

with tab3:
    st.markdown("### 애널리스트 컨센서스")
    show_df(table_df([
        ("최저 목표주가", consensus["low"], "가장 보수적 목표가"),
        ("최고 목표주가", consensus["high"], "가장 낙관적 목표가"),
        ("평균 목표주가", consensus["mean"], "애널리스트 컨센서스 평균"),
        ("중앙값 목표주가", consensus["median"], "극단값 영향을 줄인 목표가"),
        ("최저/최고 중간값", consensus["midpoint"], "목표가 범위의 중간값"),
        ("애널리스트 수", consensus["count"], "의견 제공 애널리스트 수"),
        ("평균 목표가 기준 상승여력", consensus["mean_upside"], "현재가 대비 컨센서스 상승여력"),
    ]), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("매수 의견 비중", fmt_pct(consensus["buy_ratio"]))
    c2.metric("보유 의견 비중", fmt_pct(consensus["hold_ratio"]))
    c3.metric("매도 의견 비중", fmt_pct(consensus["sell_ratio"]))

    if consensus["rec_summary"]:
        rec_df = normalize_recommendation_summary(consensus["rec_summary"])
        show_df(rec_df, use_container_width=True)
        st.bar_chart(rec_df.set_index("의견"))
    else:
        st.info("추천 의견 데이터가 없습니다.")

    st.markdown("### 기관별 의견")
    ud = consensus["upgrades_downgrades"]
    if isinstance(ud, pd.DataFrame) and not ud.empty:
        show_df(format_upgrades_downgrades_table(ud).head(30), use_container_width=True)
    else:
        st.info("업그레이드/다운그레이드 데이터가 없습니다.")

with tab4:
    st.markdown("### 뉴스 감성분석 비교")

    if st.session_state.get("llm_news_error"):
        st.warning(f"LLM 뉴스 감성분석 연결 오류: {st.session_state.get('llm_news_error')}")

    left_news, right_news = st.columns(2)

    with left_news:
        st.markdown("#### FinBERT 뉴스 감성분석")
        show_df(simple_table_df([
            ("긍정 뉴스 수", news_score["positive_count"]),
            ("중립 뉴스 수", news_score["neutral_count"]),
            ("부정 뉴스 수", news_score["negative_count"]),
            ("뉴스 감성점수", news_score["news_score"]),
            ("뉴스 해석", news_score["news_label"]),
        ]), use_container_width=True)

    with right_news:
        st.markdown("#### LLM 뉴스 감성분석")
        show_df(simple_table_df([
            ("긍정 뉴스 수", llm_news_score.get("positive_count", "연결에러")),
            ("중립 뉴스 수", llm_news_score.get("neutral_count", "연결에러")),
            ("부정 뉴스 수", llm_news_score.get("negative_count", "연결에러")),
            ("뉴스 감성점수", llm_news_score.get("news_score", "연결에러")),
            ("뉴스 해석", llm_news_score.get("news_label", "연결에러")),
        ]), use_container_width=True)

        if llm_news_score.get("summary"):
            st.markdown("##### LLM 뉴스 요약")
            st.write(llm_news_score.get("summary"))

    st.markdown("### 뉴스별 감성분석 비교")
    finbert_items = news_score.get("news_items", [])
    llm_items = llm_news_score.get("news_items", [])

    max_len = max(len(finbert_items), len(llm_items))
    compare_rows = []
    for i in range(max_len):
        f_item = finbert_items[i] if i < len(finbert_items) else {}
        l_item = llm_items[i] if i < len(llm_items) else {}
        title = f_item.get("title") or l_item.get("title") or ""
        compare_rows.append({
            "뉴스 제목": title,
            "FinBERT 감성": f_item.get("sentiment", "N/A"),
            "FinBERT 점수": f_item.get("sentiment_score", np.nan),
            "LLM 감성": l_item.get("sentiment", "연결에러" if llm_news_score.get("news_label") == "연결에러" else "N/A"),
            "LLM 점수": l_item.get("sentiment_score", "연결에러" if llm_news_score.get("news_label") == "연결에러" else np.nan),
            "LLM 판단 이유": l_item.get("reason", "연결에러" if llm_news_score.get("news_label") == "연결에러" else ""),
        })

    if compare_rows:
        show_df(pd.DataFrame(compare_rows), use_container_width=True)
    else:
        st.info("비교할 뉴스 데이터가 없습니다.")


with tab5:
    st.markdown("### LLM 입력 JSON")
    st.json(context)
    st.download_button(
        "context.json 다운로드",
        data=json.dumps(context, ensure_ascii=False, indent=2, default=str),
        file_name=f"{symbol}_context.json",
        mime="application/json",
    )
