# -*- coding: utf-8 -*-
"""
Customer Intelligence Dashboard — RFM Segmentation, Churn Prediction & Market Basket Analysis
=============================================================================================
Dashboard Streamlit (Tahap B) untuk Final Project DMV.
Hanya membaca file hasil notebook "DMV_Dashboard_Data_Export.ipynb" (Tahap A):
    dashboard_data/*.csv, models/*.joblib, dashboard_images/*.png
Semua teks tampilan berbahasa Inggris; komentar kode berbahasa Indonesia.

Jalankan:  streamlit run app.py
Tim: Danty Nuniez Zathalini (5003241008) · Hazel Raihan Gamisyah (5003241009) · Dita Amelia Risti (500324101011)
"""

import base64
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# =====================================================================
# 0. KONFIGURASI HALAMAN (harus perintah Streamlit pertama)
# =====================================================================
st.set_page_config(page_title="Customer Intelligence Dashboard", page_icon="🛍️",
                   layout="wide", initial_sidebar_state="expanded")

BASE_DIR = Path(__file__).parent


def _find_dir(folder, marker):
    """Pakai subfolder bila ada; jika file ter-upload langsung di folder utama repo, pakai folder utama."""
    sub = BASE_DIR / folder
    if (sub / marker).exists() or not (BASE_DIR / marker).exists():
        return sub
    return BASE_DIR


DATA_DIR = _find_dir("dashboard_data", "kpi_summary.csv")
MODEL_DIR = _find_dir("models", "churn.joblib")
IMG_DIR = _find_dir("dashboard_images", "dendrogram.png")
ASSET_DIR = BASE_DIR / "assets"

# =====================================================================
# 1. KONSTANTA: warna, tema halaman, gambar, ikon, animasi
# =====================================================================
# palet utama (referensi: Molten Lava · Brick Red · Deep Space Blue · Papaya Whip · Steel Blue)
LAVA, BRICK, NAVY, PAPAYA, STEEL = "#780000", "#C1121F", "#003049", "#FDF0D5", "#669BBC"
COLORS = {
    "lava": LAVA, "brick": BRICK, "navy": NAVY, "papaya": PAPAYA, "steel": STEEL,
    "navy_mid": "#1D4E6B", "steel_light": "#A9CCE3", "caramel": "#D9A86C", "papaya_deep": "#F1E3C8",
    # nama lama tetap ada supaya semua fungsi grafik tetap jalan
    "purple": NAVY, "pink": BRICK, "blue": "#1D4E6B", "sky": STEEL, "gold": "#D9A86C", "green": NAVY,
    "orange": "#D9A86C", "red": BRICK, "mint": "#A9CCE3", "indigo": "#002236",
    "ink": NAVY, "muted": "#5C7285", "cream": PAPAYA, "lavender": "#FFF8EB", "grid": "#EFE2C9",
}
SEG_ORDER = ["Champions", "Potential Loyalist", "At-Risk", "Lost"]
SEG_COLORS = {"Champions": BRICK, "Potential Loyalist": STEEL, "At-Risk": LAVA, "Lost": NAVY}
SEG_ICON = {"Champions": "crown", "Potential Loyalist": "seedling", "At-Risk": "warning", "Lost": "zzz"}
SEG_TAGLINE = {
    "Champions": "Our VIP shoppers",
    "Potential Loyalist": "Growing fans — one nudge away from loyalty",
    "At-Risk": "Slipping away… let's win them back!",
    "Lost": "Sleeping beauties — wake them gently",
}
PRIORITY_ORDER = ["1 Rescue", "2 Retain", "3 Low-cost campaign", "4 Monitor"]
PRIORITY_COLORS = {"1 Rescue": BRICK, "2 Retain": NAVY, "3 Low-cost campaign": STEEL, "4 Monitor": "#D9A86C"}
PALETTE = [BRICK, NAVY, STEEL, LAVA, "#D9A86C", "#1D4E6B", "#E8737B", "#A9CCE3"]
MODEL_COLORS = {"Logistic Regression": STEEL, "Random Forest": NAVY, "Gradient Boosting": BRICK}
METHOD_COLORS = {"K-Means": BRICK, "Hierarchical": NAVY, "GMM": STEEL}

# tema tiap halaman: gradasi hero, warna latar kotak insight, emoji
THEMES = {
    "home":     {"g1": LAVA,  "g2": BRICK,     "soft": "#FBE3E0", "accent": BRICK, "emoji": "🛍️"},
    "data":     {"g1": NAVY,  "g2": STEEL,     "soft": "#E4EFF6", "accent": NAVY,  "emoji": "🧹"},
    "segments": {"g1": BRICK, "g2": NAVY,      "soft": "#F8E5E1", "accent": BRICK, "emoji": "👥"},
    "churn":    {"g1": NAVY,  "g2": LAVA,      "soft": "#F5E1E1", "accent": LAVA,  "emoji": "🔮"},
    "risk":     {"g1": BRICK, "g2": LAVA,      "soft": "#FBE3E0", "accent": LAVA,  "emoji": "🎯"},
    "basket":   {"g1": STEEL, "g2": NAVY,      "soft": "#E4EFF6", "accent": "#1D4E6B", "emoji": "🧺"},
    "insights": {"g1": NAVY,  "g2": BRICK,     "soft": "#FBEBD0", "accent": NAVY,  "emoji": "🧭"},
}

# semua URL gambar di satu tempat (Unsplash, gratis, sudah dicek: tanpa logo merek/karakter).
# Jika ada file di assets/<nama>.jpg/png, file lokal dipakai.
UNSPLASH = "https://images.unsplash.com/photo-{}?w=1600&q=80&auto=format&fit=crop"
IMAGES = {
    "home":     {"url": UNSPLASH.format("1607082348824-0a96f2a4b9da"), "local": "home"},      # tas belanja merah-hitam
    "data":     {"url": UNSPLASH.format("1551288049-bebda4e38f71"), "local": "data"},         # dashboard analitik
    "segments": {"url": UNSPLASH.format("1483985988355-763728e1935b"), "local": "segments"},  # pembeli dengan banyak tas
    "churn":    {"url": UNSPLASH.format("1556742049-0cfed4f6a45d"), "local": "churn"},        # pelanggan senang di kasir
    "risk":     {"url": UNSPLASH.format("1586528116311-ad8dd3c8310d"), "local": "risk"},      # gudang paket kiriman
    "basket":   {"url": UNSPLASH.format("1601598851547-4302969d0614"), "local": "basket"},    # keranjang belanja
    "insights": {"url": UNSPLASH.format("1607083206869-4c7672e72a8a"), "local": "insights"},  # kotak hadiah & sale
}
# galeri foto online shop di Home (judul, keterangan, id foto, ikon)
GALLERY = [
    ("Click & pay", "Checkout from the sofa", "1563013544-824ae1b704d3", "cart"),
    ("Wrapped with love", "Gifts are our bestsellers", "1513201099705-a9746e1e201f", "gift"),
    ("Fresh arrivals", "New stock every season", "1512436991641-6745cdb1723f", "sparkles"),
    ("Open 24/7", "An online shop never closes", "1472851294608-062f824d29cc", "clock"),
    ("Party season", "Peaks before Christmas", "1549465220-1a8b9238cd48", "party"),
    ("Data-driven", "Every click tells a story", "1460925895917-afdab827c52f", "chart_up"),
]

# ikon Twemoji (SVG dari CDN) dengan fallback emoji (teks alt tampil bila CDN gagal)
TWEMOJI_CDN = "https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/svg/{}.svg"
ICONS = {
    "crown": ("1f451", "👑"), "seedling": ("1f331", "🌱"), "warning": ("26a0", "⚠️"), "zzz": ("1f4a4", "💤"),
    "bags": ("1f6cd", "🛍️"), "basket": ("1f9fa", "🧺"), "gift": ("1f381", "🎁"), "crystal": ("1f52e", "🔮"),
    "target": ("1f3af", "🎯"), "clock": ("1f550", "🕐"), "calendar": ("1f4c5", "📅"), "globe": ("1f30d", "🌍"),
    "trophy": ("1f3c6", "🏆"), "bulb": ("1f4a1", "💡"), "broom": ("1f9f9", "🧹"), "people": ("1f465", "👥"),
    "compass": ("1f9ed", "🧭"), "house": ("1f3e0", "🏠"), "money": ("1f4b0", "💰"), "receipt": ("1f9fe", "🧾"),
    "chart_down": ("1f4c9", "📉"), "chart_up": ("1f4c8", "📈"), "cart": ("1f6d2", "🛒"), "package": ("1f4e6", "📦"),
    "party": ("1f389", "🎉"), "sparkles": ("2728", "✨"), "pin": ("1f4cc", "📌"), "rocket": ("1f680", "🚀"),
    "heart": ("1f495", "💕"), "magnifier": ("1f50e", "🔎"), "game": ("1f3ae", "🎮"), "star": ("2b50", "⭐"),
    "puzzle": ("1f9e9", "🧩"), "medal": ("1f3c5", "🏅"), "link": ("1f517", "🔗"), "check": ("2705", "✅"),
    "pleading": ("1f97a", "🥺"), "fire": ("1f525", "🔥"), "books": ("1f4da", "📚"), "tools": ("1f6e0", "🛠️"),
    "brain": ("1f9e0", "🧠"), "scale": ("2696", "⚖️"), "hourglass": ("23f3", "⏳"), "dice": ("1f3b2", "🎲"),
    "mail": ("1f48c", "💌"), "ticket": ("1f39f", "🎟️"), "shield": ("1f6e1", "🛡️"), "eyes": ("1f440", "👀"),
}
USE_TWEMOJI = True

# animasi Lottie opsional (aplikasi tetap jalan tanpa ini)
LOTTIES = {
    "shopping": "https://assets5.lottiefiles.com/packages/lf20_5ngs2ksb.json",
    "paperplane": "https://assets9.lottiefiles.com/packages/lf20_x62chJ.json",
}

# penjelasan fitur churn dalam bahasa sederhana
FEATURE_INFO = {
    "R": ("Recency", "clock", "Days since the customer's last purchase before the cutoff. Bigger = longer silence."),
    "F": ("Frequency", "receipt", "Number of different invoices (shopping trips) before the cutoff."),
    "M": ("Monetary", "money", "Total money spent (£) before the cutoff."),
    "M90": ("Spend in last 90 days", "fire", "Money spent (£) in the 90 days right before the cutoff — a 'recent heat' signal."),
    "tenure": ("Tenure", "hourglass", "Days since the very first purchase."),
    "AOV": ("Average order value", "bags", "Average spend per invoice (£)."),
    "unique_products": ("Unique products", "puzzle", "How many different products the customer bought."),
    "purchase_gap_days": ("Purchase gap", "calendar", "Average days between purchases."),
    "cancel_ratio": ("Cancel ratio", "chart_down", "Share of the customer's invoices that were cancelled."),
}
# nama fitur internal model (notebook) -> nama kolom Inggris di churn_scores.csv
FEATURE_ALIASES = {"produk_unik": "unique_products", "jarak_beli": "purchase_gap_days", "rasio_batal": "cancel_ratio"}

PAGES = [
    ("home", "Home", "house-heart"),
    ("data", "Data Overview", "bar-chart-line"),
    ("segments", "Customer Segmentation", "people"),
    ("churn", "Churn Prediction", "magic"),
    ("risk", "Risk & Value", "bullseye"),
    ("basket", "Market Basket", "basket"),
    ("insights", "Insights & Actions", "compass"),
]
PAGE_EMOJI = {"home": "🏠", "data": "🧹", "segments": "👥", "churn": "🔮", "risk": "🎯", "basket": "🧺", "insights": "🧭"}


# =====================================================================
# 2. GAYA CSS GLOBAL
# =====================================================================
def inject_css():
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Archivo+Black&family=Poppins:wght@400;500;600;700;800&display=swap');
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css');

    html, body, [class*="css"], .stApp, .stMarkdown, p, span, label, div, input, textarea, button {
        font-family: 'Poppins', sans-serif;
    }
    .material-icons, .material-symbols-rounded, [data-testid="stIconMaterial"],
    span[class*="material-symbols"] { font-family: 'Material Symbols Rounded' !important; }
    .stApp {
        background:
            radial-gradient(circle at 0% 0%, rgba(193,18,31,0.10) 0%, rgba(193,18,31,0) 30%),
            radial-gradient(circle at 100% 15%, rgba(102,155,188,0.22) 0%, rgba(102,155,188,0) 32%),
            linear-gradient(180deg, #FDF0D5 0%, #FFF8EB 55%, #FDF0D5 100%);
        color: #003049;
    }
    [data-testid="stHeader"] { background: rgba(253,240,213,0.85); backdrop-filter: blur(6px); }
    .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1400px; }
    h1, h2, h3, h4 { color: #003049; font-weight: 700; }
    .poster { font-family: 'Archivo Black', 'Poppins', sans-serif; letter-spacing: .02em; text-transform: uppercase; }

    /* ---------- sidebar: Deep Space Blue -> Molten Lava ---------- */
    [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(175deg, #003049 0%, #0B3D5C 38%, #5A1020 78%, #780000 100%);
    }
    [data-testid="stSidebar"] * { color: #FDF0D5; }
    [data-testid="stSidebar"] [data-baseweb="select"] * { color: #003049; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div { background: #FDF0D5 !important; border-radius: 14px !important; }
    [data-testid="stSidebar"] [data-baseweb="tag"] { background: #C1121F !important; border-radius: 999px !important; }
    [data-testid="stSidebar"] [data-baseweb="tag"] span { color: #FDF0D5 !important; font-weight: 600; }
    [data-testid="stSidebar"] hr { border-color: rgba(253,240,213,0.3); }
    .side-logo { text-align:center; margin: 0.2rem 0 0.6rem 0; }
    .side-logo .bubble { width: 86px; height: 86px; border-radius: 50%; margin: 0 auto; display:flex;
        align-items:center; justify-content:center; font-size: 44px; background: #FDF0D5;
        box-shadow: 0 0 0 5px rgba(193,18,31,0.85), 0 10px 26px rgba(0,0,0,0.35); }
    .side-title { font-family: 'Archivo Black', sans-serif; font-size: 1.02rem; line-height: 1.25; margin-top: .8rem;
        letter-spacing: .03em; text-transform: uppercase; }
    .side-sub { font-size: .76rem; opacity: .85; }
    .team-card { background: rgba(253,240,213,0.10); border-radius: 16px; padding: .7rem .8rem; font-size: .76rem;
        line-height: 1.5; border: 1px solid rgba(253,240,213,0.28); }
    .swatches { display:flex; border-radius: 12px; overflow:hidden; height: 14px; margin:.4rem 0 .2rem 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25); }
    .swatches span { flex: 1; }

    /* ---------- hero banner ---------- */
    .hero { position: relative; border-radius: 26px; padding: 2.3rem 190px 2.6rem 2.4rem; min-height: 220px; overflow: hidden;
        color: #FDF0D5; box-shadow: 0 18px 40px rgba(0,48,73,0.25); margin-bottom: 1.4rem;
        background-size: cover; background-position: center; }
    .hero h1 { font-family: 'Archivo Black', sans-serif; color:#FDF0D5; font-size: 2.15rem; margin: .35rem 0 .5rem 0;
        line-height: 1.12; text-transform: uppercase; letter-spacing: .02em; text-shadow: 0 3px 14px rgba(0,0,0,0.30); }
    .hero p { color: rgba(253,240,213,0.95); font-size: 1.02rem; margin: 0; max-width: 820px; }
    .hero .kicker { font-size: .8rem; font-weight: 700; letter-spacing: .14em; color: #FDF0D5; opacity: .95; }
    .hero .chip { display:inline-block; background: rgba(253,240,213,0.16); border: 1px solid rgba(253,240,213,0.5);
        padding: .28rem .8rem; border-radius: 999px; font-size: .8rem; font-weight: 600; margin-right:.4rem; margin-top:.9rem;
        backdrop-filter: blur(4px); color:#FDF0D5; }
    .hero .big-emoji { position:absolute; right: 2.4rem; top: 50%; transform: translateY(-50%);
        width: 140px; height: 140px; border-radius: 50%; display:flex; align-items:center; justify-content:center;
        background: rgba(253,240,213,0.92); box-shadow: 0 0 0 6px rgba(253,240,213,0.25), 0 14px 30px rgba(0,0,0,0.3); }
    .hero .stripe { position:absolute; left:0; right:0; bottom:0; height: 10px; display:flex; }
    .hero .stripe span { flex:1; }

    /* ---------- kartu umum ---------- */
    .card { background: #FFFDF8; border-radius: 20px; padding: 1.1rem 1.2rem; height: 100%;
        box-shadow: 0 8px 24px rgba(0,48,73,0.08); border: 1px solid #F1E3C8;
        transition: transform .22s ease, box-shadow .22s ease; }
    .card:hover { transform: translateY(-5px); box-shadow: 0 16px 34px rgba(193,18,31,0.16); }
    .kpi { display:flex; align-items:center; gap: .9rem; border-bottom: 5px solid var(--c); }
    .avatar { flex: 0 0 auto; width: 60px; height: 60px; border-radius: 50%; display:flex; align-items:center;
        justify-content:center; font-size: 30px; }
    .kpi-label { font-size: .76rem; color: #5C7285; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
    .kpi-value { font-family: 'Archivo Black', sans-serif; font-size: 1.6rem; color: #003049; line-height: 1.2; }
    .kpi-sub { font-size: .78rem; color: #5C7285; }

    /* ---------- judul bagian ---------- */
    .section { display:flex; align-items:center; gap:.75rem; margin: 1.8rem 0 .8rem 0; }
    .section .s-ico { width: 48px; height: 48px; border-radius: 14px; display:flex; align-items:center;
        justify-content:center; font-size: 24px; box-shadow: 0 6px 16px rgba(0,48,73,0.10); }
    .section h3 { margin: 0; font-family: 'Archivo Black', sans-serif; font-size: 1.22rem; letter-spacing: .02em;
        text-transform: uppercase; color: #003049; }
    .section .s-sub { font-size: .86rem; color: #5C7285; margin-top: 0; }

    /* ---------- kotak insight ---------- */
    .insight { border-radius: 16px; padding: .8rem 1rem; margin: .1rem 0 1rem 0; font-size: .93rem; line-height: 1.5;
        display:flex; gap:.6rem; align-items:flex-start; color: #003049; }
    .insight .i-emoji { font-size: 1.25rem; line-height: 1.2; }
    .insight b { color: #780000; }

    /* ---------- kartu segmen maskot ---------- */
    .seg-card { background:#FFFDF8; border-radius: 22px; padding: 1.2rem 1.1rem 1rem 1.1rem; text-align:center; height:100%;
        box-shadow: 0 10px 26px rgba(0,48,73,0.08); transition: transform .22s ease, box-shadow .22s ease;
        border-top: 8px solid var(--seg); }
    .seg-card:hover { transform: translateY(-6px) rotate(-0.4deg); box-shadow: 0 18px 36px rgba(0,48,73,0.16); }
    .seg-card .mascot { width: 88px; height: 88px; margin: 0 auto .5rem auto; border-radius: 50%; display:flex;
        align-items:center; justify-content:center; font-size: 44px; }
    .pill { display:inline-block; padding: .26rem .9rem; border-radius: 999px; color:#FDF0D5; font-weight:700;
        font-size: .84rem; letter-spacing:.02em; }
    .seg-card .tagline { font-style: italic; color:#5C7285; font-size: .86rem; margin: .5rem 0 .7rem 0; min-height: 2.4em; }
    .mini-stats { display:flex; justify-content:space-around; gap:.3rem; }
    .mini-stats div { flex:1; background:#FDF0D5; border-radius: 12px; padding: .45rem .2rem; }
    .mini-stats b { display:block; font-size: 1.02rem; color:#003049; }
    .mini-stats span { font-size: .7rem; color:#5C7285; }
    .strategy { margin-top:.7rem; font-size:.82rem; background: var(--soft); border-radius: 12px; padding:.45rem .6rem; }

    /* ---------- kartu pertanyaan & alur metode ---------- */
    .q-card { border-radius: 20px; padding: 1rem 1.1rem; color:#FDF0D5; height: 100%;
        box-shadow: 0 10px 24px rgba(0,48,73,0.18); transition: transform .22s ease; }
    .q-card:hover { transform: translateY(-5px) scale(1.01); }
    .q-card .q-num { font-family: 'Archivo Black', sans-serif; font-size: .78rem; letter-spacing:.08em; }
    .q-card .q-text { font-weight: 700; font-size: .98rem; margin: .25rem 0 .55rem 0; line-height: 1.3; }
    .q-card .q-ans { background: rgba(253,240,213,0.16); border-radius: 12px; padding: .5rem .6rem; font-size: .84rem; line-height:1.4; }
    .flow { display:flex; flex-wrap: wrap; align-items:center; justify-content:center; gap: .25rem; margin: .4rem 0 1rem 0; }
    .flow .step { background:#FFFDF8; border-radius: 18px; padding: .65rem .55rem; text-align:center; min-width: 96px;
        box-shadow: 0 8px 20px rgba(0,48,73,0.10); border-bottom: 5px solid var(--c); transition: transform .2s; }
    .flow .step:hover { transform: translateY(-4px); }
    .flow .step .f-ico { font-size: 30px; }
    .flow .step .f-txt { font-size: .8rem; font-weight: 700; color:#003049; margin-top:.2rem; }
    .flow .arrow { color: #C1121F; font-size: 1.2rem; }

    /* ---------- galeri foto ---------- */
    .gallery { display:grid; grid-template-columns: repeat(6, 1fr); gap: .8rem; margin: .3rem 0 1rem 0; }
    .photo { position:relative; border-radius: 20px; overflow:hidden; height: 190px; background-size: cover; background-position:center;
        box-shadow: 0 10px 24px rgba(0,48,73,0.16); transition: transform .25s ease, box-shadow .25s ease; }
    .photo:hover { transform: translateY(-6px) scale(1.02); box-shadow: 0 18px 34px rgba(193,18,31,0.25); }
    .photo .cap { position:absolute; left:0; right:0; bottom:0; padding: .7rem .8rem; color:#FDF0D5;
        background: linear-gradient(0deg, rgba(0,48,73,0.92) 0%, rgba(0,48,73,0) 100%); }
    .photo .cap b { display:block; font-family:'Archivo Black', sans-serif; font-size:.86rem; text-transform:uppercase; letter-spacing:.03em; }
    .photo .cap span { font-size:.74rem; opacity:.9; }
    .photo .tag { position:absolute; top:.6rem; left:.6rem; width:38px; height:38px; border-radius:50%; background:#FDF0D5;
        display:flex; align-items:center; justify-content:center; box-shadow: 0 4px 10px rgba(0,0,0,0.2); }
    .photo-wide { height: 100%; min-height: 230px; }

    /* ---------- badge & lain-lain ---------- */
    .badge { display:inline-flex; align-items:center; gap:.35rem; padding:.35rem .9rem; border-radius:999px;
        font-weight:700; font-size:.9rem; color:#FDF0D5; box-shadow: 0 6px 16px rgba(0,48,73,0.18); }
    .callout { border-radius: 18px; padding: 1rem 1.2rem; border: 2px dashed var(--c); background: #FFFDF8; }
    .rule-card { background:#FFFDF8; border-radius: 20px; padding: 1rem; height:100%; box-shadow: 0 8px 22px rgba(0,48,73,0.08);
        border-left: 8px solid var(--seg); transition: transform .2s; }
    .rule-card:hover { transform: translateY(-4px); }
    .rule-card .prod { background:#FDF0D5; border-radius: 12px; padding:.45rem .6rem; font-weight:600; font-size:.84rem; }
    .rule-card .arrow-down { text-align:center; font-size: 1.2rem; color: var(--seg); margin: .15rem 0; }
    .muted { color:#5C7285; font-size:.85rem; }

    /* tab, expander, tombol, widget */
    .stTabs [data-baseweb="tab-list"] { gap: .4rem; }
    .stTabs [data-baseweb="tab"] { background: #FFFDF8; border-radius: 999px; padding: .35rem 1rem; font-weight: 600;
        box-shadow: 0 4px 12px rgba(0,48,73,0.08); }
    .stTabs [aria-selected="true"] { background: linear-gradient(90deg, #780000, #C1121F); color:#FDF0D5 !important; }
    .stTabs [aria-selected="true"] p { color:#FDF0D5 !important; }
    [data-testid="stExpander"] { background:#FFFDF8; border-radius: 16px; border: 1px solid #F1E3C8; }
    .stButton > button, .stDownloadButton > button { border-radius: 999px; font-weight: 700; border: none;
        background: linear-gradient(90deg, #780000, #C1121F); color: #FDF0D5; padding: .5rem 1.3rem;
        box-shadow: 0 6px 16px rgba(193,18,31,0.32); transition: transform .15s; letter-spacing:.02em; }
    .stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); color:#FDF0D5; }
    [data-testid="stDataFrame"] { border-radius: 16px; overflow: hidden; }
    @media (max-width: 1100px) { .gallery { grid-template-columns: repeat(3, 1fr); } .hero { padding-right: 2.4rem; }
        .hero .big-emoji { display:none; } }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# =====================================================================
# 3. FUNGSI PEMUAT DATA (cache) — tahan terhadap file hilang
# =====================================================================
@st.cache_data(show_spinner=False)
def load_data(name):
    """Baca dashboard_data/<name>. Kembalikan None bila file tidak ada atau rusak."""
    path = DATA_DIR / name
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        return df if len(df) else None
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_kpi():
    """kpi_summary.csv -> dict {metric: value(str)}."""
    df = load_data("kpi_summary.csv")
    if df is None or not {"metric", "value"} <= set(df.columns):
        return {}
    return dict(zip(df["metric"].astype(str), df["value"].astype(str)))


@st.cache_resource(show_spinner=False)
def load_model(name):
    """Muat model joblib dari folder models/. None bila tidak ada / versi tidak cocok."""
    path = MODEL_DIR / name
    if not path.exists():
        return None, "missing"
    try:
        import joblib
        return joblib.load(path), "ok"
    except Exception as e:  # biasanya beda versi scikit-learn
        return None, f"{type(e).__name__}: {e}"


@st.cache_data(show_spinner=False)
def load_lottie(url):
    """Unduh JSON Lottie (timeout pendek). None bila gagal."""
    try:
        import requests
        r = requests.get(url, timeout=4)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


@st.cache_data(show_spinner=False)
def local_image_b64(stem):
    """Cari assets/<stem>.(jpg|jpeg|png|webp) dan kembalikan data-URI base64."""
    for ext, mime in [("jpg", "jpeg"), ("jpeg", "jpeg"), ("png", "png"), ("webp", "webp")]:
        p = ASSET_DIR / f"{stem}.{ext}"
        if p.exists():
            return f"data:image/{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    return None


def kpi_get(kpi, key, cast=float, default=None):
    try:
        return cast(kpi[key])
    except Exception:
        return default


# =====================================================================
# 4. FUNGSI BANTU TAMPILAN
# =====================================================================
def fmt_int(x):
    try:
        return f"{int(round(float(x))):,}"
    except Exception:
        return "–"


def fmt_gbp(x, compact=False, dec=0):
    try:
        x = float(x)
    except Exception:
        return "–"
    if compact:
        if abs(x) >= 1e6:
            return f"£{x / 1e6:,.2f}M"
        if abs(x) >= 1e3:
            return f"£{x / 1e3:,.1f}K"
    return f"£{x:,.{dec}f}"


def fmt_pct(x, dec=1):
    try:
        return f"{float(x):.{dec}f}%"
    except Exception:
        return "–"


def hex_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def icon(key, size=28):
    """HTML ikon Twemoji; teks alt = emoji (tampil bila CDN tidak bisa diakses)."""
    code, emo = ICONS.get(key, ("2728", "✨"))
    if not USE_TWEMOJI:
        return f"<span style='font-size:{size}px;line-height:1'>{emo}</span>"
    # <object> menampilkan isi fallback (emoji) secara otomatis bila SVG gagal dimuat
    return (f"<object type='image/svg+xml' data='{TWEMOJI_CDN.format(code)}' aria-label='{emo}' "
            f"style='width:{size}px;height:{size}px;vertical-align:middle;pointer-events:none'>"
            f"<span style='font-size:{int(size * 0.86)}px;line-height:1'>{emo}</span></object>")


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def hero(page, title, subtitle, chips=(), icon_key="bags"):
    """Hero banner: overlay gradasi tema + gambar (lokal/URL) + fallback gradasi bila gambar gagal."""
    t = THEMES[page]
    img = local_image_b64(IMAGES[page]["local"]) or IMAGES[page]["url"]
    bg = (f"background-image: linear-gradient(110deg, {hex_rgba(t['g1'], 0.96)} 0%, {hex_rgba(t['g1'], 0.88)} 38%, "
          f"{hex_rgba(t['g2'], 0.62)} 72%, {hex_rgba(t['g2'], 0.35)} 100%), url('{img}'), linear-gradient(110deg, {t['g1']}, {t['g2']});")
    chip_html = "".join(f"<span class='chip'>{c}</span>" for c in chips)
    html(f"""
    <div class='hero' style="{bg}">
        <div class='kicker'>{t['emoji']} CUSTOMER INTELLIGENCE DASHBOARD</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
        <div>{chip_html}</div>
        <div class='big-emoji'>{icon(icon_key, 84)}</div>
        <div class='stripe'>{"".join(f"<span style='background:{c}'></span>" for c in [LAVA, BRICK, NAVY, PAPAYA, STEEL])}</div>
    </div>""")


def photo_url(photo_id, w=900):
    return f"https://images.unsplash.com/photo-{photo_id}?w={w}&q=80&auto=format&fit=crop"


def gallery(items):
    """Galeri foto online shop (blok gradasi tampil bila foto gagal dimuat)."""
    tiles = []
    for i, (title, cap, pid, ik) in enumerate(items):
        g = [BRICK, NAVY, STEEL, LAVA][i % 4]
        tiles.append(f"""<div class='photo' style="background-image:url('{photo_url(pid)}'), linear-gradient(135deg,{g},{NAVY})">
            <div class='tag'>{icon(ik, 22)}</div><div class='cap'><b>{title}</b><span>{cap}</span></div></div>""")
    html(f"<div class='gallery'>{''.join(tiles)}</div>")


def photo_card(photo_id, title, caption, icon_key="bags", color=None):
    color = color or BRICK
    html(f"""<div class='photo photo-wide' style="background-image:url('{photo_url(photo_id, 1000)}'), linear-gradient(135deg,{color},{NAVY})">
        <div class='tag'>{icon(icon_key, 22)}</div><div class='cap'><b>{title}</b><span>{caption}</span></div></div>""")


def section(icon_key, title, subtitle="", page="home"):
    t = THEMES[page]
    sub = f"<div class='s-sub'>{subtitle}</div>" if subtitle else ""
    html(f"""
    <div class='section'>
        <div class='s-ico' style='background:{PAPAYA};border:2px solid {hex_rgba(t['g1'],0.35)}'>{icon(icon_key, 26)}</div>
        <div><h3>{title}</h3>{sub}</div>
    </div>""")


def kpi_card(icon_key, label, value, sub="", color="#003049"):
    html(f"""
    <div class='card kpi' style='--c:{color};box-shadow:0 10px 26px {hex_rgba(color, 0.14)}'>
        <div class='avatar' style='background:linear-gradient(135deg,{hex_rgba(color,0.16)},{hex_rgba(color,0.34)})'>{icon(icon_key, 32)}</div>
        <div><div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div><div class='kpi-sub'>{sub}</div></div>
    </div>""")


def insight_box(text, page="home", emoji="💡"):
    t = THEMES[page]
    html(f"""<div class='insight' style='background:{t['soft']};border-left:6px solid {t['accent']}'>
             <span class='i-emoji'>{emoji}</span><div>{text}</div></div>""")


def segment_badge(seg):
    c = SEG_COLORS.get(seg, "#003049")
    emo = ICONS[SEG_ICON.get(seg, "sparkles")][1]
    return f"<span class='pill' style='background:{c}'>{emo} {seg}</span>"


def missing(name, what="this section"):
    st.info(f"🙈 `{name}` was not found in `dashboard_data/`, so {what} can't be shown. "
            "Run the export notebook (Stage A) and copy the file here.")


def style_fig(fig, height=430, title=None, legend=True):
    """Gaya Plotly seragam: latar transparan, grid pastel, bar membulat, palet cerah (bukan biru default)."""
    fig.update_layout(
        template="plotly_white", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,253,248,0.85)",
        font=dict(family="Poppins, sans-serif", size=13, color=NAVY),
        colorway=PALETTE, margin=dict(l=10, r=10, t=60 if (title or fig.layout.title.text) else 25, b=10),
        hoverlabel=dict(bgcolor="#FFFDF8", font_size=13, font_family="Poppins", bordercolor=BRICK, font_color=NAVY),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)", title_text=""),
        showlegend=legend, barcornerradius=9, bargap=0.25,
    )
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=17, color=NAVY, family="Poppins, sans-serif"), x=0.01))
    fig.update_xaxes(gridcolor=COLORS["grid"], zerolinecolor="#E9D8BC", linecolor="#E9D8BC")
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor="#E9D8BC", linecolor="#E9D8BC")
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def lottie_or_icon(name, height=180, icon_key="bags", key=None):
    """Tampilkan animasi Lottie bila streamlit-lottie & internet tersedia; jika tidak, ikon besar."""
    try:
        from streamlit_lottie import st_lottie
        data = load_lottie(LOTTIES[name])
        if data:
            st_lottie(data, height=height, key=key or f"lottie_{name}")
            return
    except Exception:
        pass
    html(f"<div style='text-align:center;padding-top:1.2rem'>{icon(icon_key, int(height * 0.6))}</div>")


def static_image(name, caption):
    p = IMG_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"🖼️ `{name}` not found in `dashboard_images/`.")


def seg_sorted(df, col="segment"):
    """Urutkan DataFrame berdasarkan urutan segmen standar."""
    d = df.copy()
    d["_o"] = d[col].map({s: i for i, s in enumerate(SEG_ORDER)})
    return d.sort_values("_o").drop(columns="_o")


def apply_filters(df):
    """Terapkan filter global sidebar ke DataFrame berbasis churn_scores."""
    f = st.session_state.get("filters", {})
    if df is None:
        return None
    d = df.copy()
    if "segment" in d and f.get("segments"):
        d = d[d["segment"].isin(f["segments"])]
    if "prob_churn" in d and f.get("prob"):
        d = d[d["prob_churn"].between(f["prob"][0], f["prob"][1])]
    if "priority" in d and f.get("priority"):
        d = d[d["priority"].isin(f["priority"])]
    return d


def filters_active():
    f = st.session_state.get("filters", {})
    return (len(f.get("segments", SEG_ORDER)) < 4 or tuple(f.get("prob", (0.0, 1.0))) != (0.0, 1.0)
            or len(f.get("priority", PRIORITY_ORDER)) < 4)


# =====================================================================
# 5. SIDEBAR: logo, judul, tim, menu, filter global
# =====================================================================
def sidebar():
    with st.sidebar:
        html("""
        <div class='side-logo'>
            <div class='bubble'>🛍️</div>
            <div class='side-title'>Customer Intelligence<br>Dashboard</div>
            <div class='side-sub'>RFM · Churn · Market Basket · Online Retail II</div>
        </div>
        <div class='swatches'><span style='background:#780000'></span><span style='background:#C1121F'></span>
            <span style='background:#003049'></span><span style='background:#FDF0D5'></span><span style='background:#669BBC'></span></div>""")
        labels = [f"{PAGE_EMOJI[k]} {lbl}" for k, lbl, _ in PAGES]
        keys = [k for k, _, _ in PAGES]
        # deep link: ?page=churn membuka halaman tertentu
        qp = st.query_params.get("page", "home")
        start = keys.index(qp) if qp in keys else 0
        choice = None
        try:
            from streamlit_option_menu import option_menu
            choice = option_menu(
                None, [lbl for _, lbl, _ in PAGES], icons=[ic for _, _, ic in PAGES], default_index=start, key=f"nav_menu_{start}",
                styles={
                    "container": {"padding": "6px", "background-color": "#0B3D5C", "border-radius": "18px", "border": "1px solid rgba(253,240,213,0.25)"},
                    "icon": {"color": "#FDF0D5", "font-size": "17px"},
                    "nav-link": {"font-family": "Poppins, sans-serif", "font-size": "14px", "color": "#FDF0D5",
                                 "border-radius": "14px", "margin": "3px 0", "--hover-color": "rgba(193,18,31,0.55)"},
                    "nav-link-selected": {"background-color": "#C1121F", "color": "#FDF0D5", "font-weight": "700"},
                })
            page_key = next((k for k, lbl, _ in PAGES if lbl == choice), keys[start])
        except Exception:
            choice = st.radio("Navigate", labels, index=start, key="nav_radio", label_visibility="collapsed")
            page_key = PAGES[labels.index(choice)][0]

        html("<hr>")
        st.markdown("**🎛️ Global filters**")
        segs = st.multiselect("Segments", SEG_ORDER, default=SEG_ORDER, key="flt_segments")
        prob = st.slider("Churn probability range", 0.0, 1.0, (0.0, 1.0), 0.05, key="flt_prob")
        prio = st.multiselect("Priority", PRIORITY_ORDER, default=PRIORITY_ORDER, key="flt_priority")
        st.session_state["filters"] = {"segments": segs or SEG_ORDER, "prob": prob, "priority": prio or PRIORITY_ORDER}
        st.caption("Filters apply to customer-level charts (segmentation scatter, churn and risk pages).")
        html("<hr>")
        html("""<div class='team-card'><b><i class='fa-solid fa-user-graduate'></i> Team</b><br>
                Danty Nuniez Zathalini (5003241008)<br>· Hazel Raihan Gamisyah (5003241009)<br>
                · Dita Amelia Risti (500324101011)</div>""")
    return page_key


# =====================================================================
# 6. HALAMAN 1 — HOME / EXECUTIVE SUMMARY
# =====================================================================
def page_home():
    kpi = load_kpi()
    hero("home", "Customer Intelligence Dashboard",
         "RFM Segmentation, Churn Prediction & Market Basket Analysis for a UK online gift & homeware store "
         "(UCI Online Retail II).",
         chips=[f"📅 {kpi.get('date_min', 'Dec 2009')} → {kpi.get('date_max', 'Dec 2011')}", "💷 GBP",
                f"🧾 {fmt_int(kpi.get('clean_rows'))} clean rows"], icon_key="bags")

    if not kpi:
        missing("kpi_summary.csv", "the KPI cards")
    else:
        c = st.columns(3)
        with c[0]:
            kpi_card("people", "Total Customers", fmt_int(kpi.get("total_customers")), "unique customer IDs", COLORS["purple"])
        with c[1]:
            kpi_card("bags", "Total Revenue", fmt_gbp(kpi.get("total_revenue_gbp"), compact=True), "after cleaning", COLORS["pink"])
        with c[2]:
            kpi_card("receipt", "Total Invoices", fmt_int(kpi.get("total_invoices")), "shopping baskets", COLORS["sky"])
        st.write("")
        c = st.columns(3)
        with c[0]:
            kpi_card("chart_down", "Overall Churn Rate", fmt_pct(kpi.get("overall_churn_rate")),
                     f"{kpi.get('churn_window_months', 6)}-month window after {kpi.get('churn_cutoff', '2011-06-09')}", COLORS["red"])
        with c[1]:
            kpi_card("trophy", "Best Model AUC", f"{kpi_get(kpi, 'best_auc', float, 0):.3f}",
                     f"{kpi.get('best_model', '')} · F1 {kpi_get(kpi, 'best_f1', float, 0):.3f}", COLORS["gold"])
        with c[2]:
            kpi_card("crown", "Top 1% Revenue Share", fmt_pct(kpi.get("top1pct_revenue_share")),
                     f"{fmt_pct(kpi.get('onetime_buyer_pct'))} of customers bought only once", COLORS["green"])

    section("bags", "Inside our online shop", "Gifts, homeware and party goods shipped across the UK and beyond 🛍️", "home")
    gallery(GALLERY)

    col_a, col_b = st.columns([3, 1.1])
    with col_a:
        section("magnifier", "Five research questions, answered", "Tap-friendly cards with the short answer 🎉", "home")
    with col_b:
        lottie_or_icon("shopping", height=120, icon_key="cart", key="lottie_home")

    answers = research_answers()
    q_colors = [(LAVA, BRICK), (NAVY, "#1D4E6B"), (BRICK, "#9B0E1A"), ("#1D4E6B", STEEL), (LAVA, NAVY)]
    q_icons = ["people", "trophy", "crystal", "target", "gift"]
    cols = st.columns(5)
    for i, (q, a) in enumerate(answers):
        with cols[i]:
            g1, g2 = q_colors[i]
            html(f"""<div class='q-card' style='background:linear-gradient(150deg,{g1},{g2})'>
                     <div style='display:flex;justify-content:space-between;align-items:center'>
                        <span class='q-num'>QUESTION {i + 1}</span>{icon(q_icons[i], 30)}</div>
                     <div class='q-text'>{q}</div><div class='q-ans'>{a}</div></div>""")

    section("rocket", "How we did it", "From raw transactions to actions", "home")
    steps = [("receipt", "Raw Data", "#669BBC"), ("broom", "Cleaning", "#1D4E6B"), ("chart_up", "RFM", "#003049"),
             ("people", "K-Means Segments", "#D9A86C"), ("crystal", "Churn Model", "#C1121F"),
             ("basket", "Market Basket", "#003049"), ("target", "Actions", "#D9A86C")]
    flow = "<span class='arrow'>➜</span>".join(
        f"<div class='step' style='--c:{c}'><div class='f-ico'>{icon(k, 34)}</div><div class='f-txt'>{t}</div></div>"
        for k, t, c in steps)
    html(f"<div class='flow'>{flow}</div>")

    section("sparkles", "Key takeaways", "", "home")
    for t in key_takeaways():
        insight_box(t, "home", "✨")


def research_answers():
    """Jawaban satu kalimat untuk 5 pertanyaan — semua angka dibaca dari file hasil Tahap A."""
    kpi = load_kpi()
    prof = load_data("segment_profile.csv")
    comp = load_data("clustering_comparison.csv")
    imp = load_data("permutation_importance.csv")
    integ = load_data("integrated_segment_table.csv")
    sig = load_data("signature_pairs.csv")
    qs = ["How many customer segments are formed and what are they like?",
          "Which clustering algorithm works best?",
          "How accurately can churn be predicted, and what drives it?",
          "Which segment is most at risk, and which is most valuable?",
          "Which products are bought together in each segment?"]
    a = []
    if prof is not None:
        p = prof.set_index("segment")
        a.append(f"{len(p)} segments: " + ", ".join(f"{s} ({fmt_pct(p.loc[s, 'customer_share_pct'])})" for s in SEG_ORDER if s in p.index) + ".")
    else:
        a.append("Run Stage A to see the segments.")
    if comp is not None:
        b = comp.loc[comp["silhouette"].idxmax()]
        a.append(f"{b['method']} wins with Silhouette {b['silhouette']:.3f}, DBI {b['dbi']:.3f} and CH {b['ch']:,.0f}.")
    else:
        a.append("Clustering comparison file missing.")
    if kpi:
        top = imp.iloc[0]["feature"] if imp is not None else "R"
        a.append(f"{kpi.get('best_model')} reaches CV AUC {kpi_get(kpi, 'best_auc', float, 0):.3f} "
                 f"(F1 {kpi_get(kpi, 'best_f1', float, 0):.3f}); {FEATURE_INFO.get(top, (top,))[0]} matters most.")
    else:
        a.append("KPI file missing.")
    if integ is not None:
        t = integ.set_index("segment")
        r, v = t["actual_churn_pct"].idxmax(), t["revenue_share_pct"].idxmax()
        a.append(f"{r} churns most ({fmt_pct(t.loc[r, 'actual_churn_pct'])}); {v} is most valuable "
                 f"({fmt_pct(t.loc[v, 'revenue_share_pct'])} of revenue).")
    else:
        a.append("Integration table missing.")
    if sig is not None:
        s = sig[sig["segment"].isin(SEG_ORDER)].dropna(subset=["lift"])
        if len(s):
            best = s.loc[s["lift"].idxmax()]
            a.append(f"Each segment has its own signature pair — e.g. {best['segment']}: "
                     f"{str(best['if_buy']).title()} → {str(best['then_buy']).title()} (lift {best['lift']:.1f}).")
        else:
            a.append("No inter-family pairs found.")
    else:
        a.append("Signature pairs file missing.")
    return list(zip(qs, a))


def key_takeaways():
    out = []
    kpi = load_kpi()
    integ = load_data("integrated_segment_table.csv")
    gains = load_data("gains_lift.csv")
    if kpi:
        out.append(f"Revenue is very concentrated: the top 1% of customers bring <b>{fmt_pct(kpi.get('top1pct_revenue_share'))}</b> "
                   f"of revenue, while <b>{fmt_pct(kpi.get('onetime_buyer_pct'))}</b> of customers bought only once.")
    if integ is not None:
        t = integ.set_index("segment")
        if "Champions" in t.index:
            out.append(f"Champions are only <b>{fmt_pct(t.loc['Champions', 'customer_share_pct'])}</b> of customers but bring "
                       f"<b>{fmt_pct(t.loc['Champions', 'revenue_share_pct'])}</b> of revenue and hold "
                       f"<b>{fmt_pct(t.loc['Champions', 'value_at_risk_share_pct'])}</b> of the value at risk.")
        top = t["action_priority"].idxmin()
        out.append(f"Priority #1 for retention is <b>{top}</b> (largest value at risk: {fmt_gbp(t.loc[top, 'value_at_risk'], True)}).")
    if gains is not None and len(gains) >= 2:
        g = gains.iloc[1]
        out.append(f"Targeting the riskiest 20% of customers catches <b>{fmt_pct(g['cumulative_churners_pct'])}</b> of churners "
                   f"(lift <b>{g['lift']:.2f}×</b> vs random).")
    return out or ["Run the Stage A notebook to unlock the takeaways 🙂"]


# =====================================================================
# 7. HALAMAN 2 — DATA OVERVIEW & EXPLORATION
# =====================================================================
def page_data():
    P = "data"
    kpi = load_kpi()
    hero(P, "Data Overview & Exploration", "How we cleaned 1M+ transactions and what the shopping patterns look like 🔎",
         chips=[f"🧾 {fmt_int(kpi.get('raw_rows'))} raw rows", f"✅ {fmt_int(kpi.get('clean_rows'))} clean rows"], icon_key="broom")

    section("broom", "Cleaning funnel", "Every step that removed rows", P)
    log = load_data("preprocessing_log.csv")
    audit = load_data("data_quality_audit.csv")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        if log is not None:
            cols = ["#669BBC", "#5B8FB0", "#3F7499", "#1D4E6B", "#1D4E6B", "#1D4E6B", "#003049"][: len(log)]
            fig = go.Figure(go.Funnel(y=log["step"], x=log["remaining_rows"], textinfo="value+percent initial",
                                      marker=dict(color=cols), connector=dict(line=dict(color="#E9D8BC"))))
            show(style_fig(fig, 430, "🧹 Rows remaining after each step", legend=False), "data_funnel")
            biggest = log.iloc[1:].sort_values("removed", ascending=False).iloc[0]
            insight_box(f"The biggest cut is <b>{biggest['step']}</b> ({fmt_int(biggest['removed'])} rows). "
                        f"We keep {fmt_pct(log['remaining_rows'].iloc[-1] / log['remaining_rows'].iloc[0] * 100)} of the raw rows.", P)
        else:
            missing("preprocessing_log.csv", "the cleaning funnel")
    with c2:
        if audit is not None:
            a = audit.sort_values("count")
            fig = px.bar(a, x="count", y="issue", orientation="h", text=a["count"].map(fmt_int),
                         color="count", color_continuous_scale=["#CFE1EE", "#669BBC", "#1D4E6B", "#003049"])
            fig.update_traces(marker_opacity=0.9, textposition="outside", cliponaxis=False)
            fig.update_layout(coloraxis_showscale=False, xaxis_title="Rows", yaxis_title="", xaxis_range=[0, a["count"].max() * 1.22])
            show(style_fig(fig, 430, "🔍 Data quality issues in the raw file", legend=False), "data_audit")
            insight_box("Issues overlap (a cancelled row can also have no Customer ID), so the funnel removes fewer rows "
                        "than the sum of these bars.", P, "📌")
        else:
            missing("data_quality_audit.csv", "the audit chart")

    section("chart_up", "Monthly sales", "Revenue, invoices and customers per month", P)
    m = load_data("eda_monthly.csv")
    if m is not None:
        metric = st.radio("Show", ["revenue_gbp", "invoices", "customers"], horizontal=True, key="data_month_metric",
                          format_func=lambda x: {"revenue_gbp": "💷 Revenue", "invoices": "🧾 Invoices", "customers": "👥 Customers"}[x])
        fig = go.Figure(go.Scatter(x=m["month"], y=m[metric], mode="lines+markers", line_shape="spline",
                                   line=dict(color=COLORS["blue"], width=3.5), fill="tozeroy",
                                   fillcolor=hex_rgba(COLORS["sky"], 0.25), marker=dict(size=8, color=COLORS["pink"]),
                                   hovertemplate="%{x}<br>%{y:,.0f}<extra></extra>"))
        peak = m.loc[m[metric].idxmax()]
        fig.add_annotation(x=peak["month"], y=peak[metric], text=f"🔝 Peak: {peak['month']}", showarrow=True,
                           arrowhead=2, arrowcolor=COLORS["pink"], bgcolor="white", bordercolor=COLORS["pink"], ay=-40)
        if "is_partial_month" in m and m["is_partial_month"].astype(str).str.lower().eq("true").any():
            last = m.iloc[-1]
            fig.add_annotation(x=last["month"], y=last[metric], text="partial month", showarrow=True, ay=-30,
                               arrowcolor=COLORS["muted"], font=dict(color=COLORS["muted"], size=11))
        fig.update_layout(xaxis_title="", yaxis_title={"revenue_gbp": "Revenue (£)", "invoices": "Invoices", "customers": "Customers"}[metric])
        show(style_fig(fig, 420, "📈 Monthly trend", legend=False), "data_monthly")
        season = " — the pre-Christmas gift season" if str(peak["month"])[-2:] in ("09", "10", "11", "12") else ""
        insight_box(f"Sales peak in <b>{peak['month']}</b>{season}. The last month "
                    f"({m['month'].iloc[-1]}) only runs to {kpi.get('date_max', 'the 9th')}, so its dip is not a real drop.", P)
    else:
        missing("eda_monthly.csv", "the monthly trend")

    section("clock", "When do people shop?", "Invoices per hour and per weekday", P)
    c1, c2 = st.columns(2)
    h = load_data("eda_hourly.csv")
    w = load_data("eda_weekday.csv")
    with c1:
        if h is not None:
            fig = px.bar(h, x="hour", y="invoices", text="invoices", color="invoices",
                         color_continuous_scale=["#CFE1EE", "#669BBC", "#1D4E6B", "#003049"])
            fig.update_traces(marker_opacity=0.88, textposition="outside", texttemplate="%{text:,}", cliponaxis=False)
            fig.update_layout(coloraxis_showscale=False, xaxis_title="Hour of day", yaxis_title="Invoices", xaxis=dict(dtick=1))
            show(style_fig(fig, 400, "🕐 Invoices per hour", legend=False), "data_hour")
            ph = h.loc[h["invoices"].idxmax()]
            tag = " — around lunchtime" if 11 <= int(ph["hour"]) <= 14 else ""
            insight_box(f"The busiest hour is <b>{int(ph['hour'])}:00</b> ({fmt_int(ph['invoices'])} invoices){tag}; "
                        f"almost all orders arrive between {int(h['hour'].min())}:00 and {int(h['hour'].max())}:00.", P)
        else:
            missing("eda_hourly.csv")
    with c2:
        if w is not None:
            colors = [COLORS["red"] if v == w["invoices"].min() else COLORS["blue"] for v in w["invoices"]]
            fig = go.Figure(go.Bar(x=w["weekday_name"], y=w["invoices"], text=w["invoices"].map(fmt_int),
                                   marker=dict(color=colors, opacity=0.88), textposition="outside", cliponaxis=False))
            fig.update_layout(xaxis_title="", yaxis_title="Invoices")
            show(style_fig(fig, 400, "📅 Invoices per weekday", legend=False), "data_weekday")
            lo = w.loc[w["invoices"].idxmin()]
            if lo["invoices"] < 0.1 * w["invoices"].median():
                insight_box(f"<b>{lo['weekday_name']}</b> is almost empty ({fmt_int(lo['invoices'])} invoices) — the shop barely "
                            "trades that day, a B2B-like pattern.", P)
            else:
                hi_d = w.loc[w["invoices"].idxmax()]
                insight_box(f"<b>{hi_d['weekday_name']}</b> is the busiest day ({fmt_int(hi_d['invoices'])} invoices) and "
                            f"<b>{lo['weekday_name']}</b> the quietest ({fmt_int(lo['invoices'])}).", P)
        else:
            missing("eda_weekday.csv")

    section("star", "Best sellers & countries", "", P)
    c1, c2 = st.columns(2)
    tp = load_data("eda_top_products.csv")
    ct = load_data("eda_country.csv")
    with c1:
        if tp is not None:
            n = st.slider("Number of products", 5, min(20, len(tp)), min(10, len(tp)), key="data_topn")
            d = tp.head(n).sort_values("quantity_sold")
            fig = px.bar(d, x="quantity_sold", y="product", orientation="h", text=d["quantity_sold"].map(fmt_int),
                         color="quantity_sold", color_continuous_scale=["#F4CACA", "#C1121F", "#003049"],
                         hover_data={"revenue_gbp": ":,.0f"})
            fig.update_traces(marker_opacity=0.9, textposition="outside", cliponaxis=False)
            fig.update_layout(coloraxis_showscale=False, xaxis_title="Quantity sold", yaxis_title="", xaxis_range=[0, d["quantity_sold"].max() * 1.2])
            show(style_fig(fig, 470, "🏆 Top products by quantity", legend=False), "data_top")
            insight_box(f"<b>{tp.iloc[0]['product'].title()}</b> is the most-sold item ({fmt_int(tp.iloc[0]['quantity_sold'])} units).", P)
        else:
            missing("eda_top_products.csv")
    with c2:
        if ct is not None:
            excl = st.toggle("Exclude United Kingdom on the map", value=True, key="data_excl_uk")
            d = ct.dropna(subset=["iso3"])
            if excl:
                d = d[d["country"] != "United Kingdom"]
            fig = px.choropleth(d, locations="iso3", color=np.log10(d["revenue_gbp"].clip(lower=1)),
                                hover_name="country", hover_data={"revenue_gbp": ":,.0f", "customers": True, "iso3": False},
                                color_continuous_scale=["#E4EFF6", "#669BBC", "#1D4E6B", "#003049", "#C1121F"])
            fig.update_layout(coloraxis_colorbar=dict(title="log10 £"), geo=dict(showframe=False, bgcolor="rgba(0,0,0,0)",
                              projection_type="natural earth", showcoastlines=False, landcolor="#F4E6CC"))
            show(style_fig(fig, 470, "🌍 Revenue by country", legend=False), "data_map")
        else:
            missing("eda_country.csv")
    if ct is not None:
        top10 = ct.sort_values("revenue_gbp", ascending=False).head(10).sort_values("revenue_gbp")
        fig = px.bar(top10, x="revenue_gbp", y="country", orientation="h", log_x=True, text=top10["revenue_gbp"].map(lambda v: fmt_gbp(v, True)),
                     color="country", color_discrete_sequence=PALETTE)
        fig.update_traces(marker_opacity=0.88, textposition="outside", cliponaxis=False)
        fig.update_layout(xaxis_title="Revenue (£, log scale)", yaxis_title="")
        show(style_fig(fig, 420, "🌍 Top 10 countries by revenue (log scale)", legend=False), "data_country_bar")
        uk = ct.loc[ct["country"] == "United Kingdom", "revenue_gbp"].sum() / ct["revenue_gbp"].sum() * 100
        insight_box(f"The United Kingdom alone brings <b>{fmt_pct(uk)}</b> of revenue, so results mostly describe UK shoppers.", P)

    section("crown", "Revenue concentration (Pareto)", "How much revenue the top customers bring", P)
    pa = load_data("eda_pareto.csv")
    if pa is not None:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pa["customer_rank_pct"], y=pa["cumulative_revenue_pct"], mode="lines", line_shape="spline",
                                 line=dict(color=COLORS["purple"], width=4), fill="tozeroy",
                                 fillcolor=hex_rgba(COLORS["pink"], 0.15), name="Cumulative revenue"))
        fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(dash="dash", color="#9FB3C2"), name="Perfect equality"))
        for p_, col in [(1, COLORS["pink"]), (10, COLORS["orange"]), (20, COLORS["gold"])]:
            row = pa.iloc[(pa["customer_rank_pct"] - p_).abs().argmin()]
            fig.add_trace(go.Scatter(x=[row["customer_rank_pct"]], y=[row["cumulative_revenue_pct"]], mode="markers",
                                     marker=dict(size=14, color=col, line=dict(color="white", width=2)), showlegend=False,
                                     hovertemplate=f"Top {p_}% → %{{y:.1f}}% of revenue<extra></extra>"))
            fig.add_annotation(x=row["customer_rank_pct"], y=row["cumulative_revenue_pct"],
                               text=f"Top {p_}% → {row['cumulative_revenue_pct']:.1f}%", showarrow=True, ax=60, ay=25,
                               bgcolor="white", bordercolor=col)
        fig.update_layout(xaxis_title="% of customers (ranked by spend)", yaxis_title="% of cumulative revenue")
        show(style_fig(fig, 440, "👑 Customer revenue Pareto curve"), "data_pareto")
        r1 = pa.iloc[(pa["customer_rank_pct"] - 1).abs().argmin()]["cumulative_revenue_pct"]
        insight_box(f"The top 1% of customers bring <b>{r1:.1f}%</b> of all revenue — losing one of them hurts a lot. 😱", P)
    else:
        missing("eda_pareto.csv")

    section("chart_up", "R, F, M distributions", "Raw values are very skewed, so F and M were log-transformed", P)
    rd = load_data("eda_rfm_distribution.csv")
    sk = load_data("eda_skewness.csv")
    c1, c2 = st.columns([1.6, 1])
    with c1:
        if rd is not None:
            cc = st.columns([1, 1])
            var = cc[0].radio("Variable", ["R", "F", "M"], horizontal=True, key="data_rfm_var")
            use_log = cc[1].toggle("Log scale (log1p)", value=True, key="data_rfm_log")
            col = f"log_{var}" if use_log else var
            fig = px.histogram(rd, x=col, nbins=50, color_discrete_sequence=[{"R": COLORS["pink"], "F": COLORS["sky"], "M": COLORS["green"]}[var]])
            fig.update_traces(marker_opacity=0.8, marker_line_color="white", marker_line_width=1)
            fig.update_layout(xaxis_title=f"{'log1p(' + var + ')' if use_log else var}", yaxis_title="Customers")
            show(style_fig(fig, 400, f"📊 Distribution of {var}", legend=False), "data_rfm_hist")
        else:
            missing("eda_rfm_distribution.csv")
    with c2:
        if sk is not None:
            d = sk.melt(id_vars="variable", value_vars=["skew_before", "skew_after"], var_name="stage", value_name="skewness")
            d["stage"] = d["stage"].map({"skew_before": "Before log", "skew_after": "After log"})
            fig = px.bar(d, x="variable", y="skewness", color="stage", barmode="group", text=d["skewness"].round(2),
                         color_discrete_map={"Before log": COLORS["red"], "After log": COLORS["green"]})
            fig.update_traces(marker_opacity=0.88, textposition="outside", cliponaxis=False)
            fig.update_layout(xaxis_title="", yaxis_title="Skewness")
            show(style_fig(fig, 400, "📐 Skewness before vs after"), "data_skew")
            logged = ", ".join(sk.loc[sk["log_applied"].astype(str).str.lower() == "true", "variable"])
            insight_box(f"Log transform was applied to <b>{logged or '–'}</b> (|skew| > 1); R stayed as is.", P, "📌")
        else:
            missing("eda_skewness.csv")


# =====================================================================
# 8. HALAMAN 3 — CUSTOMER SEGMENTATION
# =====================================================================
def page_segments():
    P = "segments"
    hero(P, "Customer Segmentation", "Meet our customer groups 🎉 — RFM + K-Means (K = 4), compared with Hierarchical and GMM.",
         chips=["✂️ Cutoff 2011-06-09", "🔢 K = 4", "📏 log1p + standard scaling"], icon_key="people")
    prof = load_data("segment_profile.csv")
    cs = load_data("customer_segments.csv")

    section("people", "The four segments", "Each one gets its own mascot, story and strategy", P)
    if prof is not None:
        p = prof.set_index("segment")
        cols = st.columns(4)
        for i, s in enumerate([x for x in SEG_ORDER if x in p.index]):
            r = p.loc[s]
            c = SEG_COLORS[s]
            with cols[i]:
                html(f"""<div class='seg-card' style='--seg:{c};--soft:{hex_rgba(c, 0.14)}'>
                    <div class='mascot' style='background:radial-gradient(circle,{hex_rgba(c,0.18)},{hex_rgba(c,0.38)})'>{icon(SEG_ICON[s], 48)}</div>
                    {segment_badge(s)}
                    <div class='tagline'>“{SEG_TAGLINE[s]}”</div>
                    <div class='mini-stats'>
                        <div><b>{fmt_int(r['customers'])}</b><span>customers</span></div>
                        <div><b>{fmt_pct(r['revenue_share_pct'])}</b><span>revenue</span></div>
                        <div><b>{int(r['R_median'])}d</b><span>median R</span></div>
                    </div>
                    <div class='strategy'>🎯 <b>{r['recommended_strategy']}</b></div>
                </div>""")
    else:
        missing("segment_profile.csv", "the segment cards")

    section("chart_up", "Who brings the money?", "Share of customers vs share of revenue", P)
    if prof is not None:
        p = seg_sorted(prof)
        c1, c2, c3 = st.columns([1.15, 1.15, 0.7])
        with c3:
            photo_card("1483985988355-763728e1935b", "Big spenders", "A few loyal shoppers carry most of the revenue", "crown", BRICK)
        with c1:
            fig = go.Figure(go.Pie(labels=p["segment"], values=p["customers"], hole=0.55, sort=False,
                                   marker=dict(colors=[SEG_COLORS[s] for s in p["segment"]], line=dict(color="white", width=4)),
                                   textinfo="percent", hovertemplate="%{label}<br>%{value:,} customers<extra></extra>"))
            fig.add_annotation(text=f"<b>{fmt_int(p['customers'].sum())}</b><br>customers", showarrow=False, font=dict(size=16))
            show(style_fig(fig, 420, "🍩 Customer share"), "seg_donut")
        with c2:
            fig = go.Figure(go.Bar(x=p["segment"], y=p["revenue_share_pct"], text=p["revenue_share_pct"].map(fmt_pct),
                                   marker=dict(color=[SEG_COLORS[s] for s in p["segment"]], opacity=0.88), textposition="outside",
                                   cliponaxis=False))
            fig.update_layout(yaxis_title="% of revenue", xaxis_title="")
            show(style_fig(fig, 420, "💷 Revenue share", legend=False), "seg_rev")
        ch = p.set_index("segment")
        if "Champions" in ch.index:
            insight_box(f"Champions are <b>{fmt_pct(ch.loc['Champions', 'customer_share_pct'])}</b> of customers but bring "
                        f"<b>{fmt_pct(ch.loc['Champions', 'revenue_share_pct'])}</b> of revenue. 👑", P)

    section("magnifier", "Segments in 2D / 3D", "PCA projection of the scaled RFM space", P)
    if cs is not None:
        f = st.session_state.get("filters", {})
        d = cs[cs["segment"].isin(f.get("segments", SEG_ORDER))]
        diag = load_data("clustering_diagnostics.csv")
        ev = diag.set_index("metric")["value"] if diag is not None else pd.Series(dtype=float)
        three = st.toggle("Show 3D view", value=False, key="seg_3d") if "PC3" in d else False
        d = d.sample(min(len(d), 5000), random_state=42)
        hover = {"customer_id": True, "R": True, "F": True, "M": ":,.0f", "PC1": False, "PC2": False}
        if three:
            fig = px.scatter_3d(d, x="PC1", y="PC2", z="PC3", color="segment", color_discrete_map=SEG_COLORS,
                                category_orders={"segment": SEG_ORDER}, opacity=0.7, hover_data=hover)
            fig.update_traces(marker=dict(size=3))
        else:
            fig = px.scatter(d, x="PC1", y="PC2", color="segment", color_discrete_map=SEG_COLORS,
                             category_orders={"segment": SEG_ORDER}, opacity=0.6, hover_data=hover)
            fig.update_traces(marker=dict(size=7, line=dict(color="white", width=0.5)))
            cen = d.groupby("segment")[["PC1", "PC2"]].mean().reset_index()
            fig.add_trace(go.Scatter(x=cen["PC1"], y=cen["PC2"], mode="markers+text", text=cen["segment"], textposition="top center",
                                     marker=dict(symbol="star", size=20, color=[SEG_COLORS[s] for s in cen["segment"]],
                                                 line=dict(color="#003049", width=1.5)), name="Centroid"))
            x1 = ev.get("pca_explained_var_pc1", np.nan) * 100
            y1 = ev.get("pca_explained_var_pc2", np.nan) * 100
            fig.update_layout(xaxis_title=f"PC1 ({x1:.1f}%)", yaxis_title=f"PC2 ({y1:.1f}%)")
        show(style_fig(fig, 520, "🗺️ PCA projection of customer segments"), "seg_pca")
        if not ev.empty:
            insight_box(f"PC1 + PC2 explain <b>{(ev.get('pca_explained_var_pc1', 0) + ev.get('pca_explained_var_pc2', 0)) * 100:.1f}%</b> "
                        "of the variation, so this 2D map is a faithful picture of the clusters.", P)
    else:
        missing("customer_segments.csv", "the PCA scatter")

    section("puzzle", "RFM fingerprint of each segment", "Heatmap of medians + radar of the RFM index", P)
    idx = load_data("segment_rfm_index.csv")
    c1, c2 = st.columns(2)
    with c1:
        if prof is not None:
            p = seg_sorted(prof).set_index("segment")[["R_median", "F_median", "M_median"]]
            norm = (p - p.min()) / (p.max() - p.min()).replace(0, 1)
            text = [[f"{v:,.0f}" if j != 2 else fmt_gbp(v) for j, v in enumerate(row)] for row in p.values]
            fig = go.Figure(go.Heatmap(z=norm.values, x=["Recency (days)", "Frequency", "Monetary (£)"], y=p.index,
                                       text=text, texttemplate="%{text}", textfont=dict(size=15, color="#003049"),
                                       colorscale=[[0, "#FDF0D5"], [0.5, "#D9A86C"], [1, "#C1121F"]],
                                       colorbar=dict(title="relative"), hovertemplate="%{y} · %{x}: %{text}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            show(style_fig(fig, 420, "🔥 Median R, F, M", legend=False), "seg_heat")
    with c2:
        if idx is not None:
            fig = go.Figure()
            cats = ["R_index", "F_index", "M_index"]
            for _, r in seg_sorted(idx).iterrows():
                vals = [r[c] for c in cats] + [r[cats[0]]]
                fig.add_trace(go.Scatterpolar(r=vals, theta=["Recency", "Frequency", "Monetary", "Recency"], fill="toself",
                                              name=r["segment"], line=dict(color=SEG_COLORS[r["segment"]], width=3),
                                              fillcolor=hex_rgba(SEG_COLORS[r["segment"]], 0.18)))
            fig.update_layout(polar=dict(bgcolor="rgba(255,255,255,0.6)", radialaxis=dict(type="log", gridcolor=COLORS["grid"], tickfont=dict(size=9, color="#7F93A3")),
                                         angularaxis=dict(gridcolor=COLORS["grid"])))
            show(style_fig(fig, 420, "🕸️ RFM index (100 = median customer, log)"), "seg_radar")
        else:
            missing("segment_rfm_index.csv", "the radar chart")
    if idx is not None:
        t = idx.set_index("segment")
        if "Champions" in t.index:
            insight_box(f"Champions buy <b>{t.loc['Champions', 'F_index'] / 100:.1f}×</b> as often and spend "
                        f"<b>{t.loc['Champions', 'M_index'] / 100:.1f}×</b> as much as the median customer. Higher R means a longer silence.", P)

    section("check", "How well-separated are the segments?", "Silhouette by segment", P)
    sil = load_data("segment_silhouette_summary.csv")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        if sil is not None:
            d = seg_sorted(sil)
            fig = go.Figure(go.Bar(x=d["segment"], y=d["mean_silhouette"], text=d["mean_silhouette"].round(3),
                                   marker=dict(color=[SEG_COLORS[s] for s in d["segment"]], opacity=0.88),
                                   textposition="outside", cliponaxis=False,
                                   customdata=d["pct_negative"], hovertemplate="%{x}<br>mean %{y:.3f}<br>%{customdata:.2f}% negative<extra></extra>"))
            fig.update_layout(yaxis_title="Mean silhouette", xaxis_title="")
            show(style_fig(fig, 400, "✅ Mean silhouette per segment", legend=False), "seg_sil")
            worst = d.loc[d["pct_negative"].idxmax()]
            insight_box(f"Few customers sit in the 'wrong' cluster: the highest share of negative silhouettes is "
                        f"{fmt_pct(worst['pct_negative'], 2)} ({worst['segment']}).", P)
        else:
            missing("segment_silhouette_summary.csv")
    with c2:
        static_image("silhouette_plot.png", "Silhouette plot per segment (static)")

    section("dice", "Choosing K", "Elbow, Silhouette, Davies-Bouldin and Calinski-Harabasz", P)
    ks = load_data("k_selection.csv")
    if ks is not None:
        fig = make_subplots(rows=1, cols=4, subplot_titles=["Inertia (elbow) ↓", "Silhouette ↑", "Davies-Bouldin ↓", "Calinski-Harabasz ↑"])
        for i, (col, c) in enumerate([("inertia", COLORS["purple"]), ("silhouette", COLORS["pink"]),
                                      ("dbi", COLORS["sky"]), ("ch", COLORS["gold"])], start=1):
            fig.add_trace(go.Scatter(x=ks["K"], y=ks[col], mode="lines+markers", line_shape="spline",
                                     line=dict(color=c, width=3), marker=dict(size=9), showlegend=False), 1, i)
            k4 = ks[ks["K"] == 4]
            fig.add_trace(go.Scatter(x=k4["K"], y=k4[col], mode="markers", marker=dict(size=17, symbol="star", color=COLORS["orange"],
                                     line=dict(color="white", width=1.5)), showlegend=False, hovertemplate="K = 4<extra></extra>"), 1, i)
        show(style_fig(fig, 340, legend=False), "seg_k")
        bk = int(ks.loc[ks["silhouette"].idxmax(), "K"])
        html(f"""<div class='callout' style='--c:{COLORS["orange"]}'>⭐ <b>Why K = 4 and not K = {bk}?</b>
             The metrics look best at K = {bk}, but that split only separates active vs inactive customers — not useful for marketing.
             K = 4 keeps good quality (Silhouette {ks.loc[ks['K'] == 4, 'silhouette'].iloc[0]:.3f}) and gives four actionable groups.</div>""")
    else:
        missing("k_selection.csv")

    section("trophy", "K-Means vs Hierarchical vs GMM", "Which algorithm builds the best groups?", P)
    comp = load_data("clustering_comparison.csv")
    ari = load_data("clustering_agreement_ari.csv")
    if comp is not None:
        best = comp.loc[comp["silhouette"].idxmax(), "method"]
        html(f"<span class='badge' style='background:linear-gradient(90deg,{COLORS['gold']},{COLORS['orange']})'>🏆 {best} wins</span>")
        fig = make_subplots(rows=1, cols=3, subplot_titles=["Silhouette (higher = better)", "Davies-Bouldin (lower = better)",
                                                            "Calinski-Harabasz (higher = better)"])
        for i, (col, fmt) in enumerate([("silhouette", ".3f"), ("dbi", ".3f"), ("ch", ",.0f")], start=1):
            fig.add_trace(go.Bar(x=comp["method"], y=comp[col], text=comp[col].map(lambda v: format(v, fmt)), textposition="outside",
                                 marker=dict(color=[METHOD_COLORS.get(m, COLORS["purple"]) for m in comp["method"]], opacity=0.88,
                                             line=dict(color=["#003049" if m == best else "white" for m in comp["method"]], width=2)),
                                 showlegend=False, cliponaxis=False), 1, i)
        show(style_fig(fig, 380, legend=False), "seg_comp")
        c1, c2 = st.columns([1, 1])
        with c1:
            if ari is not None:
                mtx = ari.pivot(index="method_a", columns="method_b", values="ari")
                order = [m for m in ["K-Means", "Hierarchical", "GMM"] if m in mtx.index]
                mtx = mtx.loc[order, order]
                fig = go.Figure(go.Heatmap(z=mtx.values, x=mtx.columns, y=mtx.index, text=np.round(mtx.values, 3), texttemplate="%{text}",
                                           colorscale=[[0, "#FDF0D5"], [0.5, "#D9A86C"], [1, "#003049"]], zmin=0, zmax=1,
                                           textfont=dict(size=15)))
                fig.update_yaxes(autorange="reversed")
                show(style_fig(fig, 360, "🤝 Agreement between methods (ARI)", legend=False), "seg_ari")
        with c2:
            stab = load_data("clustering_stability.csv")
            hop = load_data("hopkins.csv")
            if stab is not None:
                fig = go.Figure(go.Histogram(x=stab["ari"], nbinsx=15, marker=dict(color=COLORS["gold"], opacity=0.85,
                                                                                    line=dict(color="white", width=1))))
                fig.add_vline(x=stab["ari"].mean(), line_dash="dash", line_color=COLORS["pink"],
                              annotation_text=f"mean {stab['ari'].mean():.3f}")
                fig.update_layout(xaxis_title="ARI vs full-data K-Means", yaxis_title="Bootstrap runs")
                show(style_fig(fig, 360, "🔁 K-Means stability (50 bootstraps)", legend=False), "seg_stab")
            hv = hop.set_index("metric")["value"].get("hopkins_statistic") if hop is not None else None
            msg = f"K-Means has the best Silhouette and CH; bootstrap ARI {stab['ari'].mean():.3f} shows the segments are stable." if stab is not None else ""
            if hv is not None:
                msg += f" Hopkins statistic {float(hv):.3f} (close to 1) confirms the data is clusterable."
            if msg:
                insight_box(msg, P)
        with st.expander("🌳 Dendrogram (Ward) and GMM covariance check"):
            static_image("dendrogram.png", "Hierarchical clustering dendrogram (static)")
            g = load_data("gmm_covariance_comparison.csv")
            if g is not None:
                st.dataframe(g, width="stretch", hide_index=True, key="seg_gmm_tbl")
    else:
        missing("clustering_comparison.csv")

    section("scale", "Are the segments really different?", "Kruskal-Wallis + pairwise Mann-Whitney (Bonferroni)", P)
    stt = load_data("segment_stat_tests.csv")
    if stt is not None:
        kw = stt[stt["test"] == "Kruskal-Wallis"][["variable", "statistic", "p_value"]].rename(
            columns={"variable": "Variable", "statistic": "H statistic", "p_value": "p-value"})
        mw = stt[stt["test"] != "Kruskal-Wallis"]
        sig_n = int(mw["significant_0_05"].astype(str).str.lower().eq("true").sum())
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.dataframe(kw, width="stretch", hide_index=True, key="seg_kw",
                         column_config={"H statistic": st.column_config.NumberColumn(format="%.1f"),
                                        "p-value": st.column_config.NumberColumn(format="%.2e")})
            insight_box(f"All three Kruskal-Wallis tests reject 'no difference', and <b>{sig_n} of {len(mw)}</b> pairwise "
                        "comparisons stay significant after Bonferroni correction.", P, "📌")
        with c2:
            with st.expander("See all pairwise Mann-Whitney tests"):
                st.dataframe(mw[["comparison", "variable", "p_value_adjusted", "significant_0_05"]], width="stretch",
                             hide_index=True, key="seg_mw",
                             column_config={"p_value_adjusted": st.column_config.NumberColumn("adjusted p", format="%.2e")})
    else:
        missing("segment_stat_tests.csv")


# =====================================================================
# 9. HALAMAN 4 — CHURN PREDICTION
# =====================================================================
def gauge(value, title, color, maxv=1.0, suffix="", height=260, key=None):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number=dict(suffix=suffix, font=dict(size=38, color=COLORS["ink"])),
        title=dict(text=title, font=dict(size=15, color=COLORS["ink"])),
        gauge=dict(axis=dict(range=[0, maxv], tickcolor="#9FB3C2"), bar=dict(color=color, thickness=0.3),
                   bgcolor="white", borderwidth=0,
                   steps=[dict(range=[0, maxv * 0.5], color="#FBE7E7"), dict(range=[maxv * 0.5, maxv * 0.75], color="#F4CACA"),
                          dict(range=[maxv * 0.75, maxv], color="#EBB0B0")])))
    show(style_fig(fig, height, legend=False), key)


def page_churn():
    P = "churn"
    kpi = load_kpi()
    hero(P, "Churn Prediction", "Who might leave us? 🥺 Three models compete to spot customers who will stop buying.",
         chips=[f"✂️ Cutoff {kpi.get('churn_cutoff', '2011-06-09')}", f"⏳ {kpi.get('churn_window_months', 6)}-month window",
                f"📉 Churn rate {fmt_pct(kpi.get('overall_churn_rate'))}"], icon_key="crystal")

    cdef, cimg = st.columns([2.2, 1])
    with cimg:
        photo_card("1556742049-0cfed4f6a45d", "Keep them smiling", "Happy customers come back", "heart", LAVA)
    with cdef:
      html(f"""<div class='callout' style='--c:{COLORS["pink"]};height:100%'>🔮 <b>What does “churn” mean here?</b><br>
    A customer who bought <b>before {kpi.get('churn_cutoff', '2011-06-09')}</b> but made <b>no purchase in the next
    {kpi.get('churn_window_months', 6)} months</b> is labelled churn = 1. Features are computed only from data before the cutoff,
    so the model never “peeks” into the future.<br><br>📦 Think of it as an empty doorstep: no new parcel for {kpi.get('churn_window_months', 6)} months.</div>""")

    section("trophy", "Model showdown", "5-fold cross-validation on the training set", P)
    mc = load_data("churn_model_comparison.csv")
    if mc is not None:
        best = mc.loc[mc["roc_auc"].idxmax()]
        metrics = ["roc_auc", "average_precision", "accuracy", "precision", "recall", "f1"]
        names = {"roc_auc": "ROC AUC", "average_precision": "Avg precision", "accuracy": "Accuracy",
                 "precision": "Precision", "recall": "Recall", "f1": "F1"}
        d = mc.melt(id_vars="model", value_vars=metrics, var_name="metric", value_name="score")
        d["metric"] = d["metric"].map(names)
        d["model_label"] = d["model"].map(lambda m: f"🏆 {m}" if m == best["model"] else m)
        cmap = {(f"🏆 {m}" if m == best["model"] else m): c for m, c in MODEL_COLORS.items()}
        fig = px.bar(d, x="metric", y="score", color="model_label", barmode="group", text=d["score"].round(3),
                     color_discrete_map=cmap)
        fig.update_traces(marker_opacity=0.88, textposition="outside", textfont_size=10, cliponaxis=False)
        fig.update_layout(yaxis_range=[0, 1.05], xaxis_title="", yaxis_title="Score", legend_title_text="")
        show(style_fig(fig, 440, "🏁 Three models, six metrics"), "churn_models")
        c1, c2, c3 = st.columns([1, 1, 1.1])
        with c1:
            gauge(float(best["roc_auc"]), f"🏆 {best['model']} — ROC AUC", COLORS["pink"], key="churn_g_auc")
        with c2:
            gauge(float(best["f1"]), "F1 score", COLORS["purple"], key="churn_g_f1")
        with c3:
            st.write("")
            html(f"""<div class='card'><div style='font-size:2.4rem'>{icon('trophy', 52)}</div>
                 <h4 style='margin:.3rem 0'>{best['model']}</h4>
                 <div class='muted'>Best CV AUC {best['roc_auc']:.3f} · precision {best['precision']:.3f} · recall {best['recall']:.3f}</div></div>""")
        spread = mc["roc_auc"].max() - mc["roc_auc"].min()
        tail = ("the three models are within " + f"{spread:.3f} AUC of each other, so the signal comes mostly from the features."
                if spread < 0.02 else f"it beats the weakest model by {spread:.3f} AUC.")
        insight_box(f"<b>{best['model']}</b> wins with CV AUC <b>{best['roc_auc']:.3f}</b> and F1 <b>{best['f1']:.3f}</b>; {tail}", P)
    else:
        missing("churn_model_comparison.csv")

    section("chart_up", "ROC curves & confusion matrix", "Hold-out test set (25%)", P)
    roc = load_data("roc_curve_data.csv")
    cm = load_data("confusion_matrix.csv")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        if roc is not None:
            fig = go.Figure()
            for mname, g in roc.groupby("model", sort=False):
                fig.add_trace(go.Scatter(x=g["fpr"], y=g["tpr"], mode="lines", name=f"{mname} (AUC {g['auc'].iloc[0]:.3f})",
                                         line=dict(color=MODEL_COLORS.get(mname, COLORS["purple"]), width=3.5)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#9FB3C2"), name="Random guess"))
            fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
            style_fig(fig, 440, "📈 ROC curves")
            fig.update_layout(legend=dict(y=0.04, x=0.98, yanchor="bottom", xanchor="right", orientation="v",
                                          bgcolor="rgba(255,253,248,0.9)", bordercolor="#F1E3C8", borderwidth=1))
            show(fig, "churn_roc")
        else:
            missing("roc_curve_data.csv")
    with c2:
        if cm is not None:
            mtx = cm.pivot(index="actual", columns="predicted", values="count").reindex(index=["Active", "Churn"], columns=["Active", "Churn"])
            fig = go.Figure(go.Heatmap(z=mtx.values, x=["Pred: Active", "Pred: Churn"], y=["Actual: Active", "Actual: Churn"],
                                       text=mtx.values, texttemplate="%{text:,}", textfont=dict(size=22, color="white"),
                                       colorscale=[[0, "#669BBC"], [0.5, "#1D4E6B"], [1, "#C1121F"]], showscale=False))
            fig.update_yaxes(autorange="reversed")
            show(style_fig(fig, 440, "🧮 Confusion matrix (best model)", legend=False), "churn_cm")
            tp = mtx.loc["Churn", "Churn"]
            insight_box(f"The model correctly flags <b>{fmt_int(tp)}</b> of {fmt_int(mtx.loc['Churn'].sum())} churners in the test set "
                        f"(recall {tp / mtx.loc['Churn'].sum() * 100:.1f}%).", P)
        else:
            missing("confusion_matrix.csv")

    section("brain", "What drives churn?", "Permutation importance, SHAP and odds ratios", P)
    imp = load_data("permutation_importance.csv")
    shp = load_data("shap_values_sample.csv")
    odds = load_data("logreg_odds_ratio.csv")
    t1, t2, t3 = st.tabs(["🎯 Permutation importance", "🐝 SHAP (interactive)", "⚖️ Odds ratios"])
    with t1:
        if imp is not None:
            d = imp.sort_values("mean_auc_drop")
            fig = go.Figure(go.Bar(x=d["mean_auc_drop"], y=d["feature"], orientation="h",
                                   error_x=dict(type="data", array=d["std"], color="#5C7285"),
                                   marker=dict(color=d["mean_auc_drop"], colorscale=[[0, "#F4CACA"], [1, "#C1121F"]], opacity=0.9),
                                   text=d["mean_auc_drop"].round(4), textposition="outside", cliponaxis=False))
            fig.update_layout(xaxis_title="Drop in AUC when the feature is shuffled", yaxis_title="")
            show(style_fig(fig, 380, "🎯 Permutation importance", legend=False), "churn_imp")
            top = imp.iloc[0]
            insight_box(f"<b>{FEATURE_INFO.get(top['feature'], (top['feature'],))[0]}</b> is the strongest signal: shuffling it drops "
                        f"AUC by {top['mean_auc_drop']:.3f}.", P)
        else:
            missing("permutation_importance.csv")
    with t2:
        if shp is not None:
            feats = [c[5:] for c in shp.columns if c.startswith("shap_")]
            order = sorted(feats, key=lambda f: shp[f"shap_{f}"].abs().mean())
            fig = go.Figure()
            rng = np.random.default_rng(42)
            for i, f in enumerate(order):
                val = shp[f]
                pct = val.rank(pct=True)
                fig.add_trace(go.Scatter(
                    x=shp[f"shap_{f}"], y=i + rng.uniform(-0.28, 0.28, len(shp)), mode="markers", name=f, showlegend=False,
                    marker=dict(size=7, color=pct, colorscale=[[0, STEEL], [0.35, PAPAYA], [0.7, BRICK], [1, LAVA]], cmin=0, cmax=1, opacity=0.8,
                                showscale=(i == len(order) - 1), colorbar=dict(title="feature<br>value", tickvals=[0, 1], ticktext=["low", "high"])),
                    customdata=np.c_[val], hovertemplate=f"{f} = %{{customdata[0]:,.2f}}<br>SHAP %{{x:.3f}}<extra></extra>"))
            fig.add_vline(x=0, line_color="#9FB3C2")
            fig.update_layout(yaxis=dict(tickvals=list(range(len(order))), ticktext=order), xaxis_title="SHAP value (impact on churn log-odds)")
            show(style_fig(fig, 420, "🐝 SHAP beeswarm (sample of test customers)", legend=False), "churn_shap")
            msg = "Points to the right push the prediction toward churn, points to the left push toward staying."
            if "R" in shp and "shap_R" in shp:
                corr = np.corrcoef(shp["R"].rank(), shp["shap_R"])[0, 1]
                if corr > 0.3:
                    msg += " High Recency (bright) sits on the right: a long silence → higher churn risk."
            insight_box(msg, P, "📌")
            with st.expander("Static SHAP summary plot"):
                static_image("shap_summary.png", "SHAP summary (static)")
        else:
            missing("shap_values_sample.csv")
    with t3:
        if odds is not None:
            d = odds.sort_values("odds_ratio")
            fig = go.Figure(go.Bar(x=d["odds_ratio"], y=d["feature"], orientation="h", text=d["odds_ratio"].round(3),
                                   marker=dict(color=[COLORS["red"] if v > 1 else COLORS["green"] for v in d["odds_ratio"]], opacity=0.88),
                                   textposition="outside", cliponaxis=False))
            fig.add_vline(x=1, line_dash="dash", line_color="#5C7285")
            fig.update_layout(xaxis_title="Odds ratio per 1 SD (log1p scale)", yaxis_title="")
            show(style_fig(fig, 360, "⚖️ Logistic Regression odds ratios", legend=False), "churn_odds")
            insight_box("Red bars (> 1) raise churn risk, green bars (< 1) lower it.", P, "📌")
        else:
            missing("logreg_odds_ratio.csv")

    section("books", "The features in plain language", "Selected by RFECV", P)
    sel = load_data("selected_features.csv")
    rf = load_data("rfecv_curve.csv")
    feats = list(sel["feature"]) if sel is not None else ["R", "F", "M", "M90"]
    cols = st.columns(len(feats))
    for i, f in enumerate(feats):
        name, ik, desc = FEATURE_INFO.get(f, (f, "sparkles", ""))
        with cols[i]:
            html(f"<div class='card' style='text-align:center'>{icon(ik, 40)}<h4 style='margin:.4rem 0 .2rem 0'>{f}</h4>"
                 f"<div style='font-weight:600;color:{COLORS['pink']}'>{name}</div><div class='muted'>{desc}</div></div>")
    if rf is not None:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(rf["n_features"]) + list(rf["n_features"])[::-1],
                                 y=list(rf["mean_auc"] + rf["std_auc"]) + list(rf["mean_auc"] - rf["std_auc"])[::-1],
                                 fill="toself", fillcolor=hex_rgba(COLORS["pink"], 0.15), line=dict(color="rgba(0,0,0,0)"), name="± 1 SD"))
        fig.add_trace(go.Scatter(x=rf["n_features"], y=rf["mean_auc"], mode="lines+markers", line_shape="spline",
                                 line=dict(color=COLORS["pink"], width=3.5), marker=dict(size=9), name="Mean CV AUC"))
        fig.add_vline(x=len(feats), line_dash="dash", line_color=COLORS["purple"], annotation_text=f"{len(feats)} features selected")
        fig.update_layout(xaxis_title="Number of features", yaxis_title="CV AUC", xaxis=dict(dtick=1))
        show(style_fig(fig, 360, "🧪 RFECV — AUC vs number of features"), "churn_rfecv")
        at_sel = rf.loc[rf["n_features"] == len(feats), "mean_auc"]
        gap = rf["mean_auc"].max() - (at_sel.iloc[0] if len(at_sel) else rf["mean_auc"].max())
        fs = load_data("feature_selection_rfecv.csv")
        if fs is not None:
            with st.expander("🏷️ RFECV ranking of all 9 candidate features"):
                st.dataframe(fs, width="stretch", hide_index=True, key="churn_rfecv_tbl")
        insight_box(f"RFECV keeps <b>{len(feats)}</b> features ({', '.join(feats)}); the best AUC with any number of features is only "
                    f"{gap:.4f} higher, so the simpler model wins.", P)

    section("people", "Churn by segment", "Actual churn vs average predicted probability", P)
    cbs = load_data("churn_by_segment.csv")
    if cbs is not None:
        d = seg_sorted(cbs)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=d["segment"], y=d["churn_rate_actual_pct"], name="Actual churn %",
                             marker=dict(color=[SEG_COLORS[s] for s in d["segment"]], opacity=0.92),
                             text=d["churn_rate_actual_pct"].map(fmt_pct), textposition="outside", cliponaxis=False))
        fig.add_trace(go.Bar(x=d["segment"], y=d["avg_prob_churn_pct"], name="Avg predicted %",
                             marker=dict(color=[hex_rgba(SEG_COLORS[s], 0.4) for s in d["segment"]], pattern_shape="/"),
                             text=d["avg_prob_churn_pct"].map(fmt_pct), textposition="outside", cliponaxis=False))
        fig.update_layout(barmode="group", yaxis_title="%", xaxis_title="")
        show(style_fig(fig, 420, "📉 Churn rate per segment"), "churn_seg")
        hi, lo = d.loc[d["churn_rate_actual_pct"].idxmax()], d.loc[d["churn_rate_actual_pct"].idxmin()]
        insight_box(f"Churn climbs from <b>{fmt_pct(lo['churn_rate_actual_pct'])}</b> ({lo['segment']}) to "
                    f"<b>{fmt_pct(hi['churn_rate_actual_pct'])}</b> ({hi['segment']}) — the RFM segments already tell a churn story.", P)
    else:
        missing("churn_by_segment.csv")

    section("target", "Gains & lift", "If we contact the riskiest customers first, how many churners do we reach?", P)
    gl = load_data("gains_lift.csv")
    if gl is not None:
        c1, c2 = st.columns(2)
        with c1:
            x = [0] + list(gl["cumulative_customers_pct"])
            y = [0] + list(gl["cumulative_churners_pct"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", line_shape="spline", line=dict(color=COLORS["pink"], width=4),
                                     fill="tozeroy", fillcolor=hex_rgba(COLORS["pink"], 0.15), name="Model"))
            fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(dash="dash", color="#9FB3C2"), name="Random"))
            fig.update_layout(xaxis_title="% of customers contacted", yaxis_title="% of churners reached")
            show(style_fig(fig, 400, "🎯 Cumulative gains"), "churn_gains")
        with c2:
            fig = go.Figure(go.Bar(x=gl["decile"], y=gl["lift"], text=gl["lift"].round(2),
                                   marker=dict(color=gl["lift"], colorscale=[[0, "#F9DCDC"], [1, "#C1121F"]], opacity=0.9),
                                   textposition="outside", cliponaxis=False))
            fig.add_hline(y=1, line_dash="dash", line_color="#5C7285")
            fig.update_layout(xaxis_title="Decile (1 = riskiest 10%)", yaxis_title="Cumulative lift", xaxis=dict(dtick=1))
            show(style_fig(fig, 400, "🚀 Cumulative lift by decile", legend=False), "churn_lift")
        g1, g2 = gl.iloc[0], gl.iloc[1]
        insight_box(f"Contacting the top 10% catches <b>{fmt_pct(g1['cumulative_churners_pct'])}</b> of churners (lift {g1['lift']:.2f}); "
                    f"the top 20% catches <b>{fmt_pct(g2['cumulative_churners_pct'])}</b> (lift <b>{g2['lift']:.2f}×</b>).", P)
    else:
        missing("gains_lift.csv")

    section("tools", "Robustness checks", "Different cutoffs/windows, and adding segment labels", P)
    sens = load_data("sensitivity_analysis.csv")
    wvs = load_data("model_with_vs_without_segment.csv")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        if sens is not None:
            d = sens.copy()
            d["scenario"] = d["cutoff_date"].astype(str) + " · " + d["window_months"].astype(str) + "m"
            fig = go.Figure()
            fig.add_trace(go.Bar(x=d["scenario"], y=d["auc"], name="AUC", marker=dict(color=COLORS["pink"], opacity=0.88),
                                 text=d["auc"].round(3), textposition="outside", cliponaxis=False))
            fig.add_trace(go.Bar(x=d["scenario"], y=d["f1"], name="F1", marker=dict(color=COLORS["purple"], opacity=0.75),
                                 text=d["f1"].round(3), textposition="outside", cliponaxis=False))
            fig.add_trace(go.Scatter(x=d["scenario"], y=d["churn_rate"], name="Churn rate", mode="lines+markers",
                                     line=dict(color=COLORS["orange"], width=3, dash="dot"), marker=dict(size=10)))
            fig.update_layout(barmode="group", yaxis_range=[0, 1.05], xaxis_title="Cutoff · window", yaxis_title="")
            show(style_fig(fig, 400, "🧪 Sensitivity analysis"), "churn_sens")
            insight_box(f"AUC stays between <b>{d['auc'].min():.3f}</b> and <b>{d['auc'].max():.3f}</b> across scenarios — the model is not "
                        "tied to one lucky cutoff.", P)
        else:
            missing("sensitivity_analysis.csv")
    with c2:
        if wvs is not None:
            st.dataframe(wvs, width="stretch", hide_index=True, key="churn_wvs",
                         column_config={"auc_without_segment": st.column_config.NumberColumn("AUC without segment", format="%.4f"),
                                        "auc_with_segment": st.column_config.NumberColumn("AUC with segment", format="%.4f"),
                                        "difference": st.column_config.NumberColumn("Δ", format="%+.4f")})
            insight_box(f"Adding segment dummies changes AUC by at most {wvs['difference'].abs().max():.4f}: R, F, M already "
                        "contain the segment information.", P, "📌")

    section("game", "What-if predictor", "Move the sliders and watch the churn risk change", P)
    what_if()


def what_if():
    P = "churn"
    bundle, status = load_model("churn.joblib")
    seg_bundle, _ = load_model("segmentasi.joblib")
    scores = load_data("churn_scores.csv")
    if bundle is None:
        if status == "missing":
            st.warning("🙈 `models/churn.joblib` was not found — copy the `models/` folder from Stage A to use the predictor.")
        else:
            st.warning(f"😵 The model could not be loaded ({status}). This usually means a different scikit-learn version: "
                       "install the version listed in `models/versions.txt`.")
        return
    model = bundle.get("model")
    feats = bundle.get("fitur") or bundle.get("features") or ["R", "F", "M", "M90"]
    mname = bundle.get("nama") or bundle.get("name") or "model"

    left, right = st.columns([1.05, 1])
    values = {}
    with left:
        html(f"<div class='muted'>Model: <b>{mname}</b> · features: {', '.join(feats)}</div>")
        for f in feats:
            col = FEATURE_ALIASES.get(f, f)
            label, ik, _ = FEATURE_INFO.get(col, (col, "sparkles", ""))
            if scores is not None and col in scores:
                s = scores[col].astype(float)
                lo, hi, med = float(s.min()), float(s.quantile(0.99)), float(s.median())
            else:
                lo, hi, med = 0.0, 1000.0, 100.0
            if col in ("R", "F", "tenure", "unique_products"):
                values[f] = st.slider(f"{ICONS[ik][1]} {label} ({col})", int(lo), max(int(hi), int(lo) + 1), int(med), key=f"wi_{f}")
            elif col == "cancel_ratio":
                values[f] = st.slider(f"{ICONS[ik][1]} {label}", 0.0, 1.0, float(med), 0.01, key=f"wi_{f}")
            else:
                step = max(round((hi - lo) / 200, 0), 1.0)
                values[f] = st.slider(f"{ICONS[ik][1]} {label} ({col}, £)" if col in ("M", "M90", "AOV") else f"{label} ({col})",
                                      float(lo), float(max(hi, lo + 1)), float(med), step, key=f"wi_{f}")
        go_btn = st.button("🔮 Predict churn risk", key="wi_btn")
    X = pd.DataFrame([[values[f] for f in feats]], columns=feats)
    try:
        prob = float(model.predict_proba(X)[0, 1])
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return
    if prob < 0.3:
        level, color, emo = "Low", COLORS["green"], "😊"
    elif prob < 0.5:
        level, color, emo = "Medium", COLORS["gold"], "😐"
    else:
        level, color, emo = "High", COLORS["red"], "🥺"

    # tebak segmen dengan model segmentasi (bila R, F, M tersedia)
    seg = None
    if seg_bundle is not None:
        try:
            rfm_in = {}
            for k in ["R", "F", "M"]:
                rfm_in[k] = values.get(k, float(scores[k].median()) if scores is not None else 0.0)
            row = pd.DataFrame([rfm_in])[["R", "F", "M"]].astype(float)
            for c in seg_bundle.get("kolom_log", ["F", "M"]):
                row[c] = np.log1p(row[c])
            cl = int(seg_bundle["kmeans"].predict(seg_bundle["scaler"].transform(row))[0])
            seg = seg_bundle["nama"][cl]
        except Exception:
            seg = None

    m_val = values.get("M")
    med_m = float(scores["M"].median()) if scores is not None and "M" in scores else None
    high_spend = (m_val is not None and med_m is not None and m_val >= med_m)
    if prob >= 0.5 and high_spend:
        action = "🚨 <b>1 Rescue</b> — personal win-back offer, priority customer service."
    elif prob >= 0.5:
        action = "📨 <b>3 Low-cost campaign</b> — automated voucher or email with bundled products."
    elif high_spend:
        action = "🛡️ <b>2 Retain</b> — loyalty perks and early access to new items."
    else:
        action = "👀 <b>4 Monitor</b> — keep in regular newsletters, no special spend."
    with right:
        gauge(prob * 100, f"{emo} Churn probability", color, maxv=100, suffix="%", height=300, key="wi_gauge")
        html(f"""<div class='card' style='border-top:6px solid {color}'>
            <div style='display:flex;gap:.6rem;align-items:center;flex-wrap:wrap'>
                <span class='badge' style='background:{color}'>{level} risk</span>
                {segment_badge(seg) if seg else ''}</div>
            <div style='margin-top:.6rem'>{action}</div>
            <div class='muted' style='margin-top:.4rem'>Risk bands: Low &lt; 30% · Medium 30–50% · High ≥ 50% (the 0.5 threshold matches the priority rule).
            {'' if med_m is None else f'High spend = M ≥ median {fmt_gbp(med_m)}.'}</div></div>""")
    if go_btn:
        st.toast(f"{emo} Churn risk: {prob * 100:.1f}% ({level})")
        if level == "Low":
            st.balloons()
        elif level == "High":
            st.snow()


# =====================================================================
# 10. HALAMAN 5 — RISK & VALUE PRIORITIZATION
# =====================================================================
def page_risk():
    P = "risk"
    hero(P, "Risk & Value Prioritization", "Who should we call first? 🎯 Churn probability × money at stake.",
         chips=["💷 Value at risk = P(churn) × M", "🎯 4 priority groups"], icon_key="target")
    scores_all = load_data("churn_scores.csv")
    if scores_all is None:
        missing("churn_scores.csv", "this page")
        return
    scores = apply_filters(scores_all)
    if filters_active():
        st.caption(f"🎛️ Filters active: showing {fmt_int(len(scores))} of {fmt_int(len(scores_all))} customers.")
    if scores.empty:
        st.warning("No customers match the current filters 🙈 — widen them in the sidebar.")
        return

    c = st.columns(4)
    for i, p in enumerate(PRIORITY_ORDER):
        d = scores[scores["priority"] == p]
        with c[i]:
            kpi_card(["fire", "shield", "mail", "eyes"][i], p, fmt_int(len(d)), f"{fmt_gbp(d['value_at_risk'].sum(), True)} at risk",
                     PRIORITY_COLORS[p])

    st.write("")
    rc = st.columns(3)
    with rc[0]:
        photo_card("1586528116311-ad8dd3c8310d", "Every parcel counts", "Value at risk = money we may lose", "package", NAVY)
    with rc[1]:
        photo_card("1607082348824-0a96f2a4b9da", "Rescue first", "High value + high risk customers", "fire", BRICK)
    with rc[2]:
        photo_card("1513201099705-a9746e1e201f", "Win them back", "A small gift goes a long way", "gift", LAVA)
    section("target", "Risk vs value quadrant", "Each bubble is a customer; size = value at risk", P)
    med_m = scores_all["M"].median()
    d = scores.sample(min(len(scores), 5000), random_state=42)
    fig = px.scatter(d, x="prob_churn", y="M", color="segment", size="value_at_risk", size_max=28, log_y=True,
                     color_discrete_map=SEG_COLORS, category_orders={"segment": SEG_ORDER}, opacity=0.65,
                     hover_data={"customer_id": True, "priority": True, "value_at_risk": ":,.0f", "M": ":,.0f", "prob_churn": ":.2f"})
    fig.update_traces(marker=dict(line=dict(color="white", width=0.6)))
    fig.add_vline(x=0.5, line_dash="dash", line_color="#5C7285")
    fig.add_hline(y=med_m, line_dash="dash", line_color="#5C7285")
    ymax, ymin = np.log10(max(d["M"].max(), med_m * 10)), np.log10(max(d["M"].min(), 0.5))
    for x, y, txt, col in [(0.78, ymax - 0.15, "🚨 Rescue", PRIORITY_COLORS["1 Rescue"]), (0.2, ymax - 0.15, "🛡️ Retain", PRIORITY_COLORS["2 Retain"]),
                           (0.78, ymin + 0.15, "📨 Low-cost campaign", PRIORITY_COLORS["3 Low-cost campaign"]),
                           (0.2, ymin + 0.15, "👀 Monitor", PRIORITY_COLORS["4 Monitor"])]:
        fig.add_annotation(x=x, y=y, text=f"<b>{txt}</b>", showarrow=False, font=dict(color=col, size=15), bgcolor="rgba(255,255,255,0.8)")
    fig.update_layout(xaxis_title="Churn probability", yaxis_title="Monetary M (£, log scale)", xaxis_range=[0, 1])
    show(style_fig(fig, 540, "🎯 Churn probability vs monetary value"), "risk_quad")
    insight_box(f"Lines: churn probability 0.5 and median spend {fmt_gbp(med_m)}. Top-right bubbles are valuable customers who are "
                "likely to leave — the 'Rescue' group.", P)

    c1, c2 = st.columns(2)
    with c1:
        pr = scores["priority"].value_counts().reindex(PRIORITY_ORDER).fillna(0)
        fig = go.Figure(go.Pie(labels=pr.index, values=pr.values, hole=0.55, sort=False,
                               marker=dict(colors=[PRIORITY_COLORS[p] for p in pr.index], line=dict(color="white", width=4))))
        fig.add_annotation(text=f"<b>{fmt_int(pr.sum())}</b><br>customers", showarrow=False, font=dict(size=16))
        show(style_fig(fig, 420, "🍩 Customers by priority"), "risk_donut")
    with c2:
        v = scores.groupby("segment")["value_at_risk"].sum().reindex(SEG_ORDER).dropna().reset_index()
        v["share"] = v["value_at_risk"] / v["value_at_risk"].sum() * 100
        fig = go.Figure(go.Bar(x=v["segment"], y=v["value_at_risk"], text=[f"{fmt_gbp(a, True)}<br>{s:.1f}%" for a, s in zip(v["value_at_risk"], v["share"])],
                               marker=dict(color=[SEG_COLORS[s] for s in v["segment"]], opacity=0.9), textposition="outside", cliponaxis=False))
        fig.update_layout(yaxis_title="Value at risk (£)", xaxis_title="")
        show(style_fig(fig, 420, "💷 Value at risk per segment", legend=False), "risk_var")

    # sorotan dari tabel integrasi (tidak terpengaruh filter)
    integ = load_data("integrated_segment_table.csv")
    if integ is not None:
        t = integ.set_index("segment")
        lines = []
        overall = (t["actual_churn_pct"] * t["customers"]).sum() / t["customers"].sum()
        if "Champions" in t.index:
            ch_churn = t.loc["Champions", "actual_churn_pct"]
            link = "even though only" if ch_churn < overall else "and"
            lines.append(f"👑 Champions hold <b>{fmt_pct(t.loc['Champions', 'value_at_risk_share_pct'])}</b> of all value at risk {link} "
                         f"<b>{fmt_pct(ch_churn)}</b> of them churned — they are worth protecting.")
        hi = t["actual_churn_pct"].idxmax()
        emo = ICONS[SEG_ICON.get(hi, "sparkles")][1]
        if t.loc[hi, "value_at_risk_share_pct"] < 25:
            lines.append(f"{emo} {hi} has the highest churn (<b>{fmt_pct(t.loc[hi, 'actual_churn_pct'])}</b>) but only "
                         f"<b>{fmt_pct(t.loc[hi, 'value_at_risk_share_pct'])}</b> of the value at risk, so cheap mass campaigns fit "
                         "better than personal offers.")
        else:
            lines.append(f"{emo} {hi} has the highest churn (<b>{fmt_pct(t.loc[hi, 'actual_churn_pct'])}</b>) and holds "
                         f"<b>{fmt_pct(t.loc[hi, 'value_at_risk_share_pct'])}</b> of the value at risk.")
        for l_ in lines:
            insight_box(l_, P, "✨")

    section("fire", "Top customers to rescue", "Sorted by value at risk", P)
    n = st.slider("Show top N", 10, 200, 25, 5, key="risk_topn")
    only_rescue = st.toggle("Only the '1 Rescue' group", value=True, key="risk_only_rescue")
    t = scores[scores["priority"] == "1 Rescue"] if only_rescue else scores
    t = t.sort_values("value_at_risk", ascending=False).head(n)
    cols = ["customer_id", "segment", "priority", "prob_churn", "value_at_risk", "M", "M90", "R", "F"]
    st.dataframe(t[[c for c in cols if c in t]], width="stretch", hide_index=True, key="risk_table",
                 column_config={
                     "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
                     "prob_churn": st.column_config.ProgressColumn("Churn probability", min_value=0.0, max_value=1.0, format="%.2f"),
                     "value_at_risk": st.column_config.NumberColumn("Value at risk", format="£%.2f"),
                     "M": st.column_config.NumberColumn("Monetary", format="£%.2f"),
                     "M90": st.column_config.NumberColumn("Spend last 90d", format="£%.2f"),
                     "R": st.column_config.NumberColumn("Recency (days)"), "F": st.column_config.NumberColumn("Frequency")})
    st.download_button("⬇️ Download CSV", t.to_csv(index=False).encode("utf-8"), "customers_to_rescue.csv", "text/csv",
                       key="risk_dl", on_click=lambda: st.toast("📥 Download started — go save those customers! 💪"))


# =====================================================================
# 11. HALAMAN 6 — MARKET BASKET ANALYSIS
# =====================================================================
def page_basket():
    P = "basket"
    hero(P, "Market Basket Analysis", "Products that love to be bought together 💕 — FP-Growth, globally and per segment.",
         chips=["🧺 2–100 items per basket", "🔗 max 3 items per rule", "✅ confidence ≥ 0.5, lift > 1.2"], icon_key="basket")
    rules = load_data("rules.csv")

    c = st.columns(3)
    explain = [("basket", "Support", "How often the products appear together in all baskets.", COLORS["green"]),
               ("check", "Confidence", "If a basket has A, how often it also has B.", COLORS["sky"]),
               ("rocket", "Lift", "How much more likely B is with A than by chance (> 1 = real affinity).", COLORS["pink"])]
    for i, (ik, t, d, col) in enumerate(explain):
        with c[i]:
            html(f"<div class='card' style='border-top:6px solid {col}'><div style='display:flex;gap:.7rem;align-items:center'>"
                 f"<div class='avatar' style='background:{hex_rgba(col, 0.2)}'>{icon(ik, 32)}</div>"
                 f"<div><h4 style='margin:0'>{t}</h4><div class='muted'>{d}</div></div></div></div>")

    st.write("")
    pc = st.columns(3)
    with pc[0]:
        photo_card("1601598851547-4302969d0614", "One basket", "Items that travel together", "basket", NAVY)
    with pc[1]:
        photo_card("1549465220-1a8b9238cd48", "Bundle it", "Pair favourites into gift sets", "gift", BRICK)
    with pc[2]:
        photo_card("1513201099705-a9746e1e201f", "Cross-sell", "Suggest the next item at checkout", "heart", LAVA)
    if rules is None:
        missing("rules.csv", "the rule explorer")
    else:
        section("magnifier", "Rule explorer", "Pick a segment and tune the thresholds", P)
        f1, f2, f3, f4, f5 = st.columns([1.2, 1, 1, 1, 1.3])
        segs = [s for s in ["Global"] + SEG_ORDER if s in set(rules["segment"])]
        seg = f1.selectbox("Segment", segs, key="mba_seg")
        r = rules[rules["segment"] == seg]
        min_sup = f2.slider("Min support", float(r["support"].min()) if len(r) else 0.0,
                            float(r["support"].max()) if len(r) else 1.0, float(r["support"].min()) if len(r) else 0.0,
                            0.001, format="%.3f", key="mba_sup")
        min_conf = f3.slider("Min confidence", 0.5, 1.0, 0.5, 0.01, key="mba_conf")
        min_lift = f4.slider("Min lift", 1.0, float(max(r["lift"].max(), 1.5)) if len(r) else 2.0, 1.2, 0.1, key="mba_lift")
        types = f5.multiselect("Rule type", ["Inter-family", "Intra-family"], default=["Inter-family", "Intra-family"], key="mba_types")
        rf = r[(r["support"] >= min_sup) & (r["confidence"] >= min_conf) & (r["lift"] >= min_lift) & r["rule_type"].isin(types)].copy()
        st.caption(f"🧺 {fmt_int(len(rf))} of {fmt_int(len(r))} rules match.")
        if rf.empty:
            st.warning("No rules match these thresholds 🙈 — try lowering them.")
        else:
            rf["rule"] = rf["if_buy"].str.title() + " → " + rf["then_buy"].str.title()
            c1, c2 = st.columns([1, 1.15])
            with c1:
                fig = px.scatter(rf, x="support", y="confidence", size="lift", color="lift", symbol="rule_type", size_max=26,
                                 color_continuous_scale=["#DCEAF3", "#003049", "#1D4E6B", "#003049"],
                                 hover_data={"rule": True, "lift": ":.2f", "support": ":.4f", "confidence": ":.2f", "rule_type": False})
                fig.update_traces(marker=dict(line=dict(color="white", width=1), opacity=0.85))
                fig.update_layout(xaxis_title="Support", yaxis_title="Confidence", legend_title_text="")
                show(style_fig(fig, 460, f"✨ Rules map — {seg}"), "mba_scatter")
            with c2:
                topn = st.slider("Top-N by lift", 5, 25, 10, key="mba_topn")
                tb = rf.sort_values("lift", ascending=False).head(topn).sort_values("lift")
                fig = go.Figure(go.Bar(x=tb["lift"], y=tb["rule"], orientation="h", text=tb["lift"].round(1),
                                       marker=dict(color=[COLORS["green"] if t_ == "Inter-family" else COLORS["mint"] for t_ in tb["rule_type"]],
                                                   opacity=0.9), textposition="outside", cliponaxis=False,
                                       hovertemplate="%{y}<br>lift %{x:.2f}<extra></extra>"))
                fig.update_layout(xaxis_title="Lift", yaxis_title="", yaxis=dict(tickfont=dict(size=10)))
                show(style_fig(fig, 460 + max(0, topn - 12) * 14, f"🏅 Top {topn} rules by lift", legend=False), "mba_top")
            top = rf.sort_values("lift", ascending=False).iloc[0]
            insight_box(f"Strongest rule in <b>{seg}</b>: <b>{top['rule']}</b> — lift {top['lift']:.1f}, confidence {top['confidence'] * 100:.0f}%. "
                        "Dark blue bars are cross-selling (inter-family), light blue bars are just colour variants.", P)
            with st.expander("📋 Rule table"):
                show_cols = ["if_buy", "then_buy", "rule_type", "support", "confidence", "lift", "leverage", "conviction"]
                st.dataframe(rf[show_cols].sort_values("lift", ascending=False), width="stretch", hide_index=True, key="mba_table",
                             column_config={"support": st.column_config.NumberColumn(format="%.4f"),
                                            "confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                                            "lift": st.column_config.NumberColumn(format="%.2f")})
                st.download_button("⬇️ Download rules", rf[show_cols].to_csv(index=False).encode("utf-8"), f"rules_{seg}.csv",
                                   "text/csv", key="mba_dl", on_click=lambda: st.toast("🧺 Rules downloaded!"))

    section("puzzle", "Rule types & overlap", "Cross-selling vs colour variants, and how similar segments are", P)
    rs = load_data("rules_summary.csv")
    jac = load_data("segment_jaccard.csv")
    c1, c2 = st.columns(2)
    with c1:
        if rs is not None:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=rs["segment"], y=rs["inter_family"], name="Inter-family (cross-selling)",
                                 marker=dict(color=COLORS["green"], opacity=0.9), text=rs["inter_family"], textposition="inside"))
            fig.add_trace(go.Bar(x=rs["segment"], y=rs["intra_family"], name="Intra-family (colour variant)",
                                 marker=dict(color=COLORS["mint"], opacity=0.9), text=rs["intra_family"], textposition="inside"))
            fig.update_layout(barmode="stack", yaxis_title="Rules", xaxis_title="")
            show(style_fig(fig, 420, "🧩 Inter vs intra-family rules"), "mba_types_bar")
            share = rs["inter_family"].sum() / max(rs["total_rules"].sum(), 1) * 100
            insight_box(f"<b>{share:.0f}%</b> of all rules are real cross-selling pairs, not just colour variants.", P)
        else:
            missing("rules_summary.csv")
    with c2:
        if jac is not None:
            mtx = jac.pivot(index="segment_a", columns="segment_b", values="jaccard")
            order = [s for s in SEG_ORDER if s in mtx.index]
            mtx = mtx.loc[order, order]
            fig = go.Figure(go.Heatmap(z=mtx.values, x=order, y=order, text=np.round(mtx.values, 2), texttemplate="%{text}",
                                       colorscale=[[0, "#EEF5FA"], [0.5, "#A9CCE3"], [1, "#003049"]], zmin=0, zmax=1, textfont=dict(size=14)))
            fig.update_yaxes(autorange="reversed")
            show(style_fig(fig, 420, "🔗 Rule overlap between segments (Jaccard)", legend=False), "mba_jac")
            off = mtx.where(~np.eye(len(mtx), dtype=bool)).stack()
            if len(off):
                a, b = off.idxmax()
                lead = ("Overlap is low, so each segment buys differently" if off.mean() < 0.3
                        else "Segments share many of the same rules")
                insight_box(f"{lead} (average Jaccard {off.mean():.2f}); the most similar pair is {a} & {b} ({off.max():.2f}).", P)
        else:
            missing("segment_jaccard.csv")

    section("hourglass", "Do the rules hold over time?", "Confidence before vs after the cutoff", P)
    tv = load_data("rules_temporal_validation.csv")
    if tv is not None:
        fig = px.bar(tv, x="segment", y="confidence", color="period", barmode="group", text=tv["confidence"].round(3),
                     color_discrete_map={"Before cutoff": COLORS["green"], "After cutoff": COLORS["pink"]},
                     hover_data={"rules_tested": True})
        fig.update_traces(marker_opacity=0.88, textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis_range=[0, 1], yaxis_title="Average confidence", xaxis_title="", legend_title_text="")
        show(style_fig(fig, 400, "⏳ Temporal validation"), "mba_temporal")
        piv = tv.pivot(index="segment", columns="period", values="confidence").dropna()
        if {"Before cutoff", "After cutoff"} <= set(piv.columns) and len(piv):
            diff = piv["Before cutoff"] - piv["After cutoff"]
            if diff.max() > 0:
                insight_box(f"Confidence drops by at most <b>{diff.max():.3f}</b> after the cutoff ({diff.idxmax()}) — "
                            "the rules stay useful for planning bundles.", P)
            else:
                insight_box("Confidence does not drop after the cutoff — the rules hold up well over time.", P)
    else:
        missing("rules_temporal_validation.csv")

    section("gift", "Signature product pair per segment", "Ready-to-use bundling ideas 🎁", P)
    sig = load_data("signature_pairs.csv")
    if sig is not None:
        cols = st.columns(len(sig))
        for i, (_, r) in enumerate(sig.iterrows()):
            s = r["segment"]
            col = SEG_COLORS.get(s, COLORS["purple"])
            badge = segment_badge(s) if s in SEG_COLORS else f"<span class='pill' style='background:{COLORS['purple']}'>🌍 Global</span>"
            lift = "–" if pd.isna(r["lift"]) else f"{r['lift']:.1f}"
            with cols[i]:
                html(f"""<div class='rule-card' style='--seg:{col}'>
                    <div style='display:flex;justify-content:space-between;align-items:center'>{badge}{icon('gift', 30)}</div>
                    <div class='prod' style='margin-top:.6rem'>🛒 {str(r['if_buy']).title()}</div>
                    <div class='arrow-down'>⬇</div>
                    <div class='prod'>🎁 {str(r['then_buy']).title()}</div>
                    <div style='margin:.6rem 0 .3rem 0'><span class='badge' style='background:{col};font-size:.8rem'>lift {lift}</span></div>
                    <div class='muted'>💡 {r['suggested_action']}</div></div>""")
    else:
        missing("signature_pairs.csv")


# =====================================================================
# 12. HALAMAN 7 — INTEGRATED INSIGHTS & RECOMMENDATIONS
# =====================================================================
PLAYBOOK = {
    "Champions": {"goal": "Keep our VIPs happy and spending", "tactics": ["VIP loyalty tier & early access", "Premium bundles from signature pairs",
                  "Personal thank-you notes"], "kpi": "Retention rate, revenue per Champion"},
    "Potential Loyalist": {"goal": "Turn occasional buyers into regulars", "tactics": ["Cross-sell the next item at checkout",
                           "Second-purchase discount", "Targeted promo for those with high churn probability"], "kpi": "Purchase frequency, conversion to Champions"},
    "At-Risk": {"goal": "Win them back before they go silent", "tactics": ["Win-back email with a bundle they like", "Time-limited voucher",
                "Feedback survey"], "kpi": "Reactivation rate within 60 days"},
    "Lost": {"goal": "Wake them gently at low cost", "tactics": ["Automated mass email / newsletter", "Seasonal gift reminders",
             "No expensive personal offers"], "kpi": "Cost per reactivated customer"},
}


def page_insights():
    P = "insights"
    hero(P, "Integrated Insights & Recommendations", "RFM → Churn → Market Basket: one table, one action plan 🧭",
         chips=["📋 Integration table", "📘 Action playbook", "🎓 About"], icon_key="compass")
    integ = load_data("integrated_segment_table.csv")

    section("link", "Integration table", "Segment profile + churn + value at risk + signature pair", P)
    if integ is not None:
        t = seg_sorted(integ)
        show_cols = ["segment", "customers", "customer_share_pct", "revenue_share_pct", "R", "F", "M", "actual_churn_pct",
                     "avg_churn_prob_pct", "value_at_risk", "value_at_risk_share_pct", "customers_to_rescue", "action_priority"]
        tt = t[[c for c in show_cols if c in t]].reset_index(drop=True)

        def seg_color(v):
            return f"background-color:{hex_rgba(SEG_COLORS.get(v, '#FFFFFF'), 0.25)};font-weight:700"

        def heat(col, base):
            mx, mn = tt[col].max(), tt[col].min()
            def f(v):
                a = 0.12 + 0.55 * ((v - mn) / (mx - mn) if mx > mn else 0)
                return f"background-color:{hex_rgba(base, round(a, 2))}"
            return f
        sty = tt.style
        mapper = getattr(sty, "map", None) or getattr(sty, "applymap")
        sty = mapper(heat("actual_churn_pct", COLORS["red"]), subset=["actual_churn_pct"])
        mapper = getattr(sty, "map", None) or getattr(sty, "applymap")
        sty = mapper(heat("revenue_share_pct", COLORS["gold"]), subset=["revenue_share_pct"])
        mapper = getattr(sty, "map", None) or getattr(sty, "applymap")
        sty = mapper(heat("value_at_risk", NAVY), subset=["value_at_risk"])
        sty = sty.format({"customers": "{:,.0f}", "customer_share_pct": "{:.1f}%", "revenue_share_pct": "{:.1f}%", "R": "{:.0f}",
                          "F": "{:.0f}", "M": "£{:,.0f}", "actual_churn_pct": "{:.1f}%", "avg_churn_prob_pct": "{:.1f}%",
                          "value_at_risk": "£{:,.0f}", "value_at_risk_share_pct": "{:.1f}%", "customers_to_rescue": "{:,.0f}"})
        mapper = getattr(sty, "map", None) or getattr(sty, "applymap")
        sty = mapper(seg_color, subset=["segment"])
        nice = {"segment": "Segment", "customers": "Customers", "customer_share_pct": "% customers", "revenue_share_pct": "% revenue",
                "R": "R (median)", "F": "F (median)", "M": "M (median)", "actual_churn_pct": "Actual churn",
                "avg_churn_prob_pct": "Avg P(churn)", "value_at_risk": "Value at risk", "value_at_risk_share_pct": "% value at risk",
                "customers_to_rescue": "To rescue", "action_priority": "Priority"}
        st.dataframe(sty, width="stretch", hide_index=True, key="ins_table",
                     column_config={k: st.column_config.Column(v) for k, v in nice.items()})
        st.download_button("⬇️ Download integration table", integ.to_csv(index=False).encode("utf-8"), "integrated_segment_table.csv",
                           "text/csv", key="ins_dl", on_click=lambda: st.toast("📋 Table downloaded!"))
        insight_box("Red = churn, caramel = revenue, blue = value at risk. Darker cells are higher values.", P, "📌")
    else:
        missing("integrated_segment_table.csv")

    section("books", "Action playbook", "One clear plan per segment, ordered by priority", P)
    order = list(seg_sorted(integ).sort_values("action_priority")["segment"]) if integ is not None else SEG_ORDER
    cols = st.columns(4)
    for i, s in enumerate(order):
        pb = PLAYBOOK[s]
        col = SEG_COLORS[s]
        row = integ.set_index("segment").loc[s] if integ is not None else None
        prio = f"Priority #{int(row['action_priority'])}" if row is not None else ""
        pair = row["signature_pair"] if row is not None else ""
        tactics = "".join(f"<li>{x}</li>" for x in pb["tactics"])
        with cols[i]:
            html(f"""<div class='seg-card' style='--seg:{col};--soft:{hex_rgba(col, 0.14)};text-align:left'>
                <div style='display:flex;justify-content:space-between;align-items:center'>{segment_badge(s)}
                    <span class='muted' style='white-space:nowrap'><b>{prio}</b></span></div>
                <div style='text-align:center;margin:.6rem 0'>{icon(SEG_ICON[s], 46)}</div>
                <div><b>🎯 Goal:</b> {pb['goal']}</div>
                <div style='margin-top:.4rem'><b>🛠️ Tactics:</b><ul style='margin:.2rem 0 .2rem 1rem;padding:0;font-size:.86rem'>{tactics}</ul></div>
                <div class='strategy'><b>📏 KPI:</b> {pb['kpi']}</div>
                <div class='muted' style='margin-top:.5rem'>🎁 {pair}</div></div>""")

    section("magnifier", "Answers to the five research questions", "", P)
    for i, (q, a) in enumerate(research_answers()):
        html(f"""<div class='card' style='margin-bottom:.6rem;display:flex;gap:.9rem;align-items:center'>
            <div class='avatar' style='background:linear-gradient(135deg,{hex_rgba(PALETTE[i], 0.2)},{hex_rgba(PALETTE[i], 0.4)});
                 font-weight:800;color:{PALETTE[i]};font-size:1.3rem'>Q{i + 1}</div>
            <div><b>{q}</b><div class='muted' style='font-size:.92rem;color:#003049'>{a}</div></div></div>""")

    section("shield", "Limitations & next steps", "", P)
    kpi = load_kpi()
    c1, c2 = st.columns(2)
    with c1:
        html(f"""<div class='card'><h4>⚠️ Limitations</h4><ul style='font-size:.92rem;line-height:1.6'>
            <li><i class='fa-solid fa-earth-europe' style='color:#C1121F'></i> Mostly UK customers — results may not transfer to other markets.</li>
            <li><i class='fa-regular fa-calendar' style='color:#C1121F'></i> Churn is defined by a fixed {kpi.get('churn_window_months', 6)}-month window after {kpi.get('churn_cutoff', '2011-06-09')};
                a different window changes the churn rate.</li>
            <li><i class='fa-solid fa-hourglass-half' style='color:#C1121F'></i> {kpi.get('date_max', 'December 2011')[:7]} is a partial month (data ends on {kpi.get('date_max', '2011-12-09')}).</li>
            <li><i class='fa-solid fa-user-slash' style='color:#C1121F'></i> Rows without Customer ID were removed, so guest purchases are not analysed.</li>
            <li><i class='fa-solid fa-flask' style='color:#C1121F'></i> Rules are associations, not causal effects — test bundles with A/B experiments.</li></ul></div>""")
    with c2:
        html("""<div class='card'><h4>🚀 Next steps</h4><ul style='font-size:.92rem;line-height:1.6'>
            <li><i class='fa-solid fa-rotate' style='color:#1D4E6B'></i> Re-score customers every month and track segment migration.</li>
            <li><i class='fa-solid fa-vial' style='color:#1D4E6B'></i> Run A/B tests for the signature-pair bundles.</li>
            <li><i class='fa-solid fa-sack-dollar' style='color:#1D4E6B'></i> Add customer lifetime value (CLV) to rank rescue actions by profit.</li>
            <li><i class='fa-solid fa-heart-pulse' style='color:#1D4E6B'></i> Try survival models (time-to-churn) instead of a fixed window.</li>
            <li><i class='fa-solid fa-database' style='color:#1D4E6B'></i> Connect the dashboard to a live database.</li></ul></div>""")

    section("books", "About this project", "", P)
    c1, c2 = st.columns([2, 1])
    with c1:
        html(f"""<div class='card'><b>Dataset:</b> UCI Online Retail II — UK online gift & homeware shop,
            {kpi.get('date_min', '2009-12-01')} to {kpi.get('date_max', '2011-12-09')}, GBP.<br>
            <b>Methods:</b> data cleaning, RFM + K-Means (vs Hierarchical Ward & GMM), churn prediction (Logistic Regression,
            Random Forest, Gradient Boosting with RFECV and RandomizedSearchCV), FP-Growth market basket analysis with temporal validation.<br>
            <b>Tools:</b> Python, pandas, scikit-learn, mlxtend, SHAP, Plotly, Streamlit.<br>
            <b>Team:</b> Danty Nuniez Zathalini (5003241008) · Hazel Raihan Gamisyah (5003241009) · Dita Amelia Risti (500324101011)</div>""")
    with c2:
        photo_card("1472851294608-062f824d29cc", "Open for insights", "From data to better shopping", "rocket", NAVY)


# =====================================================================
# 13. ROUTER
# =====================================================================
def main():
    inject_css()
    if "welcomed" not in st.session_state:
        st.session_state["welcomed"] = True
        st.toast("👋 Welcome! Use the sidebar to explore the dashboard.")
    if not (DATA_DIR / "kpi_summary.csv").exists():
        st.warning("📂 Data files (e.g. `kpi_summary.csv`) were not found in `dashboard_data/` or next to app.py. Run the Stage A notebook and unzip "
                   "`dashboard_package.zip` here. Pages will show friendly placeholders until then.")
    page = sidebar()
    router = {"home": page_home, "data": page_data, "segments": page_segments, "churn": page_churn,
              "risk": page_risk, "basket": page_basket, "insights": page_insights}
    try:
        router[page]()
    except Exception as e:  # jaring pengaman terakhir: halaman tidak boleh crash total
        st.error(f"😵 Something went wrong on this page: {type(e).__name__}: {e}")
        st.caption("Check that the CSV files come from the latest run of the Stage A notebook.")
    html(f"<div style='text-align:center;margin-top:2.5rem' class='muted'>Made with ❤️ by the DMV team · "
         f"Customer Intelligence Dashboard</div>")


main()
