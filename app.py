"""
Jalankan dari folder utama proyek dengan:
    streamlit run "Skrip/app.py"
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def find_file(*options: Path) -> Path:
    """Cari file di struktur proyek asli, atau di folder yang sama dengan app.py (repo datar)."""
    for option in options:
        if option.exists():
            return option
    return options[0]


CLEAN_FILE = find_file(ROOT / "Data Bersih" / "StudentsPerformance_Bersih.csv", HERE / "Data Bersih" / "StudentsPerformance_Bersih.csv", HERE / "StudentsPerformance_Bersih.csv")
RAW_FILE = find_file(ROOT / "Data Mentah" / "StudentsPerformance.csv", HERE / "Data Mentah" / "StudentsPerformance.csv", HERE / "StudentsPerformance.csv")
PANEL_FILE = find_file(ROOT / "Grafik" / "Panel_Ringkasan.png", HERE / "Grafik" / "Panel_Ringkasan.png", HERE / "Panel_Ringkasan.png")

REQUIRED_COLUMNS = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
    "math score",
    "reading score",
    "writing score",
]
SCORE_COLUMNS = ["math score", "reading score", "writing score"]
SUBJECTS = {"math score": "Matematika", "reading score": "Membaca", "writing score": "Menulis"}
EDU, PREP, GENDER = "parental level of education", "test preparation course", "gender"
EDUCATION_ORDER = [
    "some high school",
    "high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]

# Nama tampilan saja, sama dengan label pada grafik final. Nilai asli di data tidak diubah.
DIMS = {
    GENDER: {
        "label": "Gender",
        "order": ["female", "male"],
        "names": {"female": "Perempuan", "male": "Laki-laki"},
    },
    "race/ethnicity": {
        "label": "Kelompok etnis",
        "order": [f"group {c}" for c in "ABCDE"],
        "names": {f"group {c}": f"Grup {c}" for c in "ABCDE"},
    },
    EDU: {
        "label": "Pendidikan orang tua",
        "order": EDUCATION_ORDER,
        "names": {
            "some high school": "Some high school",
            "high school": "High school",
            "some college": "Some college",
            "associate's degree": "Associate's degree",
            "bachelor's degree": "Bachelor's degree",
            "master's degree": "Master's degree",
        },
    },
    "lunch": {
        "label": "Makan siang",
        "order": ["standard", "free/reduced"],
        "names": {"standard": "Standar", "free/reduced": "Gratis/subsidi"},
    },
    PREP: {
        "label": "Kursus persiapan",
        "order": ["none", "completed"],
        "names": {"none": "Tidak mengikuti (none)", "completed": "Selesai (completed)"},
    },
}
# Label sumbu X grafik 1, dengan pemenggalan baris seperti pada grafik final.
EDU_TICKS = {
    "some high school": "Some high<br>school",
    "high school": "High school",
    "some college": "Some college",
    "associate's degree": "Associate's<br>degree",
    "bachelor's degree": "Bachelor's<br>degree",
    "master's degree": "Master's<br>degree",
}

# Warna seri grafik: keluarga warna yang sama dengan grafik final (biru, oranye, hijau),
# disetel untuk latar gelap dan sudah diuji (pita kecerahan, buta warna, kontras).
BLUE, ORANGE, GREEN = "#4a8fd9", "#d28e05", "#0aa37a"
ACCENT = "#3ee0c1"  # aksen antarmuka (navigasi aktif, label kecil); bukan warna seri grafik
INK, MUTED, FAINT = "#e9f1ec", "#9fb3a8", "#7a9087"
BG, SURFACE, RAISED, LINE = "#07090b", "#0e1316", "#151b1f", "rgba(255, 255, 255, 0.08)"
HOT = "#12302f"
GRID = "rgba(150, 185, 168, 0.14)"
DIM_DOT = "rgba(150, 185, 168, 0.16)"

st.set_page_config(
    page_title="Students Performance | Dashboard",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="auto",
)


def _streamlit_version() -> tuple[int, int]:
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except Exception:  # pragma: no cover - versi tidak terbaca
        return (1, 40)


# Streamlit baru memakai width="stretch"; versi lama memakai use_container_width.
WIDE: dict = {"width": "stretch"} if _streamlit_version() >= (1, 50) else {"use_container_width": True}
PLOT_CONFIG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3}}


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Membaca dataset...")
def load_data() -> tuple[pd.DataFrame, str]:
    """Baca data bersih. Jika belum ada, gunakan CSV mentah sebagai fallback."""
    source = CLEAN_FILE if CLEAN_FILE.exists() else RAW_FILE
    if not source.exists():
        raise FileNotFoundError(
            "File CSV tidak ditemukan. Letakkan StudentsPerformance.csv di folder "
            "Data Mentah, lalu jalankan skrip 01_bersihkan_data.py."
        )

    frame = pd.read_csv(source, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(missing))

    frame = frame[REQUIRED_COLUMNS].copy()
    for column in SCORE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in REQUIRED_COLUMNS[:5]:
        frame[column] = frame[column].astype("string").str.strip()
    frame = frame.dropna(subset=SCORE_COLUMNS + REQUIRED_COLUMNS[:5]).reset_index(drop=True)
    frame.insert(0, "no", np.arange(1, len(frame) + 1))
    return frame, "Data bersih" if source == CLEAN_FILE else "Data mentah (fallback)"


def fmt_number(value: float, decimals: int = 1) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_int(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def ci_mean(values: Iterable[float], confidence: float = 0.95) -> tuple[float, float, float, int]:
    series = pd.Series(values).dropna().astype(float)
    n = int(series.size)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(series.mean())
    if n < 2:
        return mean, np.nan, np.nan, n
    margin = float(stats.sem(series)) * float(stats.t.ppf((1 + confidence) / 2, df=n - 1))
    return mean, mean - margin, mean + margin, n


def name_of(column: str, value: str) -> str:
    return DIMS[column]["names"].get(value, str(value))


def ordered(column: str, frame: pd.DataFrame) -> list[str]:
    present = set(frame[column].dropna().unique())
    base = [value for value in DIMS[column]["order"] if value in present]
    return base + sorted(present - set(base))


def percentile(series: pd.Series, value: float) -> int:
    return int(round(100 * ((series < value).mean() + 0.5 * (series == value).mean())))


def rgba(hex_color: str, alpha: float) -> str:
    value = int(hex_color.lstrip("#"), 16)
    return f"rgba({value >> 16 & 255},{value >> 8 & 255},{value & 255},{alpha})"


# ------------------------------------------------------------------ status filter
# Filter disimpan di kunci biasa (F_...) supaya bisa diubah dari klik grafik. Widget menu Filter
# memakai kunci yang berganti versi (ver), sehingga selalu tampil sesuai status terbaru.
def _filter_key(column: str) -> str:
    return f"F_{column}"


def init_state() -> None:
    st.session_state.setdefault("ver", 0)
    for column in DIMS:
        st.session_state.setdefault(_filter_key(column), [])


def sync_filter(column: str) -> None:
    st.session_state[_filter_key(column)] = list(st.session_state[f"w_{column}_{st.session_state['ver']}"])


def reset_filters() -> None:
    for column in DIMS:
        st.session_state[_filter_key(column)] = []
    st.session_state["ver"] += 1


def apply_preset(column: str, values: list[str]) -> None:
    reset_filters()
    st.session_state[_filter_key(column)] = list(values)


def toggle_filter(column: str, value: str) -> None:
    current = list(st.session_state[_filter_key(column)])
    current.remove(value) if value in current else current.append(value)
    st.session_state[_filter_key(column)] = current
    st.session_state["ver"] += 1


def chosen_of(column: str) -> list[str]:
    return list(st.session_state.get(_filter_key(column), []))


def mask_for(frame: pd.DataFrame, skip: str | None = None) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for column in DIMS:
        chosen = chosen_of(column)
        if chosen and column != skip:
            mask &= frame[column].isin(chosen)
    return mask


# ------------------------------------------------------------------ tampilan
def inject_css() -> None:
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
:root {{ color-scheme: dark; }}
.stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp textarea {{ font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif; }}
.stApp {{
  background: {BG};
  background-image: radial-gradient(1100px 520px at 88% -140px, rgba(62,224,193,.11), transparent 70%),
                    radial-gradient(800px 560px at -8% 38%, rgba(62,224,193,.05), transparent 70%);
  color: {INK};
}}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 3.2rem; max-width: 1280px; }}
h1, h2, h3, h4 {{ font-family: 'Plus Jakarta Sans', sans-serif !important; letter-spacing: -.01em; }}

/* Sidebar: panel melayang dengan menu bergaya navigasi aplikasi */
[data-testid="stSidebar"] {{ background: transparent; border: 0; }}
[data-testid="stSidebar"] > div:first-child {{ background: linear-gradient(180deg, #10171a, #0b1012); border: 1px solid {LINE}; border-radius: 22px; margin: 14px 0 14px 14px; box-shadow: 0 20px 60px rgba(0,0,0,.45); }}
.brand {{ display: flex; align-items: center; gap: 10px; font-size: 18px; font-weight: 600; margin: 2px 0 6px; }}
.brand svg {{ width: 30px; height: 30px; stroke: {ACCENT}; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }}
.navlabel {{ display: flex; justify-content: space-between; font-size: 11.5px; font-weight: 500; letter-spacing: .14em; color: {FAINT}; margin: 22px 0 6px; padding: 0 4px; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ width: 100%; padding: 10px 14px; border-radius: 12px; color: {MUTED}; border: 1px solid transparent; margin: 0; }}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: 14.5px; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,.04); color: {INK}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: linear-gradient(90deg, rgba(62,224,193,.20), rgba(62,224,193,.04)); border-color: rgba(62,224,193,.28); color: {INK}; box-shadow: 0 0 24px rgba(62,224,193,.10); }}
.upg {{ background: linear-gradient(140deg, rgba(62,224,193,.16), rgba(62,224,193,.03)); border: 1px solid rgba(62,224,193,.25); border-radius: 16px; padding: 14px 16px; margin-top: 26px; }}
.upg b {{ font-size: 15px; }}
.upg div {{ color: {MUTED}; font-size: 12.5px; margin-top: 4px; }}

/* Bilah atas berisi pil */
[data-testid="stHorizontalBlock"]:has(.tb-anchor) {{ border-bottom: 1px solid {LINE}; padding-bottom: 18px; margin-bottom: 22px; align-items: center; }}
.pill {{ display: flex; align-items: center; justify-content: center; gap: 9px; box-sizing: border-box; height: 44px; margin: 0; border: 1px solid {LINE}; background: rgba(255,255,255,.03); border-radius: 999px; padding: 0 18px; color: {MUTED}; font-size: 14px; line-height: 1; white-space: nowrap; }}
.pill .dot {{ width: 8px; height: 8px; border-radius: 50%; background: {ACCENT}; box-shadow: 0 0 10px {ACCENT}; }}
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] > div > button {{ background: rgba(255,255,255,.03); color: {INK}; border: 1px solid {LINE}; border-radius: 999px; height: 44px; min-height: 44px; box-sizing: border-box; padding: 0 16px; font-size: 14px; font-weight: 500; line-height: 1; }}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPopover"] > div > button:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
[data-testid="stPopover"] > div > button:focus, [data-testid="stPopover"] > div > button:active, [data-testid="stPopover"] > div > button[aria-expanded="true"] {{ color: {INK} !important; border-color: {ACCENT}; box-shadow: none !important; }}
[data-testid="stPopover"] > div > button p {{ color: inherit !important; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
[data-baseweb="select"] > div {{ background: rgba(255,255,255,.03); border: 1px solid {LINE}; border-radius: 999px; height: 44px; min-height: 44px; box-sizing: border-box; padding-left: 8px; font-size: 14px; }}
[data-baseweb="select"] span {{ color: {INK}; }}
[data-baseweb="input"], [data-baseweb="base-input"] {{ background: rgba(255,255,255,.03) !important; border-radius: 999px !important; }}
[data-testid="stTextInput"] > div > div {{ border: 1px solid {LINE}; border-radius: 999px; height: 44px; box-sizing: border-box; }}
[data-testid="stTextInput"] input {{ padding-left: 18px; font-size: 14px; height: 100%; }}
[data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-testid="stWidgetLabel"] {{ display: none; }}
[data-testid="stHorizontalBlock"]:has(.tb-anchor) .stMarkdown p {{ margin: 0; }}

/* Bilah atas: semua kotak persis 44 px, rata atas, teks rata kiri dengan ukuran huruf sama */
[data-testid="stHorizontalBlock"]:has(.tb-anchor) {{ align-items: flex-start !important; gap: 12px;}} 
[data-testid="stHorizontalBlock"]:has(.tb-anchor) .pill, [data-testid="stHorizontalBlock"]:has(.tb-anchor) button, [data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-baseweb="select"] > div, [data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-baseweb="input"] {{
  box-sizing: border-box !important; height: 44px !important; min-height: 44px !important; margin: 0 !important;
  border: 1px solid {LINE} !important; border-radius: 999px !important; background: rgba(255,255,255,.03) !important;
  padding: 0 18px !important; font-size: 14px !important; line-height: 20px !important; color: {INK};
}}
[data-testid="stHorizontalBlock"]:has(.tb-anchor) .pill {{ display: flex; align-items: center; justify-content: flex-start; gap: 9px; width: 100%; color: {MUTED}; font-weight: 500;}} 
[data-testid="stHorizontalBlock"]:has(.tb-anchor) button {{ display: flex; align-items: center; justify-content: space-between; width: 100%; font-weight: 500 !important;}} 
[data-testid="stHorizontalBlock"]:has(.tb-anchor) button p, [data-testid="stHorizontalBlock"]:has(.tb-anchor) .stMarkdown p {{ margin: 0 !important; font-size: 14px !important; line-height: 20px !important;}} 
[data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-baseweb="select"] > div {{ display: flex; align-items: center;}} 
[data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-baseweb="select"] div, [data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-baseweb="select"] span {{ font-size: 14px !important; font-weight: 500;}} 
[data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-baseweb="base-input"] {{ background: transparent !important; border: 0 !important; height: 100% !important; padding: 0 !important;}} 
[data-testid="stHorizontalBlock"]:has(.tb-anchor) input {{ height: 100% !important; padding: 0 !important; font-size: 14px !important; background: transparent !important;}} 
[data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-testid="stTextInput"] > div > div {{ border: 0 !important; height: auto !important;}} 
.tb-anchor {{ display: none; }}
.block-container {{ container-type: inline-size; container-name: main; }}
@media (max-width: 1000px) {{ .block-container {{ padding-left: 1.2rem; padding-right: 1.2rem; }} }}
@media (max-width: 640px) {{ .block-container {{ padding: 3.2rem .8rem 2rem; }} }}
[data-testid="stSelectbox"] label p, [data-testid="stMultiSelect"] label p {{ color: {FAINT}; font-size: 12.5px; }}
span[data-baseweb="tag"] {{ background: {HOT}; color: {INK}; }}
.stDownloadButton {{ display: flex; }}
[data-testid="stExpander"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 16px; }}

/* Judul halaman dan teks */
.ptitle {{ font-size: 26px; font-weight: 600; letter-spacing: -.02em; margin: 4px 0 2px; }}
.psub {{ color: {FAINT}; font-size: 14px; margin-bottom: 16px; max-width: 78ch; }}
.section-title {{ font-size: 20px; font-weight: 600; margin: 28px 0 2px; letter-spacing: -.01em; }}
.section-desc {{ color: {FAINT}; font-size: 13.5px; margin-bottom: 12px; max-width: 78ch; }}
.summary {{ color: {MUTED}; font-size: 15px; margin: 0 0 16px; }}
.summary b {{ color: {INK}; }}
.note {{ color: {FAINT}; font-size: 12.5px; }}
.chead {{ font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: {ACCENT}; margin: 26px 0 6px; }}
.ct {{ font-size: 15px; font-weight: 600; color: {INK}; }}
.cs {{ font-size: 12px; color: {FAINT}; margin-bottom: 8px; }}
[data-testid="stPlotlyChart"] {{ background: linear-gradient(165deg, #121a1d, #0c1114); border: 1px solid {LINE}; border-radius: 20px; padding: 10px 8px 4px; box-shadow: 0 12px 40px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.04); }}

/* Kartu */
.stat {{ background: linear-gradient(165deg, #131b1f, #0d1316); border: 1px solid {LINE}; border-radius: 20px; padding: 20px 22px; min-height: 160px; display: flex; flex-direction: column; gap: 6px; box-shadow: 0 12px 40px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.04); }}
.stat.hot {{ background: radial-gradient(240px 140px at 90% 0, rgba(62,224,193,.20), transparent 70%), linear-gradient(165deg, #12302f, #0c1a1b); border-color: rgba(62,224,193,.28); }}
.stat .top {{ display: flex; justify-content: space-between; align-items: center; color: {MUTED}; font-size: 14px; }}
.stat .ico {{ width: 32px; height: 32px; border-radius: 10px; background: rgba(255,255,255,.05); display: grid; place-items: center; }}
.stat .ico svg {{ width: 17px; height: 17px; stroke: {MUTED}; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }}
.stat.hot .ico svg {{ stroke: {ACCENT}; }}
.stat .vrow {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 10px; margin-top: 14px; }}
.stat .val {{ font-size: 38px; font-weight: 600; line-height: 1.05; letter-spacing: -.02em; font-variant-numeric: tabular-nums; }}
.stat .val small {{ font-size: 14px; font-weight: 400; color: {MUTED}; margin-left: 6px; letter-spacing: 0; }}
.stat .chip {{ font-size: 12px; color: {MUTED}; border: 1px solid {LINE}; border-radius: 999px; padding: 3px 10px; white-space: nowrap; }}
.stat .nt {{ color: {FAINT}; font-size: 12.5px; margin-top: auto; }}
.kpi {{ background: linear-gradient(165deg, #131b1f, #0d1316); border: 1px solid {LINE}; border-radius: 16px; padding: 14px 18px; height: 100%; }}
.kpi .k {{ color: {FAINT}; font-size: 12.5px; }}
.kpi .v {{ font-size: 26px; font-weight: 600; line-height: 1.15; margin: 4px 0 2px; font-variant-numeric: tabular-nums; }}
.kpi .d {{ font-size: 12px; color: {MUTED}; }}
.hl {{ background: linear-gradient(165deg, #131b1f, #0d1316); border: 1px solid {LINE}; border-radius: 20px; padding: 18px 20px; margin-bottom: 8px; }}
.hl h4 {{ margin: 0 0 4px; font-size: 16px; font-weight: 600; }}
.hl .meta {{ color: {FAINT}; font-size: 12.5px; margin-bottom: 12px; }}
.hl .nums {{ display: flex; gap: 22px; flex-wrap: wrap; }}
.hl .nums div {{ font-size: 12px; color: {FAINT}; }}
.hl .nums b {{ display: block; font-size: 22px; color: {INK}; font-variant-numeric: tabular-nums; font-weight: 600; }}
.track {{ position: relative; height: 5px; border-radius: 3px; background: rgba(160,190,175,.16); margin-top: 10px; }}
.track i {{ position: absolute; left: 0; top: 0; bottom: 0; background: {BLUE}; border-radius: 3px; }}
.track u {{ position: absolute; top: -3px; bottom: -3px; width: 2px; background: {INK}; opacity: .75; text-decoration: none; }}
.profile {{ background: linear-gradient(165deg, #131b1f, #0d1316); border: 1px solid {LINE}; border-radius: 20px; padding: 18px 20px; margin-top: 8px; }}
.profile h4 {{ margin: 0 0 8px; font-size: 18px; font-weight: 600; }}
.profile .row {{ display: flex; justify-content: space-between; gap: 10px; font-size: 13px; padding: 2px 0; }}
.profile .row span:first-child {{ color: {FAINT}; }}
.profile .sc {{ margin-top: 12px; font-size: 12.5px; color: {MUTED}; }}
.profile .sc b {{ color: {INK}; }}
.profile .sc em {{ font-style: normal; color: {FAINT}; font-size: 11.5px; }}
.profile .hint {{ color: {FAINT}; font-size: 13px; }}
.card-note {{ background: linear-gradient(165deg, #131b1f, #0d1316); border: 1px solid {LINE}; border-radius: 16px; padding: 14px 18px; margin: 8px 0; }}
.card-note b {{ color: {INK}; }}
/* Responsif: tablet dan ponsel. Grafik tidak diubah, hanya susunan kartu dan ukuran teks. */
@container (max-width: 720px) {{
  [data-testid="stHorizontalBlock"]:has(.chead) {{ flex-wrap: wrap !important; }}
  [data-testid="stHorizontalBlock"]:has(.chead) > [data-testid="stColumn"], [data-testid="stHorizontalBlock"]:has(.chead) > [data-testid="column"] {{ flex: 1 1 100% !important; min-width: 100% !important; width: 100% !important; }}
}}
@container (max-width: 900px) {{
  [data-testid="stHorizontalBlock"]:has(.stat), [data-testid="stHorizontalBlock"]:has(.kpi), [data-testid="stHorizontalBlock"]:has(.hl), [data-testid="stHorizontalBlock"]:has(.tb-anchor) {{ flex-wrap: wrap !important; gap: 12px !important; row-gap: 12px !important; }}
  [data-testid="stHorizontalBlock"]:has(.stat) > [data-testid="stColumn"], [data-testid="stHorizontalBlock"]:has(.stat) > [data-testid="column"],
  [data-testid="stHorizontalBlock"]:has(.kpi) > [data-testid="stColumn"], [data-testid="stHorizontalBlock"]:has(.kpi) > [data-testid="column"],
  [data-testid="stHorizontalBlock"]:has(.hl) > [data-testid="stColumn"], [data-testid="stHorizontalBlock"]:has(.hl) > [data-testid="column"],
  [data-testid="stHorizontalBlock"]:has(.tb-anchor) > [data-testid="stColumn"], [data-testid="stHorizontalBlock"]:has(.tb-anchor) > [data-testid="column"] {{ flex: 1 1 calc(50% - 6px) !important; min-width: 0 !important; max-width: calc(50% - 6px) !important; width: auto !important; box-sizing: border-box; }}
  [data-testid="stHorizontalBlock"]:has(.tb-anchor) > :last-child, [data-testid="stHorizontalBlock"]:has(.tb-anchor) > :nth-child(1) {{ flex: 1 1 100% !important; min-width: 100% !important; max-width: 100% !important; }}
  [data-testid="stHorizontalBlock"]:has(.tb-anchor) > :nth-child(1) {{ padding-bottom: 1rem; }}
  [data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-testid="stPopover"], [data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-testid="stPopover"] > div {{ width: 100% !important; max-width: 100% !important; }}
  [data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-testid="stPopover"] > div > button {{ width: 100% !important; max-width: 100% !important; overflow: hidden; padding: 0 14px; }}
}}
@container (max-width: 900px) {{
  [data-testid="stHorizontalBlock"]:has(.stat), [data-testid="stHorizontalBlock"]:has(.kpi), [data-testid="stHorizontalBlock"]:has(.hl) {{ row-gap: 28px !important; }}
}}
@container (max-width: 600px) {{
  .stat {{ min-height: 112px; padding: 14px 16px; border-radius: 16px; }}
  .stat .top {{ font-size: 12.5px; }}
  .stat .ico {{ display: none; }}
  .stat .vrow {{ flex-direction: column; align-items: flex-start !important; justify-content: flex-start; gap: 6px; margin-top: 8px; }}
  .stat .val {{ font-size: 26px; }}
  .stat .val small {{ font-size: 12px; }}
  .stat .chip {{ font-size: 11px; padding: 2px 8px; }}
  .stat .nt {{ font-size: 11.5px; }}
}}
@container (max-width: 520px) {{
  [data-testid="stHorizontalBlock"]:has(.tb-anchor) > [data-testid="stColumn"]:nth-child(n), [data-testid="stHorizontalBlock"]:has(.tb-anchor) > [data-testid="column"]:nth-child(n) {{ flex: 1 1 100% !important; min-width: 100% !important; max-width: 100% !important; }}
  [data-testid="stHorizontalBlock"]:has(.tb-anchor) > :nth-child(2), [data-testid="stHorizontalBlock"]:has(.tb-anchor) > :nth-child(3) {{ flex: 1 1 100% !important; max-width: 100% !important; min-width: 100% !important; }}
  [data-testid="stHorizontalBlock"]:has(.tb-anchor) > :nth-child(1) {{ flex: 1 1 100% !important; min-width: 100% !important; }}
  [data-testid="stHorizontalBlock"]:has(.hl) > [data-testid="stColumn"], [data-testid="stHorizontalBlock"]:has(.hl) > [data-testid="column"] {{ flex: 1 1 100% !important; min-width: 100% !important; }}
  .pill {{ overflow: hidden; text-overflow: ellipsis; }}
  .ptitle {{ font-size: 22px; }}
  .kpi {{ padding: 12px 14px; }}
  .kpi .v {{ font-size: 21px; }}
  [data-testid="stPlotlyChart"] {{ padding: 6px 0 0; border-radius: 16px; }}
  .js-plotly-plot .textpoint text {{ font-size: 8.5px !important; }}
  .js-plotly-plot .xtick text, .js-plotly-plot .ytick text {{ font-size: 9px !important; }}
  .js-plotly-plot .g-xtitle text, .js-plotly-plot .g-ytitle text {{ font-size: 10.5px !important; }}
  .profile, .hl {{ padding: 14px 16px; }}
}}
[data-testid="stHorizontalBlock"]:has(.tb-anchor) [data-testid="InputInstructions"] {{ display: none !important; }}
</style>
        """,
        unsafe_allow_html=True,
    )


ICONS = {
    "logo": "<svg viewBox='0 0 32 32'><circle cx='11' cy='16' r='7'/><circle cx='21' cy='16' r='7'/></svg>",
    "users": "<svg viewBox='0 0 24 24'><path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/><circle cx='9' cy='7' r='4'/><path d='M22 21v-2a4 4 0 0 0-3-3.87'/><path d='M16 3.13a4 4 0 0 1 0 7.75'/></svg>",
    "chart": "<svg viewBox='0 0 24 24'><path d='M12 20V10'/><path d='M18 20V4'/><path d='M6 20v-4'/></svg>",
    "book": "<svg viewBox='0 0 24 24'><path d='M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z'/><path d='M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z'/></svg>",
    "pen": "<svg viewBox='0 0 24 24'><path d='M12 20h9'/><path d='M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z'/></svg>",
}


def stat_card(label: str, icon: str, value: str, unit: str, chip: str, note: str, tone: str = "") -> str:
    small = f"<small>{unit}</small>" if unit else ""
    return (
        f"<div class='stat {tone}'><div class='top'><span>{label}</span><span class='ico'>{ICONS[icon]}</span></div>"
        f"<div class='vrow'><div class='val'>{value}{small}</div><div class='chip'>{chip}</div></div><div class='nt'>{note}</div></div>"
    )


def kpi_card(label: str, value: str, note: str) -> str:
    return f"<div class='kpi'><div class='k'>{label}</div><div class='v'>{value}</div><div class='d'>{note}</div></div>"


def section(title: str, description: str = "") -> None:
    st.markdown(f"<div class='section-title'>{title}</div><div class='section-desc'>{description}</div>", unsafe_allow_html=True)


def chart_head(number: str, heading: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='chead'>{number}. {heading}</div><div class='ct'>{title}</div><div class='cs'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def style_plot(fig: go.Figure, height: int, grid_x: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": INK, "size": 12},
        margin={"l": 8, "r": 14, "t": 14, "b": 8},
        showlegend=False,
        hoverlabel={"bgcolor": "#1d2b26", "bordercolor": "#31463d", "font": {"color": "#ffffff"}},
    )
    axis = {"zeroline": False, "linecolor": "rgba(190,205,195,.25)", "tickfont": {"color": MUTED}, "title_font": {"color": MUTED, "size": 12}}
    fig.update_xaxes(showgrid=grid_x, gridcolor=GRID, **axis)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, **axis)
    return fig


# ------------------------------------------------------------------ grafik final
def group_rows(frame: pd.DataFrame, column: str, subject: str) -> pd.DataFrame:
    rows = []
    for value in ordered(column, frame):
        mean, low, high, n = ci_mean(frame.loc[frame[column] == value, subject])
        rows.append({"value": value, "label": name_of(column, value), "n": n, "mean": mean, "low": low, "high": high})
    return pd.DataFrame(rows, columns=["value", "label", "n", "mean", "low", "high"])


def bar_ci_figure(frame_all: pd.DataFrame, column: str, subject: str, colors: list[str], width: float, xtitle: str, height: int) -> tuple[go.Figure, list[str], pd.DataFrame]:
    """Grafik 1 dan 4: batang rata-rata dengan garis interval kepercayaan 95%, label nilai dan n di atas batang."""
    base = frame_all[mask_for(frame_all, skip=column)]
    chosen = chosen_of(column)
    rows = group_rows(base, column, subject)
    rows = rows[rows["n"] > 0].reset_index(drop=True)
    rows["low"] = rows["low"].fillna(rows["mean"])
    rows["high"] = rows["high"].fillna(rows["mean"])
    values = rows["value"].tolist()
    xs = list(range(len(rows)))
    ticks = [EDU_TICKS.get(v, name_of(column, v)) if column == EDU else name_of(column, v) for v in values]
    opacity = [1.0 if (not chosen or v in chosen) else 0.3 for v in values]
    outline = [INK if (chosen and v in chosen) else "rgba(0,0,0,0)" for v in values]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=xs, y=rows["mean"], width=width,
            marker={"color": [colors[i % len(colors)] for i in xs] if len(colors) > 1 else colors[0], "opacity": opacity, "line": {"color": outline, "width": 1.6}},
            error_y={"type": "data", "symmetric": False, "array": rows["high"] - rows["mean"], "arrayminus": rows["mean"] - rows["low"], "color": INK, "thickness": 1.4, "width": 5},
            customdata=np.column_stack([rows["label"], rows["n"], rows["low"], rows["high"]]),
            hovertemplate="<b>%{customdata[0]}</b><br>Rata-rata: %{y:.2f}<br>n: %{customdata[1]}<br>CI 95%: %{customdata[2]:.2f} sampai %{customdata[3]:.2f}<br><i>Klik untuk menyaring</i><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs, y=rows["high"] + 1.5, mode="text", text=[f"{fmt_number(m)}<br>(n={n})" for m, n in zip(rows["mean"], rows["n"])],
            textposition="top center", textfont={"color": INK, "size": 11}, hoverinfo="skip", cliponaxis=False,
        )
    )
    fig.update_xaxes(tickmode="array", tickvals=xs, ticktext=ticks, title=xtitle, range=[-0.6, max(len(xs) - 0.4, 0.6)], showgrid=False)
    fig.update_yaxes(range=[0, 100], dtick=20, title=f"Rata-rata nilai {SUBJECTS[subject].lower()} (0-100)")
    fig.update_layout(clickmode="event+select")
    return style_plot(fig, height), values, rows


def box_figure(frame_all: pd.DataFrame, subject: str, height: int) -> go.Figure:
    """Grafik 2: box plot nilai menurut status kursus persiapan (kuartil, median, pencilan)."""
    base = frame_all[mask_for(frame_all, skip=PREP)]
    chosen = chosen_of(PREP)
    fig = go.Figure()
    for value, color in zip(DIMS[PREP]["order"], [BLUE, ORANGE]):
        part = base.loc[base[PREP] == value, subject]
        if part.empty:
            continue
        dim = bool(chosen) and value not in chosen
        label = name_of(PREP, value)
        fig.add_trace(
            go.Box(
                y=part, x=[label] * len(part), name=label, width=0.52, boxpoints="outliers", whiskerwidth=0.5,
                marker={"color": MUTED, "size": 3, "opacity": 0.45}, line={"color": "#dbe7e0", "width": 1.5},
                fillcolor=rgba(color, 0.3 if dim else 0.85), showlegend=False,
                hovertemplate="%{x}<br>%{y}<extra></extra>",
            )
        )
    fig.update_xaxes(title="Kursus persiapan ujian", showgrid=False)
    fig.update_yaxes(range=[0, 100], dtick=20, title=f"Nilai {SUBJECTS[subject].lower()} (0-100)")
    return style_plot(fig, height)


def scatter_figure(frame: pd.DataFrame, lit_mask: pd.Series, height: int) -> go.Figure:
    """Grafik 3: scatter membaca vs menulis, titik transparan, garis tren linear."""
    fig = go.Figure()
    off = frame[~lit_mask]
    if len(off):
        fig.add_trace(go.Scatter(x=off["reading score"], y=off["writing score"], mode="markers", marker={"size": 6, "color": DIM_DOT}, hoverinfo="skip", showlegend=False))
    on = frame[lit_mask]
    custom = np.column_stack(
        [
            on["no"], on[GENDER].map(lambda v: name_of(GENDER, v)), on["race/ethnicity"].map(lambda v: name_of("race/ethnicity", v)),
            on[EDU].map(lambda v: name_of(EDU, v)), on["lunch"].map(lambda v: name_of("lunch", v)),
            on[PREP].map(lambda v: name_of(PREP, v)), on["math score"],
        ]
    )
    fig.add_trace(
        go.Scatter(
            x=on["reading score"], y=on["writing score"], mode="markers", showlegend=False,
            marker={"size": 7, "color": BLUE, "opacity": 0.3, "line": {"width": 0}},
            customdata=custom,
            hovertemplate="<b>Siswa #%{customdata[0]}</b><br>Membaca %{x} · Menulis %{y} · Matematika %{customdata[6]}<br>%{customdata[1]} · %{customdata[2]}<br>Orang tua: %{customdata[3]}<br>Kursus: %{customdata[5]}<extra></extra>",
            selected={"marker": {"size": 13, "opacity": 1, "color": "#ffffff"}},
            unselected={"marker": {"opacity": 0.25}},
        )
    )
    if len(on) >= 5 and on["reading score"].nunique() > 1:
        slope, intercept = np.polyfit(on["reading score"], on["writing score"], 1)
        line_x = np.linspace(0, 100, 100)
        fig.add_trace(go.Scatter(x=line_x, y=slope * line_x + intercept, mode="lines", name="Garis tren linear", line={"color": ORANGE, "width": 2.4}, hoverinfo="skip", showlegend=True))
    fig.update_xaxes(range=[0, 100], dtick=20, title="Nilai membaca (0-100)", showgrid=True)
    fig.update_yaxes(range=[0, 100], dtick=20, title="Nilai menulis (0-100)")
    fig.update_layout(clickmode="event+select", showlegend=True, legend={"x": 0.99, "y": 0.02, "xanchor": "right", "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)", "font": {"color": INK}})
    return style_plot(fig, height, grid_x=True).update_layout(showlegend=True)


def profile_html(frame_all: pd.DataFrame, student: pd.Series | None) -> str:
    if student is None:
        return "<div class='profile'><h4>Profil siswa</h4><div class='hint'>Klik satu titik pada grafik 3, atau ketik nomor siswa, untuk melihat profil dan persentilnya.</div></div>"
    info = [
        ("Gender", name_of(GENDER, student[GENDER])),
        ("Etnis", name_of("race/ethnicity", student["race/ethnicity"])),
        ("Orang tua", name_of(EDU, student[EDU])),
        ("Makan siang", name_of("lunch", student["lunch"])),
        ("Kursus", name_of(PREP, student[PREP])),
    ]
    rows = "".join(f"<div class='row'><span>{k}</span><span>{v}</span></div>" for k, v in info)
    scores = ""
    for column, label in SUBJECTS.items():
        value = int(student[column])
        scores += (
            f"<div class='sc'><div style='display:flex;justify-content:space-between'><span>{label}</span>"
            f"<span><b>{value}</b> <em>persentil {percentile(frame_all[column], value)}</em></span></div>"
            f"<div class='track'><i style='width:{value}%'></i><u style='left:{frame_all[column].mean():.1f}%'></u></div></div>"
        )
    return (
        f"<div class='profile'><h4>Siswa #{int(student['no'])}</h4>{rows}{scores}"
        "<div class='note' style='margin-top:10px'>Garis putih pada batang = rata-rata semua siswa.</div></div>"
    )


# ------------------------------------------------------------------ interaksi grafik
def clicked_values(event, values: list[str]) -> list[str]:
    """Nilai kategori yang diklik pada grafik batang (kosong bila tidak ada klik)."""
    out: list[str] = []
    try:
        for point in event.selection.points:
            index = point.get("point_index", point.get("point_number"))
            if isinstance(index, int) and 0 <= index < len(values):
                out.append(values[index])
    except Exception:  # noqa: BLE001 - seleksi tidak tersedia
        pass
    return out


def selectable_chart(fig: go.Figure, key: str):
    try:
        return st.plotly_chart(fig, key=key, on_select="rerun", selection_mode="points", config=PLOT_CONFIG, **WIDE)
    except TypeError:  # Streamlit lama tanpa dukungan seleksi
        st.plotly_chart(fig, key=key, config=PLOT_CONFIG, **WIDE)
        return None


def render_bar(frame_all: pd.DataFrame, column: str, subject: str, colors: list[str], width: float, xtitle: str, height: int, key: str, interactive: bool = True) -> pd.DataFrame:
    fig, values, rows = bar_ci_figure(frame_all, column, subject, colors, width, xtitle, height)
    if interactive:
        event = selectable_chart(fig, f"{key}_{st.session_state['ver']}_{subject}")
        hits = clicked_values(event, values)
        if hits:
            toggle_filter(column, hits[0])
            st.rerun()
    else:
        st.plotly_chart(fig, key=key, config=PLOT_CONFIG, **WIDE)
    return rows


# ------------------------------------------------------------------ navigasi
MAIN_PAGES = ["Ringkasan", "Panel ringkasan", "Analisis grafik", "Data siswa"]
FEATURE_PAGES = ["Profil siswa", "Sorotan cepat"]
TOOL_PAGES = ["Kamus data", "Batasan data"]
NAV_SECTIONS = [("UTAMA", "main", MAIN_PAGES), ("FITUR", "feat", FEATURE_PAGES), ("ALAT", "tool", TOOL_PAGES)]


def init_nav() -> None:
    st.session_state.setdefault("page", "Ringkasan")
    st.session_state.setdefault("navver", 0)
    st.session_state.setdefault("pinned", None)


def goto_page(page: str) -> None:
    st.session_state["page"] = page
    st.session_state["navver"] += 1


def on_nav(key: str) -> None:
    """Pindah halaman dari menu samping. Kunci widget dikirim langsung agar tidak bergantung pada navver."""
    chosen = st.session_state.get(key)
    if chosen is None:
        return
    st.session_state["page"] = chosen
    st.session_state["navver"] += 1


def apply_preset_go(column: str, values: list[str]) -> None:
    apply_preset(column, values)
    goto_page("Ringkasan")


def reset_go() -> None:
    reset_filters()
    goto_page("Ringkasan")


def search_student() -> None:
    raw = str(st.session_state.get("search", "")).strip().lstrip("#")
    if not raw:
        return
    n_total = len(load_data()[0])
    if raw.isdigit() and 1 <= int(raw) <= n_total:
        st.session_state["pinned"] = int(raw)
        goto_page("Profil siswa")
    else:
        st.toast(f"Nomor siswa tidak ditemukan. Masukkan angka 1 sampai {n_total}.")


def page_head(title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='ptitle'>{title}</div><div class='psub'>{subtitle}</div>", unsafe_allow_html=True)


PRESETS = [
    ("Kursus selesai", PREP, ["completed"], "Siswa yang menyelesaikan kursus persiapan ujian."),
    ("Orang tua S1/S2", EDU, ["bachelor's degree", "master's degree"], "Orang tua berpendidikan sarjana atau magister."),
    ("Makan siang gratis/subsidi", "lunch", ["free/reduced"], "Siswa dengan program makan siang gratis atau bersubsidi."),
    ("Orang tua belum lulus SMA", EDU, ["some high school"], "Orang tua yang belum menamatkan SMA."),
]


def preset_buttons(prefix: str) -> None:
    st.button("Semua siswa", on_click=reset_filters, key=f"{prefix}_all", **WIDE)
    for index, (label, column, values, _) in enumerate(PRESETS):
        st.button(label, on_click=apply_preset, args=(column, values), key=f"{prefix}_{index}", **WIDE)


def prep_buttons(prefix: str) -> None:
    left, right = st.columns(2)
    chosen = chosen_of(PREP)
    for col, value in zip((left, right), DIMS[PREP]["order"]):
        label = ("✓ " if value in chosen else "") + "Saring: " + name_of(PREP, value)
        col.button(label, key=f"{prefix}_{value}", on_click=toggle_filter, args=(PREP, value), **WIDE)


# ------------------------------------------------------------------ halaman
inject_css()

try:
    df_all, source_label = load_data()
except Exception as error:  # noqa: BLE001 - pesan ditampilkan ke pengguna
    st.error(f"Dataset tidak dapat dimuat: {error}")
    st.info('Jalankan skrip pembersihan dari folder utama: `python "Skrip/01_bersihkan_data.py"`')
    st.stop()

init_state()
init_nav()
total = len(df_all)
lit_mask = mask_for(df_all)
lit = df_all[lit_mask]
raw_columns = ["no"] + REQUIRED_COLUMNS
active = sum(1 for column in DIMS if chosen_of(column))
page = st.session_state["page"]

# ---- Sidebar: navigasi
with st.sidebar:
    st.markdown(f"<div class='brand'>{ICONS['logo']}Students Performance</div>", unsafe_allow_html=True)
    for label, group, pages in NAV_SECTIONS:
        st.markdown(f"<div class='navlabel'><span>{label}</span></div>", unsafe_allow_html=True)
        nav_key = f"nav_{group}_{st.session_state['navver']}"
        st.radio(
            label, pages, index=pages.index(page) if page in pages else None,
            key=nav_key, label_visibility="collapsed", on_change=on_nav, args=(nav_key,),
        )
    st.markdown(
        "<div class='upg'><b>Baca dengan hati-hati</b><div>Hasil bersifat deskriptif. Korelasi dan perbedaan kelompok tidak membuktikan sebab-akibat.</div></div>",
        unsafe_allow_html=True,
    )
    st.button("Lihat batasan data", on_click=goto_page, args=("Batasan data",), key="upg_btn", **WIDE)

# ---- Bilah atas berisi pil: ekspor, info data, filter, mata uji, pencarian
t_info, t_filter, t_subject, t_search = st.columns([1.55, 1.3, 2.2, 1.9], vertical_alignment="top")
with t_info:
    st.markdown(
        f"<span class='tb-anchor'></span><div class='pill'><span class='dot'></span>{fmt_int(total)} siswa · {source_label}</div>",
        unsafe_allow_html=True,
    )
with t_filter:
    with st.popover(f"Filter ({active})" if active else "Filter", **WIDE):
        st.caption("Kosong berarti semua kategori. Siswa yang tidak cocok meredup di grafik 3.")
        preset_buttons("flt")
        for column, meta in DIMS.items():
            st.multiselect(
                meta["label"], ordered(column, df_all), default=chosen_of(column),
                key=f"w_{column}_{st.session_state['ver']}", on_change=sync_filter, args=(column,),
                format_func=lambda value, c=column: name_of(c, value), placeholder="Semua",
            )
with t_subject:
    st.session_state.setdefault("subject", "math score")
    with st.popover(f"Mata pelajaran: {SUBJECTS[st.session_state['subject']]}", **WIDE):
        st.radio("Mata pelajaran", list(SUBJECTS), format_func=lambda c: SUBJECTS[c], key="subject", label_visibility="collapsed")
    subject = st.session_state["subject"]
with t_search:
    st.text_input("Cari siswa", key="search", placeholder="Cari nomor siswa, mis. 17", label_visibility="collapsed", on_change=search_student)

if lit.empty:
    st.warning("Tidak ada siswa yang cocok dengan kombinasi filter ini. Buka Filter lalu pilih Semua siswa.")
    st.stop()

s = SUBJECTS[subject]

# =========================================================== RINGKASAN
if page == "Ringkasan":
    page_head("Ringkasan prestasi akademik", f"Empat grafik final untuk {fmt_int(total)} siswa. Klik batang, pilih filter, atau pilih satu titik untuk menelusuri polanya.")
    if active:
        gap = float(lit[subject].mean() - df_all[subject].mean())
        summary = (
            f"<b>{fmt_int(len(lit))} dari {fmt_int(total)}</b> siswa dipilih. Rata-rata {s.lower()} mereka <b>{fmt_number(lit[subject].mean())}</b>, "
            f"{fmt_number(abs(gap))} poin {'di atas' if gap >= 0 else 'di bawah'} rata-rata seluruh siswa."
            + (" Kelompok ini kecil, baca polanya dengan hati-hati." if len(lit) < 30 else "")
        )
    else:
        summary = f"Semua <b>{fmt_int(total)} siswa</b> ditampilkan. Klik batang pada grafik 1 atau 4 untuk menyaring satu kelompok."
    st.markdown(f"<div class='summary'>{summary}</div>", unsafe_allow_html=True)

    def delta_chip(column: str) -> str:
        if not active:
            return "semua siswa"
        diff = float(lit[column].mean() - df_all[column].mean())
        return f"{'▲ +' if diff >= 0 else '▼ −'}{fmt_number(abs(diff), 2)}"

    kpis = st.columns(4)
    cards = [
        stat_card("Jumlah data siswa", "users", fmt_int(len(lit)), "siswa", f"{fmt_number(len(lit) / total * 100, 0)}%", "dari seluruh data"),
        stat_card("Rata-rata matematika", "chart", fmt_number(lit["math score"].mean(), 2), "", delta_chip("math score"), "skala 0-100", tone="hot"),
        stat_card("Rata-rata membaca", "book", fmt_number(lit["reading score"].mean(), 2), "", delta_chip("reading score"), "skala 0-100"),
        stat_card("Rata-rata menulis", "pen", fmt_number(lit["writing score"].mean(), 2), "", delta_chip("writing score"), "skala 0-100", tone="hot"),
    ]
    for col, card in zip(kpis, cards):
        col.markdown(card, unsafe_allow_html=True)

    ci_text = "Batang = rata-rata; garis = interval kepercayaan 95%. Klik batang untuk menyaring kelompok itu"
    left, right = st.columns(2)
    with left:
        chart_head("1", "Pendidikan orang tua", f"Rata-rata {s.lower()} berbeda antar kategori pendidikan orang tua", ci_text)
        render_bar(df_all, EDU, subject, [BLUE], 0.64, "Pendidikan terakhir orang tua", 420, "c1")
    with right:
        chart_head("2", "Kursus persiapan", f"Sebaran nilai {s.lower()} menurut status kursus persiapan", "Kotak menunjukkan kuartil; garis di dalam kotak menunjukkan median")
        st.plotly_chart(box_figure(df_all, subject, 420), key=f"c2_{st.session_state['ver']}_{subject}", config=PLOT_CONFIG, **WIDE)
        prep_buttons("ov_prep")

    left, right = st.columns(2)
    with left:
        r_value = float(np.corrcoef(lit["reading score"], lit["writing score"])[0, 1]) if len(lit) >= 3 and lit["reading score"].nunique() > 1 and lit["writing score"].nunique() > 1 else np.nan
        chart_head("3", "Membaca dan menulis", "Nilai membaca dan menulis menunjukkan hubungan positif", f"n = {fmt_int(len(lit))} siswa | Korelasi Pearson r = {fmt_number(r_value, 2)}")
        sky_event = selectable_chart(scatter_figure(df_all, lit_mask, 420), f"c3_{st.session_state['ver']}")
        st.markdown("<div class='note'>Titik dibuat transparan untuk mengurangi masalah tumpang tindih. Titik redup tidak lolos filter. Korelasi tidak membuktikan sebab-akibat.</div>", unsafe_allow_html=True)
    with right:
        chart_head("4", "Perbandingan gender", f"Perbandingan rata-rata {s.lower()} berdasarkan gender", ci_text)
        render_bar(df_all, GENDER, subject, [BLUE, GREEN], 0.52, "Gender", 420, "c4")

    try:
        for point in (sky_event.selection.points if sky_event is not None else []):
            data = point.get("customdata")
            if data:
                st.session_state["pinned"] = int(data[0])
                break
    except Exception:  # noqa: BLE001 - seleksi tidak tersedia
        pass
    pinned = st.session_state.get("pinned")
    if pinned is not None and (df_all["no"] == pinned).any():
        section("Siswa terpilih", "Dipilih dari grafik 3 atau dari kolom pencarian.")
        st.markdown(profile_html(df_all, df_all[df_all["no"] == pinned].iloc[0]), unsafe_allow_html=True)
        st.button("Buka profil lengkap", on_click=goto_page, args=("Profil siswa",), key="open_profile")

# =========================================================== PANEL RINGKASAN
elif page == "Panel ringkasan":
    page_head("Panel ringkasan", "Panel satu halaman dari folder Grafik, luaran UAS yang sama dengan yang masuk laporan. Gambar ini statis dari seluruh data, jadi tidak mengikuti filter.")
    if PANEL_FILE.exists():
        try:
            st.image(str(PANEL_FILE), caption="Ringkasan Prestasi Akademik Siswa (Grafik/Panel_Ringkasan.png)", **WIDE)
        except Exception:  # noqa: BLE001 - versi Streamlit tanpa parameter lebar tersebut
            st.image(str(PANEL_FILE), caption="Ringkasan Prestasi Akademik Siswa (Grafik/Panel_Ringkasan.png)")
        st.download_button("Unduh panel ringkasan (PNG)", data=PANEL_FILE.read_bytes(), file_name=PANEL_FILE.name, mime="image/png", key="dl_panel")
        st.markdown("<div class='note'>Untuk versi yang bisa disaring dan diklik, buka halaman Ringkasan. Empat grafik di sana berbentuk sama dengan panel ini.</div>", unsafe_allow_html=True)
    else:
        st.info('Berkas Grafik/Panel_Ringkasan.png belum ada. Jalankan `python "Skrip/05_panel_ringkasan.py"` dari folder utama proyek.')

# =========================================================== ANALISIS GRAFIK
elif page == "Analisis grafik":
    page_head("Analisis grafik", "Pilih satu grafik final untuk dilihat lebih besar, lengkap dengan angka di baliknya.")
    choice = st.selectbox(
        "Grafik", ["1. Pendidikan orang tua", "2. Kursus persiapan", "3. Membaca dan menulis", "4. Perbandingan gender"], key="deep_choice",
    )
    if choice.startswith("1"):
        rows = render_bar(df_all, EDU, subject, [BLUE], 0.64, "Pendidikan terakhir orang tua", 560, "d1", interactive=False)
        st.markdown("<div class='note'>Batang = rata-rata; garis = interval kepercayaan 95% (distribusi t). Skala mulai dari nol.</div>", unsafe_allow_html=True)
        st.dataframe(rows[["label", "n", "mean", "low", "high"]].rename(columns={"label": "Pendidikan orang tua", "n": "n", "mean": "Rata-rata", "low": "CI bawah", "high": "CI atas"}).round(2), hide_index=True, **WIDE)
    elif choice.startswith("2"):
        st.plotly_chart(box_figure(df_all, subject, 560), key="d2", config=PLOT_CONFIG, **WIDE)
        base = df_all[mask_for(df_all, skip=PREP)]
        stats_rows = []
        for value in DIMS[PREP]["order"]:
            part = base.loc[base[PREP] == value, subject]
            if len(part):
                stats_rows.append({"Kursus": name_of(PREP, value), "n": len(part), "Min": part.min(), "Q1": part.quantile(.25), "Median": part.median(), "Q3": part.quantile(.75), "Maks": part.max(), "Rata-rata": part.mean()})
        st.dataframe(pd.DataFrame(stats_rows).round(2), hide_index=True, **WIDE)
        st.markdown("<div class='note'>Kotak menunjukkan kuartil; garis di dalam kotak menunjukkan median; titik di luar kumis adalah pencilan menurut aturan box plot.</div>", unsafe_allow_html=True)
    elif choice.startswith("3"):
        st.plotly_chart(scatter_figure(df_all, lit_mask, 560), key="d3", config=PLOT_CONFIG, **WIDE)
        if len(lit) >= 5 and lit["reading score"].nunique() > 1:
            slope, intercept = np.polyfit(lit["reading score"], lit["writing score"], 1)
            r_value = float(np.corrcoef(lit["reading score"], lit["writing score"])[0, 1])
            st.dataframe(pd.DataFrame([{"n": len(lit), "Korelasi Pearson r": r_value, "Kemiringan garis tren": slope, "Titik potong": intercept}]).round(3), hide_index=True, **WIDE)
        st.markdown("<div class='note'>Garis tren hanya menunjukkan pola linear dan dihitung dari siswa yang dipilih. Korelasi tidak membuktikan sebab-akibat.</div>", unsafe_allow_html=True)
    else:
        rows = render_bar(df_all, GENDER, subject, [BLUE, GREEN], 0.52, "Gender", 560, "d4", interactive=False)
        st.dataframe(rows[["label", "n", "mean", "low", "high"]].rename(columns={"label": "Gender", "n": "n", "mean": "Rata-rata", "low": "CI bawah", "high": "CI atas"}).round(2), hide_index=True, **WIDE)
        st.markdown("<div class='note'>Batang = rata-rata; garis = interval kepercayaan 95%. Interval tidak mengatasi keterbatasan metode sampling.</div>", unsafe_allow_html=True)

# =========================================================== DATA SISWA
elif page == "Data siswa":
    page_head("Data siswa", "Siswa yang cocok dengan filter. Batang pada kolom nilai menunjukkan skor 0 sampai 100.")
    table = lit.copy()
    for column in DIMS:
        table[column] = table[column].map(lambda v, c=column: name_of(c, v))
    table = table.rename(columns={"no": "No", **{c: m["label"] for c, m in DIMS.items()}, **SUBJECTS})
    st.dataframe(
        table,
        hide_index=True,
        column_config={label: st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%d") for label in SUBJECTS.values()},
        **WIDE,
    )
    d1, d2 = st.columns(2)
    d1.download_button("Unduh data sesuai filter (CSV)", data=lit[raw_columns].to_csv(index=False).encode("utf-8-sig"), file_name="StudentsPerformance_Filtered.csv", mime="text/csv", key="dl_filtered")
    d2.download_button("Unduh seluruh data yang sedang dibaca (CSV)", data=df_all[raw_columns].to_csv(index=False).encode("utf-8-sig"), file_name="StudentsPerformance_Data.csv", mime="text/csv", key="dl_all")

# =========================================================== PROFIL SISWA
elif page == "Profil siswa":
    page_head("Profil siswa", "Pilih satu titik pada grafik 3 di halaman Ringkasan, atau ketik nomor siswa pada kolom pencarian di atas.")
    pinned = st.session_state.get("pinned")
    student = df_all[df_all["no"] == pinned].iloc[0] if pinned is not None and (df_all["no"] == pinned).any() else None
    if student is None:
        st.markdown(profile_html(df_all, None), unsafe_allow_html=True)
    else:
        cols = st.columns(3)
        for col, (column, label) in zip(cols, SUBJECTS.items()):
            value = int(student[column])
            col.markdown(
                stat_card(f"Nilai {label.lower()}", "chart", str(value), "/ 100", f"persentil {percentile(df_all[column], value)}", f"rata-rata semua siswa {fmt_number(df_all[column].mean())}", tone="hot" if column == "math score" else ""),
                unsafe_allow_html=True,
            )
        st.markdown(profile_html(df_all, student), unsafe_allow_html=True)
        compare = pd.DataFrame(
            [
                {"Mata uji": label, "Nilai siswa": int(student[column]), "Rata-rata semua": round(df_all[column].mean(), 2), "Selisih": round(student[column] - df_all[column].mean(), 2)}
                for column, label in SUBJECTS.items()
            ]
        )
        st.dataframe(compare, hide_index=True, **WIDE)

# =========================================================== SOROTAN CEPAT
elif page == "Sorotan cepat":
    page_head("Sorotan cepat", "Pilih satu kelompok untuk disorot. Angka di kartu dihitung dari seluruh data, lalu semua grafik di halaman Ringkasan menyesuaikan.")
    for row_start in range(0, len(PRESETS), 2):
        cols = st.columns(2)
        for col, (index, (label, column, values, desc)) in zip(cols, list(enumerate(PRESETS))[row_start:row_start + 2]):
            sub = df_all[df_all[column].isin(values)]
            with col:
                st.markdown(
                    f"<div class='hl'><h4>{label}</h4><div class='meta'>{desc}</div><div class='nums'>"
                    f"<div><b>{fmt_int(len(sub))}</b>siswa</div>"
                    f"<div><b>{fmt_number(sub['math score'].mean())}</b>matematika</div>"
                    f"<div><b>{fmt_number(sub['reading score'].mean())}</b>membaca</div>"
                    f"<div><b>{fmt_number(sub['writing score'].mean())}</b>menulis</div></div></div>",
                    unsafe_allow_html=True,
                )
                st.button("Terapkan sorotan", on_click=apply_preset_go, args=(column, values), key=f"hl_{index}", **WIDE)
    st.button("Tampilkan semua siswa", on_click=reset_go, key="hl_reset")

# =========================================================== KAMUS DATA
elif page == "Kamus data":
    page_head("Kamus data", "Arti setiap kolom, jumlah siswa per kategori, dan ringkasan kualitas data.")
    missing_total = int(df_all[REQUIRED_COLUMNS].isna().sum().sum())
    duplicates = int(df_all[REQUIRED_COLUMNS].duplicated().sum())
    q = st.columns(4)
    for col, (label, value, note) in zip(
        q,
        [
            ("Baris data", fmt_int(total), "baris tersedia"),
            ("Atribut", str(len(REQUIRED_COLUMNS)), "5 kategorikal, 3 numerik"),
            ("Missing value", str(missing_total), "pada data yang dibaca"),
            ("Duplikat", str(duplicates), "baris duplikat penuh"),
        ],
    ):
        col.markdown(kpi_card(label, value, note), unsafe_allow_html=True)
    section("Kolom", "")
    dictionary = pd.DataFrame(
        [
            ["gender", "Kategorikal", "Jenis kelamin siswa"],
            ["race/ethnicity", "Kategorikal", "Kelompok etnis siswa"],
            ["parental level of education", "Kategorikal", "Tingkat pendidikan terakhir orang tua"],
            ["lunch", "Kategorikal", "Jenis program makan siang siswa"],
            ["test preparation course", "Kategorikal", "Status kursus persiapan ujian"],
            ["math score", "Numerik (integer)", "Nilai ujian matematika (0-100)"],
            ["reading score", "Numerik (integer)", "Nilai ujian membaca (0-100)"],
            ["writing score", "Numerik (integer)", "Nilai ujian menulis (0-100)"],
        ],
        columns=["Nama kolom", "Tipe data", "Keterangan"],
    )
    st.dataframe(dictionary, hide_index=True, **WIDE)
    section("Kategori", "Nama pada kolom Tampilan dipakai di dashboard; nilai asli di data tidak diubah.")
    cats = [
        {"Kolom": meta["label"], "Nilai asli": value, "Tampilan": name_of(column, value), "Jumlah siswa": int((df_all[column] == value).sum())}
        for column, meta in DIMS.items()
        for value in ordered(column, df_all)
    ]
    st.dataframe(pd.DataFrame(cats), hide_index=True, **WIDE)

# =========================================================== BATASAN DATA
else:
    page_head("Batasan data", "Keterbatasan ditampilkan agar hasil eksplorasi tetap jujur dan tidak ditafsirkan berlebihan.")
    limitations = [
        ("Sampel", "Metode pengambilan sampel tidak tersedia di dalam atribut dataset; keterwakilan populasi tidak dapat dipastikan."),
        ("Cakupan nilai", "Dataset hanya mencakup matematika, membaca, dan menulis; hasil tidak menggambarkan seluruh aspek prestasi siswa."),
        ("Informasi latar belakang", "Tidak tersedia lokasi sekolah atau ukuran ekonomi keluarga yang terperinci. Variabel lunch tidak boleh dianggap sebagai ukuran ekonomi langsung."),
        ("Sebab-akibat", "Data bersifat observasional. Perbedaan atau korelasi tidak membuktikan bahwa suatu faktor menyebabkan perubahan nilai."),
        ("Interval kepercayaan", "Interval 95% menggambarkan ketidakpastian estimasi rata-rata kelompok berdasarkan data yang tersedia; tidak memperbaiki keterbatasan desain sampel."),
    ]
    for title, body in limitations:
        st.markdown(f"<div class='card-note'><b>{title}</b><div class='note' style='margin-top:4px'>{body}</div></div>", unsafe_allow_html=True)
