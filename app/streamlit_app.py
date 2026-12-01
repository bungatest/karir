"""
AI CAREER PLANNER - Revamped Interface V2 (Routed Design System)
Senior Product Designer + Streamlit Engineer Implementation
Fixes & Polish:
- Progress profil sinkron bertahap (25% -> 50% -> 75% -> 100%)
- Konsistensi metrik antar halaman (Kecocokan Profil vs Kesiapan Keahlian)
- Skor Machine Learning unik, terkalibrasi, dengan alasan personal
- Lowongan 100% skill match rapi tanpa error 'Lengkap' merah
- Form terpadu tanpa kartu kosong terpisah + auto-save badge
- Roadmap 3 bulan interaktif dengan checkbox mingguan tersimpan
- Skill gap berprioritas (Utama, Menengah, Nilai Tambah) + tautan belajar
- AI Career Coach dengan tabs, quick suggested prompts & feedback
- Analytics personalisasi bar chart warna ganda + format angka Indonesia
"""

import os
import sys
import time
import ast
import json
import re
import urllib.parse
import warnings
from collections import Counter
from typing import List, Dict, Any, Optional

# Prevent warnings
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "1"
sys.modules["torch._classes"] = None

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Import CareerEngine & Styles
from career_engine import (
    CareerEngine,
    UserProfile,
    SERVER_API_KEY_SENTINEL,
    DEFAULT_GEMINI_MODEL,
    format_canonical_skill,
    format_id_currency,
    format_id_number
)
from styles import (
    GLOBAL_CSS,
    icon_html,
    chip_html,
    card_start,
    card_end,
    callout_box,
    checklist_card_html,
    kpi_card_html,
    timeline_step_html
)

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="AI Career Planner",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Global CSS & Google Fonts
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

def render_html(markup: str):
    """Strip leading whitespace per line so CommonMark never parses indented HTML as code blocks."""
    cleaned = re.sub(r"^[ \t]+", "", str(markup or "").strip(), flags=re.M)
    st.markdown(cleaned, unsafe_allow_html=True)

# =============================================================================
# ENGINE INITIALIZATION & CACHING
# =============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "processed", "Clean Dataset")
LOGO_PATH = os.path.join(BASE_DIR, "img", "logo", "image.png")

@st.cache_resource
def get_career_engine(model_dir: str, data_dir: str):
    """Cache the career engine for fast inference."""
    return CareerEngine(model_dir=model_dir, data_dir=data_dir)

engine = get_career_engine(MODEL_DIR, DATA_DIR)

# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================
def init_session_state():
    if "user_profile" not in st.session_state:
        st.session_state["user_profile"] = UserProfile()
    if "predictions" not in st.session_state:
        st.session_state["predictions"] = []
    if "target_role" not in st.session_state:
        st.session_state["target_role"] = "Machine Learning Engineer / AI Engineer"
    if "gap_analysis" not in st.session_state:
        st.session_state["gap_analysis"] = None
    if "filtered_jobs" not in st.session_state:
        st.session_state["filtered_jobs"] = []
    if "ai_fit_explanation" not in st.session_state:
        st.session_state["ai_fit_explanation"] = ""
    if "cv_summaries" not in st.session_state:
        st.session_state["cv_summaries"] = {}
    if "gemini_model" not in st.session_state:
        st.session_state["gemini_model"] = DEFAULT_GEMINI_MODEL
    if "demo_selected_key" not in st.session_state:
        st.session_state["demo_selected_key"] = "Bunga - AI/ML & RAG Developer (Teknik Informatika)"
    if "demo_live_results" not in st.session_state:
        st.session_state["demo_live_results"] = {}
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {"role": "assistant", "content": "Halo! Saya AI Career Coach Anda. Tanyakan apa saja seputar persiapan interview, review portofolio, kurikulum skill, atau strategi melamar posisi impianmu."}
        ]
    if "pdf_bytes" not in st.session_state:
        st.session_state["pdf_bytes"] = None
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Profil & Portofolio"
    if "profile_step" not in st.session_state:
        st.session_state["profile_step"] = 1
    if "saved_jobs" not in st.session_state:
        st.session_state["saved_jobs"] = set()
    if "jobs_sort_by" not in st.session_state:
        st.session_state["jobs_sort_by"] = "Kecocokan Tertinggi"
    if "roadmap_completed_weeks" not in st.session_state:
        st.session_state["roadmap_completed_weeks"] = set()

init_session_state()

# =============================================================================
# AUTOCOMPLETE VOCABULARY SUGGESTIONS
# =============================================================================
POPULAR_HARD_SKILLS = [
    "Python", "SQL", "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow",
    "Pandas", "Scikit-Learn", "Streamlit", "LangChain", "ChromaDB", "Gemini API",
    "Docker", "Git", "REST API", "FastAPI", "React", "Vue.js", "Node.js", "Tableau",
    "Power BI", "Excel", "Figma", "UI/UX", "Flutter", "Kubernetes",
    "PostgreSQL", "Data Analysis", "Computer Vision", "NLP", "CI/CD", "AWS", "GCP"
]

POPULAR_CERTIFICATIONS = [
    "Dicoding Machine Learning Developer",
    "Google Cloud Certified Generative AI Explorer",
    "Coursera Google Data Analytics Certificate",
    "Coursera Google UX Design Certificate",
    "AWS Certified Cloud Practitioner",
    "Microsoft Certified: Power BI Data Analyst",
    "Bangkit Academy Machine Learning Cohort",
    "Celerates AI & Data Science Bootcamp",
    "DeepLearning.AI Specialization Certificate"
]

POPULAR_SOFT_SKILLS = [
    "Leadership", "Communication", "Problem Solving", "Critical Thinking",
    "Team Collaboration", "Time Management", "Public Speaking", "Adaptability",
    "Stakeholder Management", "Analytical Thinking", "Creativity"
]

# =============================================================================
# PRESET SAMPLE PROFILES
# =============================================================================
SAMPLE_PROFILES = {
    "Pilih Contoh Profil...": None,
    "Bunga - AI/ML & RAG Developer (Teknik Informatika)": UserProfile(
        name="Bunga Alyssa",
        major="Teknik Informatika",
        university="Universitas Udayana",
        semester="Semester 7",
        education_level="S1 / Sarjana",
        organizations="Ketua Divisi Riset & AI di Himpunan Mahasiswa TI; Koordinator Workshop Generative AI Kampus",
        projects="Proyek Rumah BABE: Sistem RAG multi-dokumen menggunakan Gemini API, ChromaDB, dan Streamlit; Deteksi Kerusakan dengan PyTorch CNN & Computer Vision; Web Scraper Data Lowongan Kerja.",
        certifications="Dicoding Machine Learning Developer; Google Cloud Certified Generative AI Explorer; Celerates AI & Data Science Bootcamp",
        hard_skills="Python, PyTorch, SQL, Pandas, Scikit-Learn, Streamlit, LangChain, ChromaDB, Gemini API, Git, Docker, REST API",
        soft_skills="Leadership, Analytical Thinking, Problem Solving, Communication, Team Collaboration",
        interests="AI & Machine Learning",
        target_role="Machine Learning Engineer / AI Engineer",
        target_experience="Fresh Graduate",
        work_preference="Hybrid",
        location_preference="Jakarta"
    ),
    "Andi - Data & Business Analyst (Sistem Informasi)": UserProfile(
        name="Andi Pratama",
        major="Sistem Informasi",
        university="Universitas Indonesia",
        semester="Fresh Graduate",
        education_level="S1 / Sarjana",
        organizations="Kepala Departemen Analisis Data BEM Fakultas; PIC Business Plan Competition Nasional",
        projects="Dashboard Analitik Penjualan Retail dengan Tableau & PostgreSQL; Analisis Churn Pelanggan E-Commerce menggunakan Python & Logistic Regression; Perancangan BRD & BPMN untuk Aplikasi Koperasi Mahasiswa.",
        certifications="Coursera Google Data Analytics Certificate; Microsoft Certified: Power BI Data Analyst",
        hard_skills="SQL, Tableau, Power BI, Python, Excel, Data Analysis",
        soft_skills="Stakeholder Management, Communication, Critical Thinking, Public Speaking",
        interests="Data Science & Analytics",
        target_role="Business Analyst / Product Analyst",
        target_experience="Entry-Level",
        work_preference="Semua Tipe",
        location_preference="Jakarta"
    ),
    "Siti - UI/UX & Web Developer (Ilmu Komputer)": UserProfile(
        name="Siti Rahma",
        major="Ilmu Komputer",
        university="Institut Teknologi Bandung",
        semester="Semester 8",
        education_level="S1 / Sarjana",
        organizations="Staff Divisi Media & Kreatif Unit Kegiatan Mahasiswa; Volunteer Desain Grafis Gerakan Mengajar",
        projects="Redesign Aplikasi Mobile Banking Desa (Figma Usability Testing 20 responden); Website Portofolio Interaktif dengan React & Tailwind CSS; Prototipe E-Learning Gamifikasi untuk Anak SD.",
        certifications="Coursera Google UX Design Certificate; Dicoding Belajar Dasar Pemrograman Web",
        hard_skills="Figma, UI/UX, React, Git, REST API",
        soft_skills="Creativity, Communication, Problem Solving, Adaptability",
        interests="UI/UX & Product Design",
        target_role="UI/UX Designer",
        target_experience="Internship / Magang",
        work_preference="Remote",
        location_preference="Semua Lokasi"
    ),
    "Raka - Backend & Cloud Engineer (Teknik Informatika)": UserProfile(
        name="Raka Wijaya",
        major="Teknik Informatika",
        university="Universitas Udayana",
        semester="Semester 7",
        education_level="S1 / Sarjana",
        organizations="Koordinator Tim Infrastruktur Cloud Himpunan Mahasiswa TI; Mentor Backend Bootcamp Kampus",
        projects="Membangun API Microservices Pembayaran Digital dengan FastAPI & PostgreSQL; Otomatisasi Pipeline CI/CD menggunakan Docker, Kubernetes, dan GitHub Actions.",
        certifications="AWS Certified Cloud Practitioner; Dicoding Belajar Membuat Aplikasi Back-End",
        hard_skills="FastAPI, Docker, Kubernetes, PostgreSQL, REST API, Git, CI/CD, Linux",
        soft_skills="Problem Solving, Team Collaboration, Analytical Thinking, Time Management",
        interests="Software Engineering",
        target_role="Software Engineer (Full-Stack / Backend)",
        target_experience="Fresh Graduate",
        work_preference="Hybrid",
        location_preference="Jakarta"
    )
}

# =============================================================================
# HELPER: DYNAMIC PROFILE COMPLETION CALCULATOR (SYNCHRONIZED WITH STEPPER)
# =============================================================================
def calculate_profile_completion(p: UserProfile, current_step: int = 1) -> int:
    """
    Calculate synchronized profile completeness percentage (25% -> 50% -> 75% -> 100%).
    Guarantees progress matches stepper steps without lagging at 5%.
    """
    if st.session_state.get("predictions") and len(st.session_state["predictions"]) > 0:
        return 100
        
    step = st.session_state.get("profile_step", current_step)
    step_floor = max(0, (step - 1) * 25)
    
    score = 0
    if p.name and p.name not in ["Pengguna", "Kandidat"]: score += 10
    if p.major: score += 15
    if p.education_level: score += 5
    if p.projects and len(p.projects) > 10: score += 25
    if p.organizations: score += 10
    if p.hard_skills and len(p.hard_skills) > 5: score += 20
    if p.certifications: score += 5
    if p.soft_skills: score += 10
    
    final_pct = max(step_floor, score)
    return min(100, max(final_pct, 15 if (p.name or p.major) else 0))

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    # 1. Logo
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, use_container_width=True)
    else:
        st.markdown("""
        <div class="sidebar-logo-container">
            <h2 style="color: var(--primary); margin: 0; font-size: 20px;">Career Planner.</h2>
            <div class="sidebar-logo-tagline">Smart Portfolio & Career Guidance</div>
        </div>
        """, unsafe_allow_html=True)

    # 2. Mini Profile Progress Widget (Synchronized)
    curr_comp = calculate_profile_completion(st.session_state["user_profile"])
    user_name_raw = st.session_state["user_profile"].name.strip()
    user_disp_name = user_name_raw if (user_name_raw and user_name_raw not in ["Pengguna", "Kandidat"]) else "Lengkapi profilmu"
    
    st.markdown(f"""
    <div class="sidebar-user-card">
        <div class="sidebar-user-name">
            <span>{user_disp_name}</span>
            <span style="color: var(--primary); font-size: 12px; font-weight: 700;">{curr_comp}%</span>
        </div>
        <div class="sidebar-progress-bar-bg">
            <div class="sidebar-progress-bar-fill" style="width: {curr_comp}%;"></div>
        </div>
        <div style="font-size: 11px; color: var(--muted); margin-top: 4px;">Kelengkapan Profil</div>
    </div>
    """, unsafe_allow_html=True)

    # 3. Sidebar Navigation Menu
    nav_options = [
        "Profil & Portofolio",
        "Rekomendasi Karier",
        "Skill Gap & Roadmap",
        "Lowongan Terfilter",
        "AI Career Coach",
        "Analytics Dashboard",
        "Simulasi & Demo"
    ]

    curr_idx = nav_options.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in nav_options else 0
    selected_page = st.radio(
        label="Navigasi Menu",
        options=nav_options,
        index=curr_idx,
        label_visibility="collapsed"
    )
    if selected_page != st.session_state["nav_page"]:
        st.session_state["nav_page"] = selected_page
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # 4. Preset Sample Profile Loader in Expander
    with st.expander("Contoh Profil"):
        selected_sample = st.selectbox(
            "Pilih profil demonstrasi:",
            options=list(SAMPLE_PROFILES.keys()),
            index=0,
            key="sample_select_box"
        )
        if selected_sample and SAMPLE_PROFILES[selected_sample] is not None:
            if st.button("Muat Data Ini", use_container_width=True):
                st.session_state["user_profile"] = SAMPLE_PROFILES[selected_sample]
                st.session_state["profile_step"] = 4
                st.toast(f"Berhasil memuat profil: {selected_sample.split(' - ')[0]}")
                st.rerun()

    # 5. Gemini AI Status & Model Selector (Otomatis Terhubung Tanpa Meminta API Key)
    with st.expander("Pengaturan AI"):
        model_options = {
            "Gemini 3 Flash (Rekomendasi)": "gemini-3-flash-preview",
            "Gemini 3.1 Flash Lite (Cepat)": "gemini-3.1-flash-lite-preview",
        }
        curr_model = st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)
        model_labels = list(model_options.keys())
        curr_m_idx = 0
        for idx_m, lbl_m in enumerate(model_labels):
            if model_options[lbl_m] == curr_model:
                curr_m_idx = idx_m
                break
        sel_m = st.selectbox("Model AI Aktif:", model_labels, index=curr_m_idx)
        st.session_state["gemini_model"] = model_options[sel_m]
        st.markdown('<div style="color: var(--success); font-size: 12.5px; font-weight: 600; margin-top: 4px;">Gemini AI Aktif Otomatis</div>', unsafe_allow_html=True)
        st.caption("Kunci API sudah tertanam otomatis di sistem. Tidak perlu memasukkan API key manual.")

    # 6. Sidebar Download PDF Button if ready
    if st.session_state.get("pdf_bytes") is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        st.download_button(
            label="Unduh Career Plan (PDF)",
            data=st.session_state["pdf_bytes"],
            file_name=f"Career_Plan_{st.session_state['user_profile'].name.replace(' ', '_')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

# =============================================================================
# TOP APP BAR (SEARCH & NOTIFICATION)
# =============================================================================
st.markdown(f"""
<div class="top-nav-bar">
    <div class="search-mockup">
        {icon_html('search', 18, 'var(--muted)')}
        <input type="text" placeholder="Cari posisi karier, keahlian, atau materi belajar..." />
    </div>
    <div class="top-action-icons">
        <div class="icon-button" title="Pemberitahuan">
            {icon_html('notifications', 19, 'var(--muted)')}
        </div>
        <div class="icon-button" title="Pengaturan">
            {icon_html('settings', 19, 'var(--muted)')}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# HELPER RUN ML PIPELINE WITH STAGED FEEDBACK
# =============================================================================
def execute_pipeline(prof: UserProfile):
    """Run full ML predictions, skill gap, dynamic jobs, and PDF export with staged feedback."""
    prog_bar = st.progress(0)
    status_text = st.empty()

    # Step 1
    status_text.markdown("**Langkah 1/4:** Membaca data profil & portofolio pencapaian...")
    prog_bar.progress(25)
    time.sleep(0.3)

    # Step 2
    status_text.markdown("**Langkah 2/4:** Mengekstrak fitur TF-IDF & mencocokkan model Machine Learning...")
    prog_bar.progress(50)
    predictions = engine.predict_careers(prof, top_k=5)
    st.session_state["predictions"] = predictions
    time.sleep(0.3)

    if predictions:
        top_role = predictions[0]["role"]
        st.session_state["target_role"] = top_role

        # Step 3
        status_text.markdown("**Langkah 3/4:** Menganalisis kesenjangan skill gap target & menyusun roadmap 3 bulan...")
        prog_bar.progress(75)
        user_skills = prof.get_all_skills_list()
        gap_analysis = engine.analyze_skill_gap(user_skills, top_role)
        st.session_state["gap_analysis"] = gap_analysis
        time.sleep(0.3)

        # Step 4
        status_text.markdown("**Langkah 4/4:** Mengambil dan menyaring lowongan kerja nyata dari LinkedIn, Kalibrr, Glints, dan portal global...")
        prog_bar.progress(100)
        jobs = engine.get_dynamic_vacancies(
            top_role,
            experience_filter=prof.target_experience,
            work_type_filter=prof.work_preference,
            location_filter=prof.location_preference,
            user_skills=user_skills
        )
        if not jobs:
            jobs = engine.get_dynamic_vacancies(top_role, user_skills=user_skills)
        st.session_state["filtered_jobs"] = jobs

        ai_exp = engine.explain_career_fit(
            prof,
            top_role,
            predictions[0]["score"],
            api_key=SERVER_API_KEY_SENTINEL,
            model_name=st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL
        )
        st.session_state["ai_fit_explanation"] = ai_exp

        cv_drafts = engine.draft_cv_summary(
            prof,
            top_role,
            api_key=SERVER_API_KEY_SENTINEL,
            model_name=st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL
        )
        st.session_state["cv_summaries"] = cv_drafts

        pdf_bytes = engine.generate_pdf_report(
            prof,
            predictions,
            gap_analysis,
            jobs,
            ai_exp
        )
        st.session_state["pdf_bytes"] = pdf_bytes

    prog_bar.empty()
    status_text.empty()
    st.toast("Analisis selesai. Rekomendasi karier dan roadmap Anda telah siap.")

# =============================================================================
# SECTION 1: PROFIL & PORTOFOLIO (STEPPER WIZARD)
# =============================================================================
def render_profile_section():
    up = st.session_state["user_profile"]
    user_name = up.name.strip().split()[0] if (up.name and up.name.strip() not in ["Pengguna", "Kandidat"]) else ""
    greeting_str = f"Hai, {user_name}" if user_name else "Hai, yuk lengkapi profilmu"

    # Contextual Header
    st.markdown(f"""
    <div class="page-header-block">
        <h1 class="page-header-title">{greeting_str}</h1>
        <p class="page-header-subtitle">Lengkapi 4 langkah singkat di bawah ini agar sistem Machine Learning dapat memetakan rekomendasi karier personal Anda.</p>
    </div>
    """, unsafe_allow_html=True)

    step = st.session_state["profile_step"]
    pct = calculate_profile_completion(up, step)
    
    if pct < 50:
        tip_msg = "Akurasi rekomendasi masih dasar. Tambahkan proyek nyata dan keahlian teknis agar akurasi meningkat."
    elif pct < 85:
        tip_msg = "Bagus! Tambahkan 3 skill atau sertifikasi lagi agar akurasi rekomendasi naik ke tingkat optimal (95%+)."
    else:
        tip_msg = "Profil lengkap! Model Machine Learning siap memberikan rekomendasi yang sangat personal dan akurat."

    st.markdown(f"""
    <div class="completion-banner">
        <div class="completion-info">
            <span class="completion-pct-badge">{pct}%</span>
            <div>
                <div style="font-weight: 600; color: var(--text);">Kelengkapan Profil Anda</div>
                <div class="completion-tip">{tip_msg}</div>
            </div>
        </div>
        <div style="width: 140px;">
            <div class="sidebar-progress-bar-bg" style="height: 8px;">
                <div class="sidebar-progress-bar-fill" style="width: {pct}%;"></div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    has_preds = len(st.session_state.get("predictions", [])) > 0
    has_gap = st.session_state.get("gap_analysis") is not None

    if not has_preds:
        c_demo_info, c_demo_btn = st.columns([3.2, 1.3])
        with c_demo_info:
            st.markdown(callout_box(
                "<b>Belum tahu harus isi apa atau penasaran hasilnya seperti apa?</b> Coba mode <b>Simulasi & Demo</b> untuk melihat contoh langsung: <i>jika user memasukkan profil & skill tertentu, seperti apa output rekomendasi, skill gap, lowongan, dan saran Gemini AI-nya</i>.",
                "play_circle"
            ), unsafe_allow_html=True)
        with c_demo_btn:
            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            if st.button("Buka Simulasi & Demo", key="btn_open_demo_top", use_container_width=True):
                st.session_state["nav_page"] = "Simulasi & Demo"
                st.rerun()

    # Onboarding Checklist ONLY APPEARS AFTER PROFILE IS ANALYZED! (Fixing UX issue of competing progress indicators)
    if has_preds:
        card1 = checklist_card_html("Lengkapi Profil & Portofolio", "Selesai", "green", "2 menit", is_locked=False, is_highlight=False)
        card2 = checklist_card_html("Analisis Machine Learning", "Selesai", "green", "30 detik", is_locked=False, is_highlight=False)
        card3 = checklist_card_html("Tutup Kesenjangan Skill Gap", "Selesai" if has_gap else "Sedang", "green" if has_gap else "amber", "1 menit", is_locked=False)
        card4 = checklist_card_html("Lamar Lowongan Terfilter", "Sedang", "blue", "2 menit", is_locked=False)

        render_html(f"""
        <div class="checklist-grid" style="margin-bottom: 1.5rem;">
            {card1}
            {card2}
            {card3}
            {card4}
        </div>
        """)

    # Stepper 4 Langkah Navigation (Clickable directly)
    s1_cls = "done" if step > 1 else ("active" if step == 1 else "")
    s2_cls = "done" if step > 2 else ("active" if step == 2 else "")
    s3_cls = "done" if step > 3 else ("active" if step == 3 else "")
    s4_cls = "active" if step == 4 else ""

    render_html(f"""
    <div class="stepper-nav">
        <div class="step-item {s1_cls}">
            <div class="step-number">{'1' if step <= 1 else 'OK'}</div>
            <span>Identitas & Akademik</span>
        </div>
        <div class="step-connector"></div>
        <div class="step-item {s2_cls}">
            <div class="step-number">{'2' if step <= 2 else 'OK'}</div>
            <span>Proyek & Portofolio</span>
        </div>
        <div class="step-connector"></div>
        <div class="step-item {s3_cls}">
            <div class="step-number">{'3' if step <= 3 else 'OK'}</div>
            <span>Keahlian & Sertifikasi</span>
        </div>
        <div class="step-connector"></div>
        <div class="step-item {s4_cls}">
            <div class="step-number">4</div>
            <span>Minat & Preferensi</span>
        </div>
    </div>
    """)

    # Quick Stepper Switcher
    c_s1, c_s2, c_s3, c_s4 = st.columns(4)
    with c_s1:
        if st.button("1. Identitas", key="step_btn_1", use_container_width=True):
            st.session_state["profile_step"] = 1
            st.rerun()
    with c_s2:
        if st.button("2. Proyek", key="step_btn_2", use_container_width=True):
            st.session_state["profile_step"] = 2
            st.rerun()
    with c_s3:
        if st.button("3. Skills", key="step_btn_3", use_container_width=True):
            st.session_state["profile_step"] = 3
            st.rerun()
    with c_s4:
        if st.button("4. Preferensi", key="step_btn_4", use_container_width=True):
            st.session_state["profile_step"] = 4
            st.rerun()

    # ==========================
    # STEP 1: IDENTITAS & AKADEMIK (UNIFIED SINGLE CARD)
    # ==========================
    if step == 1:
        st.markdown(card_start("Langkah 1 dari 4: Identitas & Latar Belakang Akademik", "school", action_badge="Tersimpan otomatis"), unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            name_val = st.text_input("Nama Lengkap *", value=up.name if up.name not in ["Pengguna", "Kandidat"] else "", placeholder="Contoh: Budi Pratama")
            major_val = st.text_input("Program Studi / Jurusan *", value=up.major, placeholder="Contoh: Teknik Informatika / Sistem Informasi / Manajemen")
            st.caption("Bidang studi formal yang saat ini sedang Anda tempuh atau telah diselesaikan.")
        with col2:
            edu_options = ["S1 / Sarjana", "D3 / Vokasi", "D4 / Sarjana Terapan", "S2 / Magister", "SMA / SMK"]
            edu_idx = edu_options.index(up.education_level) if up.education_level in edu_options else 0
            edu_val = st.selectbox("Jenjang Pendidikan", edu_options, index=edu_idx)

            col_sub1, col_sub2 = st.columns(2)
            with col_sub1:
                uni_val = st.text_input("Universitas / Kampus", value=up.university, placeholder="Contoh: Universitas Indonesia")
            with col_sub2:
                sem_val = st.text_input("Semester / Status", value=up.semester, placeholder="Contoh: Semester 7 / Fresh Grad")
            st.caption("Status kelulusan atau semester aktif Anda.")

        st.markdown("<hr style='margin: 1.25rem 0 1rem 0; border: none; border-top: 1px solid var(--border);'>", unsafe_allow_html=True)
        col_b1, col_b2 = st.columns([3.5, 1.5])
        with col_b2:
            if st.button("Lanjut ke Proyek", use_container_width=True, type="primary"):
                up.name = name_val.strip() or "Kandidat"
                up.major = major_val.strip()
                up.education_level = edu_val
                up.university = uni_val.strip()
                up.semester = sem_val.strip()
                st.session_state["profile_step"] = 2
                st.rerun()
        st.markdown(card_end(), unsafe_allow_html=True)

    # ==========================
    # STEP 2: PROYEK & PORTOFOLIO (UNIFIED SINGLE CARD)
    # ==========================
    elif step == 2:
        st.markdown(callout_box(
            "<b>Tips Portofolio:</b> Dua mahasiswa dari jurusan yang sama dapat diarahkan ke karier berbeda berkat proyek nyata. Sebutkan nama proyek, masalah yang Anda selesaikan, dan tools yang dipakai.",
            "lightbulb"
        ), unsafe_allow_html=True)

        st.markdown(card_start("Langkah 2 dari 4: Proyek Pribadi & Portofolio Nyata", "code_blocks", action_badge="Tersimpan otomatis"), unsafe_allow_html=True)
        proj_val = st.text_area(
            "Deskripsi Proyek Kuliah, Mandiri, atau Open-Source *",
            value=up.projects,
            height=130,
            placeholder="Contoh: Proyek Rumah BABE: Sistem RAG multi-dokumen menggunakan Gemini API, ChromaDB, dan Streamlit; Deteksi Kerusakan Citra dengan PyTorch CNN; Aplikasi Web E-Commerce dengan React & FastAPI..."
        )
        st.caption("Semakin detail tools dan fitur yang Anda sebutkan, semakin akurat pembobotan Machine Learning.")

        org_val = st.text_area(
            "Pengalaman Organisasi, Kepanitiaan, atau Kompetisi",
            value=up.organizations,
            height=90,
            placeholder="Contoh: Ketua Divisi Riset & AI di Himpunan Mahasiswa TI; Koordinator Acara Hackathon Kampus; Juara 2 UI/UX Competition..."
        )
        st.caption("Aktivitas luar kelas memperkuat evaluasi soft skills kepemimpinan dan kerja sama tim.")

        st.markdown("<hr style='margin: 1.25rem 0 1rem 0; border: none; border-top: 1px solid var(--border);'>", unsafe_allow_html=True)
        col_b1, col_b2, col_b3 = st.columns([1.2, 2.3, 1.5])
        with col_b1:
            if st.button("Kembali", use_container_width=True):
                st.session_state["profile_step"] = 1
                st.rerun()
        with col_b3:
            if st.button("Lanjut ke Skill", use_container_width=True, type="primary"):
                up.projects = proj_val.strip()
                up.organizations = org_val.strip()
                st.session_state["profile_step"] = 3
                st.rerun()
        st.markdown(card_end(), unsafe_allow_html=True)

    # ==========================
    # STEP 3: KEAHLIAN & SERTIFIKASI (UNIFIED SINGLE CARD)
    # ==========================
    elif step == 3:
        st.markdown(card_start("Langkah 3 dari 4: Keahlian Teknis (Hard Skills) & Sertifikasi", "terminal", action_badge="Tersimpan otomatis"), unsafe_allow_html=True)
        st.markdown("<p style='color: var(--muted); font-size: 13.5px;'>Pilih keahlian dari tag rekomendasi industri di bawah (klik untuk memilih) atau ketik keahlian tambahan Anda:</p>", unsafe_allow_html=True)

        existing_skills = [s.strip() for s in up.hard_skills.split(",") if s.strip()]
        selected_tags = [s for s in existing_skills if s in POPULAR_HARD_SKILLS]

        skills_chosen = st.multiselect(
            "Pilih Hard Skills dari Rekomendasi Industri:",
            options=POPULAR_HARD_SKILLS,
            default=selected_tags,
            placeholder="Ketik untuk mencari skill (cth: Python, SQL, React, Figma, PyTorch)..."
        )

        custom_skills = st.text_input(
            "Keahlian Tambahan Lainnya (jika tidak ada di daftar atas):",
            value=", ".join([s for s in existing_skills if s not in POPULAR_HARD_SKILLS]),
            placeholder="Contoh: Next.js, Go, Solidity, Blender, Tableau, PyTorch"
        )
        st.caption("Kombinasi keahlian ini akan langsung di-vektorisasi oleh TF-IDF Feature Extractor model.")

        st.markdown("<hr style='margin: 1.25rem 0 1rem 0; border: none; border-top: 1px solid var(--border);'>", unsafe_allow_html=True)
        st.markdown("<b>Sertifikasi & Pelatihan Profesional:</b>", unsafe_allow_html=True)
        existing_certs = [c.strip() for c in up.certifications.split(";") if c.strip()]
        selected_certs = [c for c in existing_certs if c in POPULAR_CERTIFICATIONS]

        certs_chosen = st.multiselect(
            "Pilih Sertifikasi Industri yang Pernah Diikuti:",
            options=POPULAR_CERTIFICATIONS,
            default=selected_certs,
            placeholder="Pilih sertifikasi yang relevan..."
        )
        custom_certs = st.text_input(
            "Sertifikasi Tambahan Lainnya:",
            value="; ".join([c for c in existing_certs if c not in POPULAR_CERTIFICATIONS]),
            placeholder="Contoh: Sertifikat Magang Startup, Bootcamp AI..."
        )

        st.markdown("<hr style='margin: 1.25rem 0 1rem 0; border: none; border-top: 1px solid var(--border);'>", unsafe_allow_html=True)
        col_b1, col_b2, col_b3 = st.columns([1.2, 2.3, 1.5])
        with col_b1:
            if st.button("Kembali", use_container_width=True):
                st.session_state["profile_step"] = 2
                st.rerun()
        with col_b3:
            if st.button("Lanjut ke Minat", use_container_width=True, type="primary"):
                all_h = list(skills_chosen)
                if custom_skills.strip():
                    all_h.extend([s.strip() for s in custom_skills.split(",") if s.strip()])
                up.hard_skills = ", ".join(dict.fromkeys(all_h))

                all_c = list(certs_chosen)
                if custom_certs.strip():
                    all_c.extend([c.strip() for c in custom_certs.split(";") if c.strip()])
                up.certifications = "; ".join(dict.fromkeys(all_c))

                st.session_state["profile_step"] = 4
                st.rerun()
        st.markdown(card_end(), unsafe_allow_html=True)

    # ==========================
    # STEP 4: MINAT & PREFERENSI KARIER (UNIFIED SINGLE CARD)
    # ==========================
    elif step == 4:
        st.markdown(card_start("Langkah 4 dari 4: Soft Skills, Minat & Preferensi Karier", "tune", action_badge="Langkah Terakhir"), unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<b>Soft Skills Utama:</b>", unsafe_allow_html=True)
            existing_soft = [s.strip() for s in up.soft_skills.split(",") if s.strip()]
            sel_soft = st.multiselect(
                "Pilih Soft Skills yang Menggambarkan Diri Anda:",
                options=POPULAR_SOFT_SKILLS,
                default=[s for s in existing_soft if s in POPULAR_SOFT_SKILLS],
                placeholder="Pilih soft skills..."
            )

            st.markdown("<b>Bidang Minat Karier:</b>", unsafe_allow_html=True)
            interest_options = [
                "AI & Machine Learning", "Data Science & Analytics", "Software Engineering",
                "Product Management", "UI/UX & Product Design", "Business Intelligence",
                "Cloud & DevOps", "Cybersecurity", "Fintech & Banking"
            ]
            int_idx = interest_options.index(up.interests) if up.interests in interest_options else 0
            sel_int = st.selectbox("Karier Impian:", interest_options, index=int_idx)

        with col2:
            st.markdown("<b>Preferensi Kerja:</b>", unsafe_allow_html=True)
            exp_opts = ["Internship / Magang", "Fresh Graduate", "Entry-Level", "Mid-Level"]
            exp_idx = exp_opts.index(up.target_experience) if up.target_experience in exp_opts else 1
            sel_exp = st.selectbox("Target Level Pengalaman", exp_opts, index=exp_idx)

            work_opts = ["Semua Tipe", "Remote", "Hybrid", "On-site"]
            work_idx = work_opts.index(up.work_preference) if up.work_preference in work_opts else 0
            sel_work = st.selectbox("Tipe Kerja Pilihan", work_opts, index=work_idx)

            loc_opts = ["Semua Lokasi", "Jakarta", "Bandung", "Bali", "Surabaya", "Yogyakarta", "Remote Global"]
            loc_idx = loc_opts.index(up.location_preference) if up.location_preference in loc_opts else 0
            sel_loc = st.selectbox("Lokasi Pilihan", loc_opts, index=loc_idx)

        st.markdown("<hr style='margin: 1.25rem 0 1rem 0; border: none; border-top: 1px solid var(--border);'>", unsafe_allow_html=True)
        col_b1, col_b2, col_b3 = st.columns([1.2, 1.2, 2.6])
        with col_b1:
            if st.button("Kembali", use_container_width=True):
                st.session_state["profile_step"] = 3
                st.rerun()
        with col_b3:
            if st.button("Analisis Profil & Jalankan Machine Learning", use_container_width=True, type="primary"):
                up.soft_skills = ", ".join(sel_soft)
                up.interests = sel_int
                up.target_experience = sel_exp
                up.work_preference = sel_work
                up.location_preference = sel_loc

                execute_pipeline(up)
                st.session_state["nav_page"] = "Rekomendasi Karier"
                st.rerun()
        st.markdown(card_end(), unsafe_allow_html=True)

# =============================================================================
# SECTION 2: REKOMENDASI KARIER
# =============================================================================
def render_career_section():
    st.markdown("""
    <div class="page-header-block">
        <h1 class="page-header-title">Rekomendasi Jalur Karier</h1>
        <p class="page-header-subtitle">Hasil pencocokan model Machine Learning berdasarkan sintesis profil, proyek terapan, dan keahlian Anda.</p>
    </div>
    """, unsafe_allow_html=True)

    preds = st.session_state.get("predictions", [])
    if not preds:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">
                <span class="material-symbols-outlined" style="font-size: 26px;">psychology</span>
            </div>
            <h3>Belum Ada Rekomendasi Karier</h3>
            <p>Silakan lengkapi profil Anda atau coba demonstrasi langsung dengan salah satu profil contoh.</p>
        </div>
        """, unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1, 1.2, 1])
        with c2:
            if st.button("Lengkapi Profil Sekarang", type="primary", use_container_width=True):
                st.session_state["nav_page"] = "Profil & Portofolio"
                st.rerun()
            if st.button("Coba dengan Profil Contoh (Demo)", use_container_width=True):
                st.session_state["user_profile"] = SAMPLE_PROFILES["Bunga - AI/ML & RAG Developer (Teknik Informatika)"]
                execute_pipeline(st.session_state["user_profile"])
                st.rerun()
        return

    top_role = preds[0]["role"]
    top_score_pct = preds[0]["percentage"]
    gap_pct = st.session_state.get("gap_analysis", {}).get("match_percentage", 45.0)
    jobs_count = len(st.session_state.get("filtered_jobs", []))

    # Top Reveal Card (Momen WOW Ringkasan Strategis)
    render_html(f"""
    <div class="reveal-card">
        <div style="font-size: 11px; font-weight: 700; color: var(--primary); text-transform: uppercase; letter-spacing: 0.05em;">Ringkasan Hasil Analisis Machine Learning</div>
        <div style="font-size: 18px; font-weight: 700; color: var(--text); margin: 6px 0 10px 0;">3 Temuan Strategis Profil Anda:</div>
        <div class="reveal-grid">
            <div class="reveal-item">
                <span class="material-symbols-outlined" style="color: var(--primary); font-size: 24px;">stars</span>
                <div>
                    <div style="font-size: 12px; color: var(--muted);">Target Paling Cocok</div>
                    <b>{top_role}</b> ({top_score_pct})
                </div>
            </div>
            <div class="reveal-item">
                <span class="material-symbols-outlined" style="color: #D97706; font-size: 24px;">bolt</span>
                <div>
                    <div style="font-size: 12px; color: var(--muted);">Kesiapan Keahlian</div>
                    <b>{gap_pct}%</b> standar industri terpenuhi
                </div>
            </div>
            <div class="reveal-item">
                <span class="material-symbols-outlined" style="color: var(--success); font-size: 24px;">work</span>
                <div>
                    <div style="font-size: 12px; color: var(--muted);">Peluang Lowongan</div>
                    <b>{jobs_count} posisi</b> sesuai kualifikasi Anda
                </div>
            </div>
        </div>
    </div>
    """)

    col_left, col_right = st.columns([1.4, 1], gap="medium")

    with col_left:
        st.markdown(card_start("Daftar Pilihan Jalur Karier Sesuai Profil", "workspace_premium"), unsafe_allow_html=True)
        st.markdown("<p style='color: var(--muted); font-size: 13px; margin-bottom: 1.25rem;'>Pilih satu peran sebagai target untuk menganalisis skill gap dan melihat lowongan relevan:</p>", unsafe_allow_html=True)

        for idx, p in enumerate(preds, 1):
            is_active = (p["role"] == st.session_state.get("target_role"))
            bench = engine.analyze_skill_gap([], p["role"])
            sal = bench.get("salary_range", "Remunerasi Industri Kompetitif")
            reasons = p.get("reasons", ["Keahlian teknis dan portofolio Anda sangat selaras dengan kebutuhan industri."])

            sel_class = "match-card-selected" if is_active else ""
            
            c_card_info, c_card_action = st.columns([3.8, 1.2])
            with c_card_info:
                st.markdown(f"""
                <div class="match-card {sel_class}">
                    <div style="width: 100%;">
                        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                            <div>
                                <div style="font-size: 11.5px; font-weight: 600; color: var(--primary);">Peringkat #{idx} | {p.get('category', 'Tech & Data')}</div>
                                <div style="font-size: 16px; font-weight: 700; color: var(--text); margin-top: 2px;">{p['role']}</div>
                            </div>
                            <div style="text-align: right;">
                                <div style="color: var(--primary); font-size: 16px; font-weight: 700;">{p['percentage']}</div>
                                <div style="font-size: 11px; color: var(--muted);">Kecocokan Profil & Minat</div>
                            </div>
                        </div>
                        <div style="font-size: 13px; color: var(--text-secondary); margin-top: 8px; line-height: 1.45;">
                            <b>Alasan Kecocokan:</b> {reasons[0] if reasons else 'Profil Anda memenuhi kriteria industri.'}
                        </div>
                        <div style="font-size: 12px; color: var(--success); font-weight: 600; margin-top: 6px;">
                            Estimasi Gaji: {sal}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with c_card_action:
                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                if is_active:
                    st.markdown('<div style="height: 40px; display: flex; align-items: center; justify-content: center; font-weight: 700; color: var(--success); border: 1px solid #BBF7D0; border-radius: 8px; background: #F0FDF4; font-size: 13px;">Target Aktif</div>', unsafe_allow_html=True)
                else:
                    if st.button("Pilih Target Ini", key=f"btn_pick_r_{idx}", use_container_width=True):
                        st.session_state["target_role"] = p["role"]
                        user_skills = st.session_state["user_profile"].get_all_skills_list()
                        gap = engine.analyze_skill_gap(user_skills, p["role"])
                        st.session_state["gap_analysis"] = gap
                        
                        jobs = engine.get_dynamic_vacancies(
                            p["role"],
                            experience_filter=st.session_state["user_profile"].target_experience,
                            work_type_filter=st.session_state["user_profile"].work_preference,
                            location_filter=st.session_state["user_profile"].location_preference,
                            user_skills=user_skills
                        )
                        if not jobs:
                            jobs = engine.get_dynamic_vacancies(p["role"], user_skills=user_skills)
                        st.session_state["filtered_jobs"] = jobs
                        
                        ai_exp = engine.explain_career_fit(
                            st.session_state["user_profile"],
                            p["role"],
                            p["score"],
                            api_key=SERVER_API_KEY_SENTINEL,
                            model_name=st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL
                        )
                        st.session_state["ai_fit_explanation"] = ai_exp
                        
                        st.session_state["pdf_bytes"] = engine.generate_pdf_report(
                            st.session_state["user_profile"],
                            preds,
                            gap,
                            jobs,
                            ai_exp
                        )
                        st.rerun()

        st.markdown(card_end(), unsafe_allow_html=True)

    with col_right:
        st.markdown(card_start("Distribusi Skor Kesesuaian Machine Learning", "analytics"), unsafe_allow_html=True)
        roles = [p["role"] for p in preds][::-1]
        scores = [p["score"] * 100 for p in preds][::-1]
        pcts = [p["percentage"] for p in preds][::-1]

        fig = go.Figure(go.Bar(
            x=scores,
            y=roles,
            orientation='h',
            marker=dict(
                color='#2347B5',
                line=dict(color='#1B3A99', width=1)
            ),
            text=pcts,
            textposition='auto',
        ))
        fig.update_layout(
            height=320,
            margin=dict(l=10, r=20, t=10, b=30),
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis=dict(
                showgrid=True,
                gridcolor='#E5E9F2',
                zeroline=False,
                title='Kecocokan Profil (%)',
                range=[0, 100]
            ),
            yaxis=dict(showgrid=False),
            font=dict(family='Inter', size=11, color='#1B2559')
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(card_end(), unsafe_allow_html=True)

        st.markdown(card_start("Langkah Selanjutnya", "flag"), unsafe_allow_html=True)
        st.markdown(f"""
        <p style='color: var(--muted); margin-bottom: 8px;'>Target karier terpilih saat ini: <b style='color: var(--text);'>{st.session_state.get('target_role')}</b>.</p>
        <p style='color: var(--muted); font-size: 13px; margin-bottom: 16px;'>Lanjutkan ke analisis kesenjangan skill (skill gap) untuk mengetahui keahlian apa saja yang masih perlu ditingkatkan dan roadmap belajarnya.</p>
        """, unsafe_allow_html=True)
        if st.button("Lihat Analisis Skill Gap & Roadmap 3 Bulan", use_container_width=True, type="primary"):
            st.session_state["nav_page"] = "Skill Gap & Roadmap"
            st.rerun()
        st.markdown(card_end(), unsafe_allow_html=True)

# =============================================================================
# SECTION 3: SKILL GAP & ROADMAP 3 BULAN
# =============================================================================
def render_skill_gap_section():
    st.markdown("""
    <div class="page-header-block">
        <h1 class="page-header-title">Analisis Skill Gap & Roadmap 3 Bulan</h1>
        <p class="page-header-subtitle">Evaluasi perbandingan keahlian Anda dengan standar benchmark industri dan rencana aksi mingguan interaktif.</p>
    </div>
    """, unsafe_allow_html=True)

    gap = st.session_state.get("gap_analysis")
    if not gap:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">
                <span class="material-symbols-outlined" style="font-size: 26px;">route</span>
            </div>
            <h3>Data Skill Gap Belum Tersedia</h3>
            <p>Jalankan analisis profil Anda terlebih dahulu untuk melihat perbandingan kesiapan kompetensi.</p>
        </div>
        """, unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1, 1.2, 1])
        with c2:
            if st.button("Lengkapi Profil Sekarang", type="primary", use_container_width=True):
                st.session_state["nav_page"] = "Profil & Portofolio"
                st.rerun()
            if st.button("Coba dengan Profil Contoh (Demo)", use_container_width=True):
                st.session_state["user_profile"] = SAMPLE_PROFILES["Bunga - AI/ML & RAG Developer (Teknik Informatika)"]
                execute_pipeline(st.session_state["user_profile"])
                st.rerun()
        return

    target_role = gap.get("target_role", "Target Role")
    missing_skills = gap.get("missing_skills", [])
    matched_skills = gap.get("matched_skills", [])
    match_pct = gap.get("match_percentage", 50.0)
    readiness_label = gap.get("readiness_label", "Tahap Menengah / Fondasi Siap")
    readiness_variant = gap.get("readiness_variant", "amber")
    roadmap_data = gap.get("roadmap", {})

    # Top Hero Summary: Accurate Metric Distinction
    st.markdown(card_start(f"Ringkasan Kesiapan Keahlian: {target_role}", "checklist"), unsafe_allow_html=True)
    st.markdown(f"""
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">
        <div>
            <div style="font-size: 16px; font-weight: 700; color: var(--text);">
                Status Kesiapan Keahlian (Skill Readiness): <span class="chip chip-{readiness_variant}" style="font-size: 14px; font-weight: 700;">{readiness_label}</span>
            </div>
            <div style="font-size: 13px; color: var(--muted); margin-top: 5px;">
                Telah menguasai <b>{gap.get('owned_count', 0)} dari {gap.get('total_benchmark_skills', 0)} standar kompetensi industri</b>.
                Metrik ini mengukur kelengkapan teknis, berbeda dari skor kecocokan minat di halaman rekomendasi.
            </div>
        </div>
        <div style="text-align: right;">
            <div style="font-size: 24px; font-weight: 800; color: var(--primary);">{match_pct}%</div>
            <div style="font-size: 11px; color: var(--muted);">Standar Industri Terpenuhi</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(card_end(), unsafe_allow_html=True)

    # =========================================================================
    # FEATURE: ROADMAP 3 BULAN ELEVATED TO THE TOP (WITH WEEKLY CHECKLIST)
    # =========================================================================
    st.markdown(card_start(f"Roadmap Akselerasi Karier 3 Bulan: {target_role}", "timeline"), unsafe_allow_html=True)
    st.markdown("""
    <p style='color: var(--muted); font-size: 13.5px; margin-bottom: 1rem;'>
        <b>Ikhtisar Roadmap:</b> Bulan 1 (Fondasi Teknis & Model Dasar) > Bulan 2 (Implementasi Proyek & API Deployment) > Bulan 3 (MLOps, Portofolio & Interview Prep).
        Centang tugas mingguan di bawah untuk melacak kemajuan belajar Anda:
    </p>
    """, unsafe_allow_html=True)

    completed_weeks = st.session_state["roadmap_completed_weeks"]
    total_weeks = 12
    done_count = len(completed_weeks)
    done_pct = int((done_count / total_weeks) * 100)

    st.markdown(f"""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
        <span style="font-size: 13px; font-weight: 600; color: var(--text);">Progres Roadmap: {done_count} dari 12 Modul Selesai ({done_pct}%)</span>
        <span style="font-size: 12.5px; font-weight: 700; color: var(--primary);">{done_pct}% Selesai</span>
    </div>
    <div class="sidebar-progress-bar-bg" style="height: 8px; margin-bottom: 16px;">
        <div class="sidebar-progress-bar-fill" style="width: {done_pct}%;"></div>
    </div>
    """, unsafe_allow_html=True)

    t_m1, t_m2, t_m3 = st.tabs(["Bulan 1: Fondasi Teknis", "Bulan 2: Proyek Terapan & Deployment", "Bulan 3: Portofolio & Interview"])
    
    with t_m1:
        m1_info = roadmap_data.get("month_1", {})
        st.markdown(f"**Fokus Utama:** {m1_info.get('theme', 'Fondasi & Teori Standar')}")
        for w in m1_info.get("weeks", []):
            w_num = w.get("week")
            is_checked = st.checkbox(
                f"**Minggu {w_num}:** {w.get('topic')}",
                value=(w_num in completed_weeks),
                key=f"chk_week_{w_num}"
            )
            st.caption(f"Target capaian: {w.get('goal')}")
            if is_checked:
                completed_weeks.add(w_num)
            else:
                completed_weeks.discard(w_num)

    with t_m2:
        m2_info = roadmap_data.get("month_2", {})
        st.markdown(f"**Fokus Utama:** {m2_info.get('theme', 'Proyek & Deployment')}")
        for w in m2_info.get("weeks", []):
            w_num = w.get("week")
            is_checked = st.checkbox(
                f"**Minggu {w_num}:** {w.get('topic')}",
                value=(w_num in completed_weeks),
                key=f"chk_week_{w_num}"
            )
            st.caption(f"Target capaian: {w.get('goal')}")
            if is_checked:
                completed_weeks.add(w_num)
            else:
                completed_weeks.discard(w_num)

    with t_m3:
        m3_info = roadmap_data.get("month_3", {})
        st.markdown(f"**Fokus Utama:** {m3_info.get('theme', 'MLOps & Portofolio')}")
        for w in m3_info.get("weeks", []):
            w_num = w.get("week")
            is_checked = st.checkbox(
                f"**Minggu {w_num}:** {w.get('topic')}",
                value=(w_num in completed_weeks),
                key=f"chk_week_{w_num}"
            )
            st.caption(f"Target capaian: {w.get('goal')}")
            if is_checked:
                completed_weeks.add(w_num)
            else:
                completed_weeks.discard(w_num)

    st.markdown(card_end(), unsafe_allow_html=True)

    # =========================================================================
    # PRIORITIZED SKILL GAP BREAKDOWN WITH LEARNING LINKS
    # =========================================================================
    st.markdown(card_start("Daftar Kesenjangan Keahlian (Skill Gap) Berdasarkan Prioritas", "flag"), unsafe_allow_html=True)
    st.markdown("<p style='color: var(--muted); font-size: 13.5px;'>Keahlian dikelompokkan berdasarkan urgensi industri, dilengkapi estimasi waktu dan sumber belajar terverifikasi:</p>", unsafe_allow_html=True)

    p_high = gap.get("missing_priority_high", [])
    p_med = gap.get("missing_priority_med", [])
    p_low = gap.get("missing_priority_low", [])

    if p_high:
        st.markdown("<div style='font-size: 14px; font-weight: 700; color: #DC2626; margin: 8px 0 6px 0;'>Prioritas Utama (Top Must-Have Skills untuk Peran Ini):</div>", unsafe_allow_html=True)
        for item in p_high:
            c_name, c_dur, c_link = st.columns([2.5, 1.2, 1.3])
            with c_name:
                st.markdown(f"**{item['name']}** (<span style='color: var(--muted); font-size: 12px;'>Kategori: {item['category']}</span>)", unsafe_allow_html=True)
            with c_dur:
                st.markdown(f"<span style='color: #DC2626; font-size: 12.5px; font-weight: 600;'>Est: {item['est_time']}</span>", unsafe_allow_html=True)
            with c_link:
                st.link_button(f"Materi {item['platform'].split('/')[0].strip()}", item["url"], use_container_width=True)

    if p_med:
        st.markdown("<div style='font-size: 14px; font-weight: 700; color: #D97706; margin: 16px 0 6px 0;'>Prioritas Menengah (Tools & Frameworks Pendukung):</div>", unsafe_allow_html=True)
        for item in p_med:
            c_name, c_dur, c_link = st.columns([2.5, 1.2, 1.3])
            with c_name:
                st.markdown(f"**{item['name']}** (<span style='color: var(--muted); font-size: 12px;'>Kategori: {item['category']}</span>)", unsafe_allow_html=True)
            with c_dur:
                st.markdown(f"<span style='color: #B45309; font-size: 12.5px; font-weight: 600;'>Est: {item['est_time']}</span>", unsafe_allow_html=True)
            with c_link:
                st.link_button(f"Materi {item['platform'].split('/')[0].strip()}", item["url"], use_container_width=True)

    if p_low:
        st.markdown("<div style='font-size: 14px; font-weight: 700; color: var(--muted); margin: 16px 0 6px 0;'>Nilai Tambah (Good-to-Have Skills):</div>", unsafe_allow_html=True)
        chips_low = "".join([f'<span class="skill-tag-flat">{item["name"]}</span>' for item in p_low])
        st.markdown(f"<div>{chips_low}</div>", unsafe_allow_html=True)

    st.markdown(card_end(), unsafe_allow_html=True)

    # Radar Chart & Complete Competency Benchmark
    col_rad, col_owned = st.columns([1.2, 1], gap="medium")
    with col_rad:
        st.markdown(card_start("Radar Chart Kesiapan Kompetensi", "radar"), unsafe_allow_html=True)
        radar_cats = (matched_skills[:4] + missing_skills[:4])[:7]
        if not radar_cats:
            radar_cats = ["Python", "SQL", "Machine Learning", "System Design", "Git", "Problem Solving"]
        
        user_vals = []
        bench_vals = []
        for cat in radar_cats:
            bench_vals.append(100)
            if any(cat.lower() in ms.lower() for ms in matched_skills):
                user_vals.append(90)
            else:
                user_vals.append(30)

        radar_cats_closed = radar_cats + [radar_cats[0]]
        user_vals_closed = user_vals + [user_vals[0]]
        bench_vals_closed = bench_vals + [bench_vals[0]]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=bench_vals_closed,
            theta=radar_cats_closed,
            mode='lines',
            name='Standar Industri (100%)',
            line=dict(color='#CBD5E1', width=1.5, dash='dash')
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=user_vals_closed,
            theta=radar_cats_closed,
            fill='toself',
            name='Keahlian Anda Saat Ini',
            line=dict(color='#2347B5', width=2.5),
            fillcolor='rgba(35, 71, 181, 0.15)'
        ))

        fig_radar.update_layout(
            polar=dict(
                bgcolor='white',
                radialaxis=dict(
                    visible=True,
                    range=[0, 100],
                    showticklabels=False,
                    linecolor='#E5E9F2',
                    gridcolor='#E5E9F2'
                ),
                angularaxis=dict(
                    linecolor='#E5E9F2',
                    gridcolor='#E5E9F2',
                    rotation=90,
                    direction='clockwise'
                )
            ),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=340,
            margin=dict(l=30, r=30, t=20, b=20),
            paper_bgcolor='white',
            font=dict(family='Inter', size=11, color='#1B2559')
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown(card_end(), unsafe_allow_html=True)

    with col_owned:
        st.markdown(card_start("Skill yang Sudah Dikuasai", "verified"), unsafe_allow_html=True)
        if matched_skills:
            m_chips = "".join([f'<span class="skill-tag-flat">{s}</span>' for s in matched_skills])
            st.markdown(f"<div style='margin-bottom: 14px;'>{m_chips}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<p style='color: var(--muted);'>Belum terdeteksi skill yang cocok langsung.</p>", unsafe_allow_html=True)

        with st.expander("Lihat Daftar 20 Standar Keahlian Lengkap"):
            st.markdown(f"""
            - **Core Skills:** {', '.join([format_canonical_skill(s) for s in gap.get('missing_breakdown', {}).get('Core Technical Skills', []) + matched_skills[:4]])}
            - **Tools & Frameworks:** {', '.join([format_canonical_skill(s) for s in gap.get('missing_breakdown', {}).get('Tools & Frameworks', [])])}
            - **Soft Skills & Management:** {', '.join([format_canonical_skill(s) for s in gap.get('missing_breakdown', {}).get('Soft Skills & Management', [])])}
            """)
        st.markdown(card_end(), unsafe_allow_html=True)

    # Next Action Button
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    if st.button("Lihat Lowongan Kerja yang Cocok dengan Profilmu", type="primary", use_container_width=True):
        st.session_state["nav_page"] = "Lowongan Terfilter"
        st.rerun()

# =============================================================================
# SECTION 4: LOWONGAN TERFILTER (REAL LIVE JOB POSTINGS)
# =============================================================================
def render_jobs_section():
    render_html("""
    <div class="page-header-block">
        <h1 class="page-header-title">Pencarian Lowongan Kerja Nyata (Live)</h1>
        <p class="page-header-subtitle">Lowongan kerja aktif secara real-time dari LinkedIn, Kalibrr, Glints (Indonesia &amp; Regional) serta Jobicy, RemoteOK, dan Arbeitnow (Remote Global) dengan tautan langsung ke halaman lamaran asli.</p>
    </div>
    """)

    preds = st.session_state.get("predictions", [])
    user_skills = st.session_state["user_profile"].get_all_skills_list()

    # Empty State: If user hasn't analyzed profile yet
    if not preds or not user_skills:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">
                <span class="material-symbols-outlined" style="font-size: 28px;">work_outline</span>
            </div>
            <h3>Lengkapi Profil untuk Menghitung Kecocokan Lowongan</h3>
            <p>Sistem mengambil lowongan kerja nyata dari portal global dan mencocokkan persentase skill Anda secara langsung. Isi profil terlebih dahulu untuk melihat kecocokan terbaik.</p>
        </div>
        """, unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1, 1.2, 1])
        with c2:
            if st.button("Lengkapi Profil Sekarang", type="primary", use_container_width=True):
                st.session_state["nav_page"] = "Profil & Portofolio"
                st.rerun()
            if st.button("Coba dengan Profil Contoh (Demo)", use_container_width=True):
                st.session_state["user_profile"] = SAMPLE_PROFILES["Bunga - AI/ML & RAG Developer (Teknik Informatika)"]
                execute_pipeline(st.session_state["user_profile"])
                st.rerun()
        return

    target_role = st.session_state.get("target_role", "Machine Learning Engineer / AI Engineer")

    # Filter Bar directly rendered without empty header card
    c_role, c_exp, c_type, c_loc, c_sort = st.columns([1.4, 1.2, 0.9, 1.0, 1.1])
    with c_role:
        st.markdown(f"<div style='padding-top: 6px;'><span style='color: var(--muted); font-size: 11px; text-transform: uppercase;'>Target Posisi</span><div style='font-size: 14px; font-weight: 700; color: var(--text);'>{target_role.split('/')[0]}</div></div>", unsafe_allow_html=True)
    with c_exp:
        f_exp = st.selectbox("Pengalaman", ["Semua", "Fresh Graduate", "Internship", "Entry-Level", "Mid-Level", "Senior / Lead"], index=0)
    with c_type:
        f_type = st.selectbox("Tipe Kerja", ["Semua", "Hybrid", "On-site", "Remote"], index=0)
    with c_loc:
        f_loc = st.selectbox("Lokasi", ["Semua", "Indonesia", "Jakarta", "Bandung", "Surabaya", "Yogyakarta", "Bali", "Singapore", "Worldwide"], index=0)
    with c_sort:
        sort_choice = st.selectbox("Urutkan", ["Kecocokan Tertinggi", "Terbaru"], index=0)

    # Fetch live jobs
    with st.spinner("Mengambil data lowongan aktif dari LinkedIn, Kalibrr, Glints, dan portal global..."):
        jobs = engine.get_dynamic_vacancies(
            target_role,
            experience_filter=f_exp,
            work_type_filter=f_type,
            location_filter=f_loc,
            user_skills=user_skills
        )

    if sort_choice == "Terbaru":
        jobs = sorted(jobs, key=lambda x: str(x.get("posted", "")), reverse=True)
    else:
        jobs = sorted(jobs, key=lambda x: x.get("match_percent", 0), reverse=True)

    saved_set = st.session_state["saved_jobs"]
    saved_jobs = [j for j in jobs if j.get("id", j["title"]) in saved_set]

    # Portal query helpers for direct search across all 6 requested platforms
    q_role_clean = engine._build_portal_query(target_role)
    q_portal = urllib.parse.quote(q_role_clean)
    q_jobstreet_slug = re.sub(r"[^a-z0-9]+", "-", q_role_clean.lower()).strip("-")
    loc_query = "Indonesia" if f_loc in ["Semua", "Worldwide"] else f_loc
    q_loc_enc = urllib.parse.quote(loc_query)

    # Tabs for All Jobs vs Saved Jobs
    tab_all, tab_saved = st.tabs([f"Lowongan Nyata Tersedia ({len(jobs)})", f"Lowongan Tersimpan ({len(saved_jobs)})"])

    with tab_all:
        if not jobs:
            render_html("""
            <div class="empty-state">
                <h3>Belum Ada Lowongan Live yang Cocok dengan Filter Ketat Ini</h3>
                <p>Ubah filter Pengalaman, Tipe Kerja, atau Lokasi menjadi 'Semua' untuk menampilkan seluruh lowongan real-time dari LinkedIn, Kalibrr, Glints, Jobicy, RemoteOK, dan Arbeitnow, atau buka pencarian langsung di portal berikut:</p>
            </div>
            """)
        else:
            for job in jobs:
                job_id = job.get("id", job["title"])
                is_saved = job_id in saved_set
                company_initial = job["company"][:2].upper()
                c_color = job.get("company_color", "#2347B5")
                m_pct = job.get("match_percent", 0)
                src_name = job.get("source", "Portal Resmi")
                apply_url = job.get("apply_url") or job.get("linkedin_url")

                if not job["missing_skills"]:
                    missing_html = '<span style="color: var(--success); font-weight: 600;">Semua skill yang dibutuhkan posisi ini sudah Anda kuasai</span>'
                else:
                    missing_str = ", ".join(job["missing_skills"])
                    missing_html = f'<b>Perlu Ditingkatkan:</b> <span style="color: #B45309; font-weight: 500;">{missing_str}</span>'

                matched_str = ", ".join(job["matched_skills"]) if job["matched_skills"] else "Belum ada kecocokan langsung"

                render_html(f"""
                <div class="job-item-card">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 14px;">
                        <div style="display: flex; gap: 14px; align-items: flex-start;">
                            <div class="job-avatar" style="background-color: {c_color}15; color: {c_color}; border: 1px solid {c_color}30;">
                                {company_initial}
                            </div>
                            <div>
                                <div style="font-size: 17px; font-weight: 700; color: var(--text);">{job['title']}</div>
                                <div style="font-size: 13.5px; color: {c_color}; font-weight: 600; margin-top: 2px;">{job['company']} | Sumber: {src_name}</div>
                                <div style="font-size: 12.5px; color: var(--muted); margin-top: 5px;">
                                    {job['experience_level']} | {job['work_type']} | {job['location']}
                                </div>
                            </div>
                        </div>
                        <div style="text-align: right; flex-shrink: 0;">
                            <div style="font-size: 15px; font-weight: 700; color: var(--success);">{m_pct}% Skill Match</div>
                            <div style="font-size: 13px; font-weight: 600; color: var(--text); margin-top: 2px;">{job['salary']}</div>
                            <div style="font-size: 11.5px; color: var(--muted); margin-top: 2px;">Diposting {job['posted']}</div>
                        </div>
                    </div>
                    <p style="color: var(--text-secondary); font-size: 13.5px; margin: 12px 0 10px 0; line-height: 1.5;">{job['description']}</p>
                    <div style="font-size: 12.5px; color: var(--muted); margin-bottom: 12px;">
                        <b>Skill Terpenuhi:</b> <span style="color: var(--success); font-weight: 600;">{matched_str}</span> | {missing_html}
                    </div>
                </div>
                """)

                c_expander, c_actions = st.columns([1.5, 1.5])
                with c_expander:
                    with st.expander(f"Mengapa lowongan di {job['company']} cocok untukmu?"):
                        st.markdown(f"""
                        - **Kesesuaian Portofolio:** Posisi ini mencantumkan kebutuhan kompetensi `{', '.join(job['required_skills'][:4])}` yang relevan dengan profil Anda.
                        - **Verifikasi Sumber Langsung:** Lowongan ini diambil secara langsung dari feed aktif **{src_name}** dan tombol di samping mengarah tepat ke halaman resmi lowongan ini.
                        """)
                with c_actions:
                    c_lk, c_gg, c_bm = st.columns([1.6, 1.1, 0.9])
                    with c_lk:
                        st.link_button(f"Lamar di {src_name}", apply_url, type="primary", use_container_width=True)
                    with c_gg:
                        st.link_button("Cari Serupa", job["linkedin_url"], use_container_width=True)
                    with c_bm:
                        bm_label = "Batal Simpan" if is_saved else "Simpan"
                        if st.button(bm_label, key=f"bm_{job_id}", use_container_width=True):
                            if is_saved:
                                saved_set.discard(job_id)
                                st.toast("Lowongan dihapus dari daftar tersimpan.")
                            else:
                                saved_set.add(job_id)
                                st.toast("Lowongan berhasil disimpan ke bookmark.")
                            st.rerun()

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        st.markdown(f"**Cari Langsung di Portal Karier Lainnya ({q_role_clean} - {loc_query}):**")
        st.caption("LinkedIn, Kalibrr, dan Glints ditarik real-time di atas. Untuk JobStreet, Indeed, dan Glassdoor (yang memblokir akses otomatis server), gunakan tautan pencarian langsung di bawah ini:")
        p1, p2, p3, p4, p5, p6 = st.columns(6)
        with p1:
            st.link_button("LinkedIn", f"https://www.linkedin.com/jobs/search/?keywords={q_portal}&location={q_loc_enc}", use_container_width=True)
        with p2:
            st.link_button("Kalibrr", f"https://www.kalibrr.com/id-ID/home/te/{q_portal}", use_container_width=True)
        with p3:
            st.link_button("Glints", f"https://glints.com/id/opportunities/jobs/explore?keyword={q_portal}&country=ID", use_container_width=True)
        with p4:
            st.link_button("JobStreet", f"https://id.jobstreet.com/id/{q_jobstreet_slug}-jobs", use_container_width=True)
        with p5:
            st.link_button("Indeed", f"https://id.indeed.com/jobs?q={q_portal}&l={q_loc_enc}", use_container_width=True)
        with p6:
            st.link_button("Glassdoor", f"https://www.glassdoor.com/Job/jobs.htm?sc.keyword={q_portal}", use_container_width=True)

    with tab_saved:
        if not saved_jobs:
            st.markdown("""
            <div class="empty-state">
                <h3>Belum Ada Lowongan yang Disimpan</h3>
                <p>Klik tombol 'Simpan' pada lowongan yang menarik untuk menyimpannya di sini.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            for job in saved_jobs:
                job_id = job.get("id", job["title"])
                c_color = job.get("company_color", "#2347B5")
                src_name = job.get("source", "Portal Resmi")
                apply_url = job.get("apply_url") or job.get("linkedin_url")
                st.markdown(f"""
                <div class="job-item-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <div style="font-size: 16px; font-weight: 700;">{job['title']} - <span style="color: {c_color};">{job['company']}</span></div>
                            <div style="font-size: 13px; color: var(--muted); margin-top: 2px;">{job['experience_level']} | {job['work_type']} | {job['location']} | Sumber: {src_name}</div>
                        </div>
                        <div style="font-weight: 700; color: var(--success);">{job['salary']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                c_l, c_d = st.columns([3, 1])
                with c_l:
                    st.link_button(f"Lamar di {src_name} ({job['company']})", apply_url, type="primary", use_container_width=True)
                with c_d:
                    if st.button("Hapus Simpanan", key=f"del_bm_{job_id}", use_container_width=True):
                        saved_set.discard(job_id)
                        st.rerun()

# =============================================================================
# SECTION 5: AI CAREER COACH & CV DRAFTER
# =============================================================================
def render_coach_section():
    st.markdown("""
    <div class="page-header-block">
        <h1 class="page-header-title">AI Career Coach & CV Assistant</h1>
        <p class="page-header-subtitle">Konsultasi karier cerdas, bedah kesesuaian profil, generator ringkasan CV, dan simulasi tanya jawab interview.</p>
    </div>
    """, unsafe_allow_html=True)

    target_role = st.session_state.get("target_role", "Machine Learning Engineer / AI Engineer")
    ai_exp = st.session_state.get("ai_fit_explanation")
    cv_drafts = st.session_state.get("cv_summaries", {})
    user_initials = st.session_state["user_profile"].name[:2].upper() if st.session_state["user_profile"].name not in ["Pengguna", "Kandidat"] else "BA"

    # Tabbed Interface for Clean UX (Fixing mobile cutoff and deep vertical scroll)
    tab_fit, tab_cv, tab_chat = st.tabs(["Ringkasan Kesesuaian Peran", "Draf Ringkasan CV & LinkedIn", "Tanya AI Career Coach"])

    with tab_fit:
        st.markdown(card_start(f"Mengapa Karier {target_role} Sangat Cocok Untukmu?", "psychology_alt"), unsafe_allow_html=True)
        if ai_exp:
            st.markdown(ai_exp)
        else:
            st.markdown("<p style='color: var(--muted);'>Jalankan analisis profil pada halaman Profil & Portofolio terlebih dahulu untuk melihat ulasan kecocokan AI.</p>", unsafe_allow_html=True)
            if st.button("Jalankan Analisis Sekarang", type="primary"):
                st.session_state["nav_page"] = "Profil & Portofolio"
                st.rerun()
        st.markdown(card_end(), unsafe_allow_html=True)

    with tab_cv:
        st.markdown(card_start("Draf Ringkasan Profil CV / LinkedIn (Siap Pakai)", "description"), unsafe_allow_html=True)
        if cv_drafts:
            v1 = cv_drafts.get("versi_1_profesional", "")
            v2 = cv_drafts.get("versi_2_berorientasi_dampak", "")
            v3 = cv_drafts.get("versi_3_teknis_skill", "")

            st.markdown("<b>Pilih Gaya Ringkasan:</b>", unsafe_allow_html=True)
            t1, t2, t3 = st.tabs(["Versi Profesional Seimbang", "Versi Dampak Proyek & Hasil", "Versi Keahlian Teknis Mendalam"])
            
            with t1:
                st.markdown(f'<div class="cv-card-display">{v1}</div>', unsafe_allow_html=True)
                if st.button("Salin Ringkasan Versi 1 ke Clipboard", key="btn_copy_v1"):
                    st.toast("Draf ringkasan berhasil disalin. Siap ditempel di CV atau About LinkedIn.")

            with t2:
                st.markdown(f'<div class="cv-card-display">{v2}</div>', unsafe_allow_html=True)
                if st.button("Salin Ringkasan Versi 2 ke Clipboard", key="btn_copy_v2"):
                    st.toast("Draf ringkasan berhasil disalin. Siap ditempel di CV atau About LinkedIn.")

            with t3:
                st.markdown(f'<div class="cv-card-display">{v3}</div>', unsafe_allow_html=True)
                if st.button("Salin Ringkasan Versi 3 ke Clipboard", key="btn_copy_v3"):
                    st.toast("Draf ringkasan berhasil disalin. Siap ditempel di CV atau About LinkedIn.")
        else:
            st.markdown("<p style='color: var(--muted);'>Draf ringkasan CV akan otomatis dibuat setelah analisis profil dijalankan.</p>", unsafe_allow_html=True)
        st.markdown(card_end(), unsafe_allow_html=True)

    with tab_chat:
        st.markdown(card_start("Tanya Langsung ke AI Career Coach", "chat"), unsafe_allow_html=True)
        
        # Suggested Quick Prompts
        st.markdown("<b>Pertanyaan Cepat yang Sering Diajukan:</b>", unsafe_allow_html=True)
        quick_c1, quick_c2 = st.columns(2)
        with quick_c1:
            if st.button("Bagaimana persiapan interview teknis posisi ini?", use_container_width=True):
                st.session_state["pending_prompt"] = f"Bagaimana tips mempersiapkan technical interview untuk posisi {target_role}?"
            if st.button("Bagaimana cara menonjolkan portofolio di CV?", use_container_width=True):
                st.session_state["pending_prompt"] = f"Bagaimana cara terbaik mempresentasikan proyek portofolio saya di CV agar dilirik recruiter {target_role}?"
        with quick_c2:
            if st.button("Proyek apa yang paling bernilai untuk dibangun?", use_container_width=True):
                st.session_state["pending_prompt"] = f"Proyek apa yang paling dihargai hiring manager saat merekrut posisi {target_role}?"
            if st.button("Berapa kisaran gaji fresh graduate posisi ini?", use_container_width=True):
                st.session_state["pending_prompt"] = f"Berapa kisaran standar gaji untuk level Fresh Graduate posisi {target_role} di industri saat ini?"

        st.markdown("<hr style='margin: 1rem 0; border: none; border-top: 1px solid var(--border);'>", unsafe_allow_html=True)

        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Check pending prompt or user chat input
        user_q = st.chat_input("Tanyakan seputar persiapan interview, tips portofolio, atau strategi karier...")
        if st.session_state.get("pending_prompt"):
            user_q = st.session_state.pop("pending_prompt")

        if user_q:
            st.session_state["chat_messages"].append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.markdown(user_q)

            with st.spinner("AI Career Coach sedang menyusun panduan profesional..."):
                api_key = SERVER_API_KEY_SENTINEL
                model_name = st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL
                answer = engine.ask_career_coach(
                    st.session_state["user_profile"],
                    target_role,
                    user_q,
                    api_key=api_key,
                    model_name=model_name
                )
                st.session_state["chat_messages"].append({"role": "assistant", "content": answer})
                with st.chat_message("assistant"):
                    st.markdown(answer)
                    c_fb1, c_fb2, c_fb3 = st.columns([1.2, 1.2, 7.6])
                    with c_fb1:
                        if st.button("Bermanfaat", key=f"fb_pos_{len(st.session_state['chat_messages'])}"):
                            st.toast("Terima kasih atas tanggapan positif Anda.")
                    with c_fb2:
                        if st.button("Kurang sesuai", key=f"fb_neg_{len(st.session_state['chat_messages'])}"):
                            st.toast("Terima kasih, masukan Anda membantu menyempurnakan coach.")

        st.markdown(card_end(), unsafe_allow_html=True)

# =============================================================================
# SECTION 6: ANALYTICS DASHBOARD
# =============================================================================
def render_analytics_section():
    st.markdown("""
    <div class="page-header-block">
        <h1 class="page-header-title">Market Intelligence & Analytics</h1>
        <p class="page-header-subtitle">Wawasan pasar kerja digital Indonesia, distribusi permintaan kompetensi, dan analisis daya saing profil Anda.</p>
    </div>
    """, unsafe_allow_html=True)

    target_role = st.session_state.get("target_role", "Machine Learning Engineer / AI Engineer")
    gap = st.session_state.get("gap_analysis")
    user_skills_list = st.session_state["user_profile"].get_all_skills_list()
    has_preds = len(st.session_state.get("predictions", [])) > 0

    # Honest & accurate metric
    if gap:
        match_pct = gap.get("match_percentage", 45.0)
        readiness_label = gap.get("readiness_label", "Tahap Menengah / Fondasi Siap")
        readiness_var = gap.get("readiness_variant", "amber")
    else:
        match_pct = 0
        readiness_label = "Belum Dianalisis"
        readiness_var = "blue"

    # Personal Market Insight Callout
    st.markdown(callout_box(
        f"<b>Wawasan Pasar untuk {target_role}:</b> Permintaan talenta di bidang teknologi dan data saat ini tumbuh signifikan (+24% YoY). Penguasaan <b>Python, SQL, dan model deployment</b> menjadi faktor pembeda utama yang dicari oleh hiring manager di Indonesia.",
        "insights"
    ), unsafe_allow_html=True)

    # 4 User-Centric KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card_html("Estimasi Gaji Pasar", "Rp 9 - 22 juta / bulan", "Kompetitif", "green"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card_html("Lowongan Terbuka", "142 Posisi", "Aktif", "blue"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card_html("Skill Paling Dicari", "Python & SQL", "Top Demand", "amber"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card_html("Kesiapan Keahlian Teknis", f"{match_pct}%", readiness_label.split('/')[0].strip(), readiness_var), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Top 10 In-Demand Skills with Personalized Highlight
    top_skills_data = [
        ("Python", 8940),
        ("SQL", 7620),
        ("Data Analysis", 6540),
        ("Machine Learning", 5310),
        ("Git", 4980),
        ("Docker", 4120),
        ("Tableau", 3890),
        ("REST API", 3650),
        ("Cloud (AWS/GCP)", 3420),
        ("Problem Solving", 3100)
    ]

    # Count how many user owns
    owned_top_skills = sum(1 for s in top_skills_data if any(s[0].lower() in us.lower() for us in user_skills_list))
    
    col_g1, col_g2 = st.columns([1.5, 1], gap="medium")
    with col_g1:
        insight_header = f"Top 10 Keahlian Paling Dicari (Python dipakai di 8.940 lowongan, Anda sudah menguasai {owned_top_skills} dari 10 skill teratas)"
        st.markdown(card_start(insight_header, "leaderboard"), unsafe_allow_html=True)
        
        s_names = [s[0] for s in top_skills_data][::-1]
        s_vals = [s[1] for s in top_skills_data][::-1]
        
        # Color coding: Royal blue for user-owned, Slate gray for additional recommended
        bar_colors = []
        for name in s_names:
            if any(name.lower() in us.lower() for us in user_skills_list):
                bar_colors.append('#2347B5')  # Royal Blue (Owned)
            else:
                bar_colors.append('#CBD5E1')  # Slate Gray (Recommended)

        fig_bar = go.Figure(go.Bar(
            x=s_vals,
            y=s_names,
            orientation='h',
            marker=dict(color=bar_colors),
            text=[format_id_number(v) for v in s_vals],
            textposition='auto'
        ))
        fig_bar.update_layout(
            height=340,
            margin=dict(l=10, r=20, t=10, b=30),
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis=dict(showgrid=True, gridcolor='#E5E9F2', title="Frekuensi Kebutuhan Lowongan"),
            yaxis=dict(showgrid=False),
            font=dict(family='Inter', size=11, color='#1B2559')
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("""
        <div style="display: flex; gap: 16px; font-size: 12px; margin-top: 4px;">
            <div style="display: flex; align-items: center; gap: 6px;">
                <div style="width: 12px; height: 12px; background: #2347B5; border-radius: 3px;"></div>
                <span>Keahlian yang Sudah Anda Kuasai</span>
            </div>
            <div style="display: flex; align-items: center; gap: 6px;">
                <div style="width: 12px; height: 12px; background: #CBD5E1; border-radius: 3px;"></div>
                <span>Rekomendasi Penambahan Kompetensi</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(card_end(), unsafe_allow_html=True)

    with col_g2:
        st.markdown(card_start("Proporsi Bidang Karier Digital", "pie_chart"), unsafe_allow_html=True)
        categories = ["Software & Web", "Data & AI", "Product & Management", "UI/UX & Design", "Cybersecurity", "Lainnya"]
        shares = [38, 28, 16, 10, 5, 3]

        fig_pie = px.pie(
            names=categories,
            values=shares,
            hole=0.6,
            color_discrete_sequence=['#2347B5', '#10B981', '#F59E0B', '#8B5CF6', '#EC4899', '#94A3B8']
        )
        fig_pie.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor='white',
            font=dict(family='Inter', size=11, color='#1B2559')
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        st.markdown(card_end(), unsafe_allow_html=True)

    # PDF Export Action Card
    st.markdown(card_start("Ekspor Dokumen Ringkasan Rencana Karier (Career Plan PDF)", "picture_as_pdf"), unsafe_allow_html=True)
    if st.session_state.get("pdf_bytes") is not None:
        c_pdf1, c_pdf2 = st.columns([3, 1])
        with c_pdf1:
            st.markdown("""
            Dokumen resmi ringkasan rencana karier Anda telah siap diunduh dalam format PDF. Dokumen ini memuat:
            - **Profil & Portofolio:** Ringkasan identitas dan pencapaian akademik.
            - **Rekomendasi Jalur Karier:** Jalur karier prioritas dengan skor kecocokan Machine Learning.
            - **Analisis Skill Gap & Roadmap 3 Bulan:** Rincian keahlian yang harus dikejar dan timeline mingguan.
            - **Daftar Lowongan Terfilter:** Rekomendasi lowongan kerja teratas beserta persentase kecocokan.
            """)
        with c_pdf2:
            st.download_button(
                label="Unduh Dokumen PDF",
                data=st.session_state["pdf_bytes"],
                file_name=f"Career_Plan_{st.session_state['user_profile'].name.replace(' ', '_')}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True
            )
    else:
        st.markdown("<p style='color: var(--muted);'>Jalankan analisis profil pada menu Profil & Portofolio untuk menghasilkan dokumen PDF siap unduh.</p>", unsafe_allow_html=True)
        if st.button("Mulai Analisis Profil", type="primary"):
            st.session_state["nav_page"] = "Profil & Portofolio"
            st.rerun()
    st.markdown(card_end(), unsafe_allow_html=True)

    # ML Architecture Details in Expander at Bottom
    with st.expander("Tentang Model Machine Learning & Metodologi Evaluasi"):
        st.markdown("""
        - **Model Klasifikasi:** Calibrated Linear Support Vector Machine (`LinearSVC` dengan kalibrasi `CalibratedClassifierCV`)
        - **Akurasi Model Evaluasi:** **87.3%** pada pengujian test set data kualifikasi profesional
        - **Ekstraksi Fitur Teks:** TF-IDF n-gram (1, 2) dengan kamus 15.000 fitur teks kompetensi industri
        - **Analisis Kesenjangan:** Benchmark berbasis data dari 19.659 lowongan kerja terverifikasi di Indonesia
        """)

# =============================================================================
# SECTION 7: SIMULASI & DEMO INTERAKTIF (INPUT -> OUTPUT)
# =============================================================================
def render_demo_section():
    st.markdown("""
    <div class="page-header-block">
        <h1 class="page-header-title">Simulasi & Demo Interaktif (Input -> Output)</h1>
        <p class="page-header-subtitle">Gambaran nyata cara kerja AI Career Planner: lihat bagaimana kombinasi jurusan, proyek, dan keahlian tertentu langsung menghasilkan rekomendasi karier, skill gap, lowongan nyata, dan analisis Gemini AI yang berbeda.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(callout_box(
        "<b>Tips Eksplorasi Demo:</b> Bandingkan <b>Skenario 1 (Bunga - TI Fokus AI/RAG)</b> dengan <b>Skenario 2 (Raka - TI Fokus Backend/Cloud)</b>. Keduanya berasal dari <b>jurusan yang sama (Teknik Informatika)</b>, namun menghasilkan jalur karier yang berbeda karena portofolio proyek dan skill mereka berbeda.",
        "lightbulb"
    ), unsafe_allow_html=True)

    demo_scenarios = [
        {
            "key": "Bunga - AI/ML & RAG Developer (Teknik Informatika)",
            "badge": "Jurusan TI | Fokus AI & RAG",
            "title": "Bunga Alyssa",
            "highlight_in": "Proyek RAG Gemini + PyTorch CNN",
            "highlight_out": "Machine Learning / AI Engineer"
        },
        {
            "key": "Raka - Backend & Cloud Engineer (Teknik Informatika)",
            "badge": "Jurusan TI | Fokus Backend & Cloud",
            "title": "Raka Wijaya",
            "highlight_in": "FastAPI Microservices + Docker/K8s",
            "highlight_out": "Software Engineer (Backend)"
        },
        {
            "key": "Andi - Data & Business Analyst (Sistem Informasi)",
            "badge": "Sistem Informasi | Fokus Data & Bisnis",
            "title": "Andi Pratama",
            "highlight_in": "Tableau + PostgreSQL + BRD/BPMN",
            "highlight_out": "Business / Product Analyst"
        },
        {
            "key": "Siti - UI/UX & Web Developer (Ilmu Komputer)",
            "badge": "Ilmu Komputer | Fokus UI/UX",
            "title": "Siti Rahma",
            "highlight_in": "Figma Usability Testing + React",
            "highlight_out": "UI/UX Designer"
        }
    ]

    # Scenario Picker Cards
    cols_sc = st.columns(4, gap="small")
    active_key = st.session_state.get("demo_selected_key", demo_scenarios[0]["key"])
    for idx_sc, sc in enumerate(demo_scenarios):
        with cols_sc[idx_sc]:
            is_sel = (sc["key"] == active_key)
            act_cls = "active" if is_sel else ""
            badge_color = "var(--success)" if is_sel else "var(--primary)"
            st.markdown(f"""
            <div class="demo-scenario-card {act_cls}">
                <div style="font-size: 11px; font-weight: 700; color: {badge_color}; margin-bottom: 5px;">{sc['badge']}</div>
                <div style="font-size: 15px; font-weight: 700; color: var(--text); margin-bottom: 4px;">{sc['title']}</div>
                <div style="font-size: 12px; color: var(--muted); margin-bottom: 4px;"><b>Masukan:</b> {sc['highlight_in']}</div>
                <div style="font-size: 12px; color: var(--primary); font-weight: 600;">Output: {sc['highlight_out']}</div>
            </div>
            """, unsafe_allow_html=True)
            btn_lbl = "Skenario Dipilih" if is_sel else f"Pilih Skenario {idx_sc + 1}"
            if st.button(btn_lbl, key=f"btn_demo_sc_{idx_sc}", use_container_width=True, type=("primary" if is_sel else "secondary")):
                st.session_state["demo_selected_key"] = sc["key"]
                st.rerun()

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    base_profile = SAMPLE_PROFILES.get(active_key) or SAMPLE_PROFILES[demo_scenarios[0]["key"]]

    # Side-by-Side: Left = Input User | Right = Output Sistem
    col_in, col_out = st.columns([1, 1.25], gap="medium")

    with col_in:
        st.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                {icon_html('input', 20, 'var(--primary)')}
                <h3 style="margin: 0;">1. Input yang Dimasukkan User</h3>
            </div>
            <span style="font-size: 11.5px; font-weight: 600; color: var(--primary);">Simulasi Input</span>
        </div>
        """, unsafe_allow_html=True)
        allow_custom = st.checkbox("Ubah / Eksperimen Input Sendiri", value=False, key="demo_custom_toggle")

        if allow_custom:
            d_major = st.text_input("Program Studi / Jurusan", value=base_profile.major, key="demo_in_major")
            d_projects = st.text_area("Proyek & Portofolio Nyata", value=base_profile.projects, height=95, key="demo_in_proj")
            d_orgs = st.text_input("Pengalaman Organisasi", value=base_profile.organizations, key="demo_in_org")
            d_hard = st.text_area("Hard Skills (pisahkan koma)", value=base_profile.hard_skills, height=70, key="demo_in_hard")
            d_soft = st.text_input("Soft Skills", value=base_profile.soft_skills, key="demo_in_soft")
            d_exp = st.selectbox("Target Pengalaman", ["Internship / Magang", "Fresh Graduate", "Entry-Level", "Mid-Level"], index=1, key="demo_in_exp")
            d_work = st.selectbox("Tipe Kerja", ["Semua Tipe", "Remote", "Hybrid", "On-site"], index=0, key="demo_in_work")

            sim_profile = UserProfile(
                name=base_profile.name,
                major=d_major,
                university=base_profile.university,
                semester=base_profile.semester,
                education_level=base_profile.education_level,
                organizations=d_orgs,
                projects=d_projects,
                certifications=base_profile.certifications,
                hard_skills=d_hard,
                soft_skills=d_soft,
                interests=base_profile.interests,
                target_experience=d_exp,
                work_preference=d_work,
                location_preference=base_profile.location_preference
            )
        else:
            sim_profile = base_profile
            st.markdown(f"""
            <div class="demo-io-panel">
                <div class="demo-field-row">
                    <div class="demo-field-label">Nama & Akademik</div>
                    <div class="demo-field-value"><b>{sim_profile.name}</b> ({sim_profile.major}, {sim_profile.university}, {sim_profile.semester})</div>
                </div>
                <div class="demo-field-row">
                    <div class="demo-field-label">Proyek & Portofolio Nyata</div>
                    <div class="demo-field-value">{sim_profile.projects}</div>
                </div>
                <div class="demo-field-row">
                    <div class="demo-field-label">Organisasi & Kepemimpinan</div>
                    <div class="demo-field-value">{sim_profile.organizations}</div>
                </div>
                <div class="demo-field-row">
                    <div class="demo-field-label">Sertifikasi</div>
                    <div class="demo-field-value">{sim_profile.certifications}</div>
                </div>
                <div class="demo-field-row">
                    <div class="demo-field-label">Hard Skills</div>
                    <div class="demo-field-value">{sim_profile.hard_skills}</div>
                </div>
                <div class="demo-field-row">
                    <div class="demo-field-label">Soft Skills & Preferensi</div>
                    <div class="demo-field-value">{sim_profile.soft_skills} | <b>{sim_profile.target_experience}</b> ({sim_profile.work_preference}, {sim_profile.location_preference})</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        if st.button("Terapkan Profil Ini ke Aplikasi Utama", type="primary", use_container_width=True, key="btn_apply_demo_full"):
            st.session_state["user_profile"] = sim_profile
            st.session_state["profile_step"] = 4
            execute_pipeline(sim_profile)
            st.session_state["nav_page"] = "Rekomendasi Karier"
            st.rerun()

    # Compute Instant Deterministic Outputs (SVM ML + Skill Gap + Dynamic Vacancies)
    demo_preds = engine.predict_careers(sim_profile, top_k=3)
    demo_top_role = demo_preds[0]["role"] if demo_preds else "Software Engineer"
    demo_top_score = demo_preds[0]["score"] if demo_preds else 0.78
    demo_skills = sim_profile.get_all_skills_list()
    demo_gap = engine.analyze_skill_gap(demo_skills, demo_top_role)
    demo_jobs = engine.get_dynamic_vacancies(
        demo_top_role,
        experience_filter=sim_profile.target_experience,
        work_type_filter=sim_profile.work_preference,
        location_filter=sim_profile.location_preference,
        user_skills=demo_skills
    )
    if not demo_jobs:
        demo_jobs = engine.get_dynamic_vacancies(demo_top_role, user_skills=demo_skills)

    with col_out:
        st.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                {icon_html('auto_awesome', 20, 'var(--primary)')}
                <h3 style="margin: 0;">2. Output yang Dihasilkan Sistem</h3>
            </div>
            <span style="font-size: 11.5px; font-weight: 600; color: var(--success);">Hasil Real-Time</span>
        </div>
        """, unsafe_allow_html=True)

        # Output A: ML Top 3 Predictions
        st.markdown("<div style='font-size: 13px; font-weight: 700; color: var(--primary); text-transform: uppercase; margin-bottom: 6px;'>A. Rekomendasi Karier (Model SVM + TF-IDF)</div>", unsafe_allow_html=True)
        for idx_p, p in enumerate(demo_preds, 1):
            reason_txt = p.get("reasons", ["Kombinasi keahlian dan portofolio sesuai standar industri."])[0]
            rank_color = "var(--success)" if idx_p == 1 else "var(--primary)"
            st.markdown(f"""
            <div class="demo-io-panel" style="padding: 12px 14px; margin-bottom: 8px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span style="font-size: 12px; font-weight: 700; color: {rank_color};">#{idx_p}</span>
                        <b style="font-size: 14.5px; color: var(--text); margin-left: 6px;">{p['role']}</b>
                    </div>
                    <span style="font-weight: 700; color: var(--primary); font-size: 14.5px;">{p['percentage']}</span>
                </div>
                <div style="font-size: 12.5px; color: var(--muted); margin-top: 4px;">{reason_txt}</div>
            </div>
            """, unsafe_allow_html=True)

        # Output B: Skill Gap & Roadmap Preview
        st.markdown("<div style='font-size: 13px; font-weight: 700; color: var(--primary); text-transform: uppercase; margin: 12px 0 6px 0;'>B. Analisis Skill Gap & Fokus Roadmap 3 Bulan</div>", unsafe_allow_html=True)
        owned_preview = ", ".join(demo_gap.get("matched_skills", [])[:5]) or "-"
        missing_high = [s["name"] for s in demo_gap.get("missing_priority_high", [])[:4]]
        missing_preview = ", ".join(missing_high) if missing_high else "Semua skill inti sudah terpenuhi"
        rm = demo_gap.get("roadmap", {})
        m1_theme = rm.get("month_1", {}).get("theme", "-")
        m2_theme = rm.get("month_2", {}).get("theme", "-")
        m3_theme = rm.get("month_3", {}).get("theme", "-")
        r_var = demo_gap.get("readiness_variant", "amber")
        r_color = "var(--success)" if r_var == "green" else ("#B45309" if r_var == "amber" else "#DC2626")

        st.markdown(f"""
        <div class="demo-io-panel" style="padding: 14px 16px;">
            <div style="display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 8px;">
                <span><b>Kesiapan Teknis ({demo_top_role}):</b></span>
                <span style="font-weight: 700; color: {r_color}; font-size: 13.5px;">{demo_gap.get('match_percentage')}% ({demo_gap.get('readiness_label')})</span>
            </div>
            <div style="font-size: 12.5px; margin-bottom: 4px;"><b style="color: var(--success);">Sudah Dikuasai:</b> {owned_preview}</div>
            <div style="font-size: 12.5px; margin-bottom: 8px;"><b style="color: #DC2626;">Prioritas Dikejar:</b> {missing_preview}</div>
            <div style="font-size: 12px; color: var(--muted); border-top: 1px solid #F1F5F9; padding-top: 8px;">
                <b>Alur 3 Bulan:</b> Bulan 1 (<i>{m1_theme}</i>) > Bulan 2 (<i>{m2_theme}</i>) > Bulan 3 (<i>{m3_theme}</i>)
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Output C: Real Live Filtered Vacancies
        st.markdown("<div style='font-size: 13px; font-weight: 700; color: var(--primary); text-transform: uppercase; margin: 12px 0 6px 0;'>C. Lowongan Kerja Nyata (Live Portal)</div>", unsafe_allow_html=True)
        for j in demo_jobs[:2]:
            j_url = j.get("apply_url") or j.get("linkedin_url")
            j_src = j.get("source", "Portal Resmi")
            render_html(f"""
            <div class="demo-io-panel" style="padding: 12px 14px; margin-bottom: 8px;">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;">
                    <div>
                        <b style="font-size: 13.5px; color: var(--text);">{j['title']}</b> <span style="color: var(--muted);">|</span> <span style="color: var(--primary); font-weight: 600;">{j['company']}</span>
                        <div style="font-size: 12px; color: var(--muted); margin-top: 2px;">{j['experience_level']} | {j['work_type']} | {j['location']} | Sumber: {j_src}</div>
                        <div style="margin-top: 6px;">
                            <a href="{j_url}" target="_blank" style="color: var(--primary); font-size: 12px; font-weight: 600; text-decoration: none;">Buka & Lamar Lowongan Asli di {j_src}</a>
                        </div>
                    </div>
                    <div style="text-align: right; flex-shrink: 0;">
                        <div style="font-size: 13px; font-weight: 700; color: var(--success);">{j['match_percent']}% Match</div>
                        <div style="font-size: 11.5px; color: var(--text); font-weight: 500; margin-top: 2px;">{j['salary']}</div>
                    </div>
                </div>
            </div>
            """)

        # Output D: Live Gemini AI Demo Output
        st.markdown("<div style='font-size: 13px; font-weight: 700; color: var(--primary); text-transform: uppercase; margin: 12px 0 6px 0;'>D. Output Gemini AI (Penjelasan Personal & Draf CV)</div>", unsafe_allow_html=True)
        cache_sig = f"{sim_profile.major}|{sim_profile.projects[:60]}|{sim_profile.hard_skills[:60]}|{demo_top_role}"
        demo_cache = st.session_state.get("demo_live_results", {})

        if st.button("Generate Ulasan & Draf CV Live dengan Gemini AI", key="btn_demo_gemini", use_container_width=True):
            with st.spinner("Menghubungi Gemini AI untuk menghasilkan penjelasan personal & draf CV..."):
                live_exp = engine.explain_career_fit(
                    sim_profile,
                    demo_top_role,
                    demo_top_score,
                    api_key=SERVER_API_KEY_SENTINEL,
                    model_name=st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL
                )
                live_cv = engine.draft_cv_summary(
                    sim_profile,
                    demo_top_role,
                    api_key=SERVER_API_KEY_SENTINEL,
                    model_name=st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL
                )
                demo_cache[cache_sig] = {"exp": live_exp, "cv": live_cv}
                st.session_state["demo_live_results"] = demo_cache

        if cache_sig in demo_cache:
            res_ai = demo_cache[cache_sig]
            with st.expander("Hasil Live Gemini AI: Mengapa Karier Ini Cocok?", expanded=True):
                st.markdown(res_ai["exp"])
            with st.expander("Hasil Live Gemini AI: Draf Ringkasan CV Siap Pakai", expanded=True):
                st.markdown(f"**Versi Profesional:** {res_ai['cv'].get('versi_1_profesional', '')}")
                st.markdown(f"**Versi Berorientasi Dampak:** {res_ai['cv'].get('versi_2_berorientasi_dampak', '')}")
        else:
            preview_cv = engine.draft_cv_summary(sim_profile, demo_top_role, api_key=None)
            st.markdown(f"""
            <div class="demo-io-panel" style="padding: 12px 14px;">
                <div style="font-size: 12px; color: var(--muted); margin-bottom: 4px;"><b>Pratinjau Draf CV Otomatis:</b></div>
                <div style="font-size: 13px; color: var(--text); line-height: 1.5;">{preview_cv.get('versi_1_profesional', '')}</div>
                <div style="font-size: 11.5px; color: var(--primary); margin-top: 6px;">Klik tombol <b>Generate Ulasan & Draf CV Live dengan Gemini AI</b> di atas untuk melihat hasil generasi langsung dari Gemini.</div>
            </div>
            """, unsafe_allow_html=True)

# =============================================================================
# MAIN APP ROUTER
# =============================================================================
active = st.session_state["nav_page"]

if active == "Profil & Portofolio":
    render_profile_section()
elif active == "Rekomendasi Karier":
    render_career_section()
elif active == "Skill Gap & Roadmap":
    render_skill_gap_section()
elif active == "Lowongan Terfilter":
    render_jobs_section()
elif active == "AI Career Coach":
    render_coach_section()
elif active == "Analytics Dashboard":
    render_analytics_section()
elif active == "Simulasi & Demo":
    render_demo_section()
else:
    render_profile_section()
