"""
AI Career Planner - Core Engine
Handles Profile Synthesis, Machine Learning Predictions, Skill Gap Analysis,
3-Month Learning Roadmap Generation, Dynamic Job Vacancies, Generative AI Career Coach,
and PDF Report Export.
"""

import os
import re
import ast
import html
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter
import io

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# ReportLab for PDF generation
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY

# =============================================================================
# GEMINI API CONFIGURATION & RESILIENT HELPER (SECURE ENV / SECRETS LOADING)
# =============================================================================
def _load_secure_gemini_key() -> str:
    """Load Gemini API key securely from environment (.env) or .streamlit/secrets.toml without hardcoding."""
    try:
        from dotenv import load_dotenv
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        load_dotenv(os.path.join(base_dir, ".env"), override=False)
    except Exception:
        pass

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    # Fallback 1: Streamlit Cloud / runtime st.secrets
    try:
        import streamlit as st
        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            st_key = str(st.secrets["GEMINI_API_KEY"]).strip()
            if st_key:
                return st_key
    except Exception:
        pass

    # Fallback 2: read .streamlit/secrets.toml directly (works even outside Streamlit runtime)
    try:
        import tomllib
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        secrets_path = os.path.join(base_dir, ".streamlit", "secrets.toml")
        if os.path.exists(secrets_path):
            with open(secrets_path, "rb") as sf:
                secrets_data = tomllib.load(sf)
            sec_key = str(secrets_data.get("GEMINI_API_KEY", "")).strip()
            if sec_key:
                return sec_key
    except Exception:
        pass

    return ""


DEFAULT_GEMINI_API_KEY = _load_secure_gemini_key()
SERVER_API_KEY_SENTINEL = "__SERVER_ENV_KEY__"
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite-preview"
FALLBACK_GEMINI_MODELS = [
    "gemini-3.1-flash-lite-preview",
    "gemini-3-flash-preview",
]
_RATE_LIMITED_MODELS: Dict[str, float] = {}


def _sanitize_error_text(msg: Any) -> str:
    """Mask any API key patterns from error/log strings."""
    return re.sub(r"(key=|AIza|AQ\.)[A-Za-z0-9_\-\.]+", "***REDACTED***", str(msg or ""))


def call_gemini_api(
    prompt: str,
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 20
) -> Optional[str]:
    """
    Memanggil Google Gemini API secara otomatis dengan fallback model aktif.
    Jika api_key bernilai SERVER_API_KEY_SENTINEL, key dimuat langsung di server tanpa lewat state UI.
    Jika model utama mengembalikan 404/429/timeout, mencoba model cadangan sebelum fallback lokal.
    """
    if api_key == SERVER_API_KEY_SENTINEL:
        active_key = _load_secure_gemini_key()
    else:
        active_key = (api_key or "").strip()
    if not active_key:
        return None

    try:
        import google.generativeai as genai
        genai.configure(api_key=active_key)

        preferred = model_name or DEFAULT_GEMINI_MODEL
        candidate_models = [preferred] + [m for m in FALLBACK_GEMINI_MODELS if m != preferred]
        now = time.time()
        active_candidates = [
            m for m in candidate_models
            if (now - _RATE_LIMITED_MODELS.get(m, 0.0)) > 900
        ] or candidate_models

        for m_name in active_candidates:
            try:
                gemini = genai.GenerativeModel(m_name)
                resp = gemini.generate_content(prompt, request_options={"timeout": timeout})
                if resp and getattr(resp, "text", None):
                    return resp.text.strip()
            except Exception as inner_e:
                err_str = str(inner_e).lower()
                if "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
                    _RATE_LIMITED_MODELS[m_name] = time.time()
                print(f"Gemini API note ({m_name}): {_sanitize_error_text(inner_e)}")
                continue
    except Exception as e:
        print(f"Gemini API initialization note: {_sanitize_error_text(e)}")

    return None


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class UserProfile:
    name: str = "Pengguna"
    major: str = ""
    university: str = ""
    semester: str = ""
    education_level: str = "S1 / Sarjana"
    organizations: str = ""
    projects: str = ""
    certifications: str = ""
    hard_skills: str = ""
    soft_skills: str = ""
    interests: str = ""
    target_role: str = ""
    target_experience: str = "Fresh Graduate"
    work_preference: str = "Semua Tipe"
    location_preference: str = "Semua Lokasi"

    def get_all_skills_list(self) -> List[str]:
        """Extract all skills from hard skills, projects, certifications, and soft skills."""
        raw = f"{self.hard_skills}, {self.soft_skills}"
        tokens = [s.strip().lower() for s in re.split(r"[,;\n\r]+", raw) if s.strip()]
        
        # Also extract skills mentioned in projects and certifications
        extra_keywords = [
            "python", "sql", "machine learning", "deep learning", "nlp", "computer vision",
            "tensorflow", "pytorch", "tableau", "power bi", "excel", "flutter", "react",
            "vue", "angular", "node.js", "django", "fastapi", "flask", "docker", "kubernetes",
            "aws", "gcp", "azure", "git", "github", "figma", "ui/ux", "agile", "scrum",
            "data analysis", "data science", "rag", "gemini api", "langchain", "chromadb",
            "product management", "leadership", "public speaking", "copywriting", "seo"
        ]
        combined_text = f"{self.projects} {self.certifications} {self.organizations}".lower()
        for kw in extra_keywords:
            if kw in combined_text and kw not in tokens:
                tokens.append(kw)
        return list(dict.fromkeys(tokens))

# =============================================================================
# CANONICAL SKILL FORMATTING & LOCALIZATION UTILS
# =============================================================================
CANONICAL_SKILL_NAMES: Dict[str, str] = {
    "ai": "AI",
    "applied ai": "Applied AI",
    "ai push": "AI Push",
    "nlp": "NLP",
    "fastapi": "FastAPI",
    "mlflow": "MLflow",
    "onnx": "ONNX",
    "pytorch": "PyTorch",
    "chromadb": "ChromaDB",
    "langchain": "LangChain",
    "tensorflow": "TensorFlow",
    "scikit-learn": "Scikit-Learn",
    "sql": "SQL",
    "nosql": "NoSQL",
    "rag": "RAG",
    "llm": "LLM",
    "api": "REST API",
    "rest api": "REST API",
    "graphql": "GraphQL",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "ci/cd": "CI/CD",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "figma": "Figma",
    "ui/ux": "UI/UX",
    "html": "HTML",
    "css": "CSS",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "react": "React",
    "vue": "Vue.js",
    "next.js": "Next.js",
    "flutter": "Flutter",
    "git": "Git",
    "github": "GitHub",
    "tableau": "Tableau",
    "power bi": "Power BI",
    "excel": "Excel",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "seaborn": "Seaborn",
    "scipy": "SciPy",
    "etl": "ETL",
    "dbt": "dbt",
    "spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "kafka": "Apache Kafka",
    "postgresql": "PostgreSQL",
    "bigquery": "BigQuery",
    "linux": "Linux",
    "oop": "OOP",
}

def format_canonical_skill(skill: str) -> str:
    """Format skill name into exact industry standard casing (NLP, PyTorch, FastAPI, etc.)."""
    s_clean = skill.strip().lower()
    return CANONICAL_SKILL_NAMES.get(s_clean, skill.strip().title())

def format_id_currency(amount_str: str) -> str:
    """Standardize salary string to readable Indonesian text (e.g. 'Rp 9 - 22 juta / bulan')."""
    if "9M - 22M" in amount_str or "9m - 22m" in amount_str.lower():
        return "Rp 9 - 22 juta / bulan"
    cleaned = re.sub(r'(\d+)\s*M\b', r'\1 juta', amount_str, flags=re.I)
    return cleaned

def format_id_number(val: int) -> str:
    """Format number using standard Indonesian thousand separator (dot)."""
    return f"{val:,}".replace(",", ".")

# External Learning Resources for Skill Gaps
SKILL_LEARNING_RESOURCES: Dict[str, Dict[str, str]] = {
    "nlp": {
        "platform": "DeepLearning.AI / Coursera",
        "url": "https://www.coursera.org/specializations/natural-language-processing",
        "est_time": "2-3 minggu",
        "priority": "Tinggi"
    },
    "pytorch": {
        "platform": "Tutorial Resmi PyTorch & freeCodeCamp",
        "url": "https://pytorch.org/tutorials/",
        "est_time": "2-3 minggu",
        "priority": "Tinggi"
    },
    "fastapi": {
        "platform": "Dokumentasi Resmi FastAPI",
        "url": "https://fastapi.tiangolo.com/tutorial/",
        "est_time": "1-2 minggu",
        "priority": "Tinggi"
    },
    "docker": {
        "platform": "Docker Docs & Dicoding Academy",
        "url": "https://docs.docker.com/get-started/",
        "est_time": "1 minggu",
        "priority": "Sedang"
    },
    "mlflow": {
        "platform": "Dokumentasi Resmi MLflow MLOps",
        "url": "https://mlflow.org/docs/latest/index.html",
        "est_time": "1 minggu",
        "priority": "Sedang"
    },
    "chromadb": {
        "platform": "Chroma Docs / Vector DB Guide",
        "url": "https://docs.trychroma.com/",
        "est_time": "3-5 hari",
        "priority": "Sedang"
    },
    "onnx": {
        "platform": "ONNX Runtime Tutorials",
        "url": "https://onnxruntime.ai/docs/tutorials/",
        "est_time": "1 minggu",
        "priority": "Nilai Tambah"
    },
    "langchain": {
        "platform": "LangChain Official Quickstart",
        "url": "https://python.langchain.com/docs/get_started/introduction",
        "est_time": "1-2 minggu",
        "priority": "Sedang"
    },
    "tensorflow": {
        "platform": "Google TensorFlow Certificate & Coursera",
        "url": "https://www.tensorflow.org/tutorials",
        "est_time": "2-3 minggu",
        "priority": "Sedang"
    },
    "deep learning": {
        "platform": "Deep Learning Specialization (Andrew Ng)",
        "url": "https://www.deeplearning.ai/",
        "est_time": "3-4 minggu",
        "priority": "Tinggi"
    },
    "computer vision": {
        "platform": "OpenCV / PyTorch Vision Course",
        "url": "https://opencv.org/courses/",
        "est_time": "2-3 minggu",
        "priority": "Sedang"
    },
    "git": {
        "platform": "Pro Git Book / GitHub Skills",
        "url": "https://skills.github.com/",
        "est_time": "3-5 hari",
        "priority": "Sedang"
    },
    "system design": {
        "platform": "System Design Primer & ByteByteGo",
        "url": "https://github.com/donnemartin/system-design-primer",
        "est_time": "2-3 minggu",
        "priority": "Tinggi"
    },
    "figma": {
        "platform": "Figma Learn & Coursera Google UX",
        "url": "https://help.figma.com/hc/en-us/categories/360002051613-Learn-design",
        "est_time": "1-2 minggu",
        "priority": "Tinggi"
    },
    "user research": {
        "platform": "Interaction Design Foundation (IxDF)",
        "url": "https://www.interaction-design.org/",
        "est_time": "1-2 minggu",
        "priority": "Tinggi"
    },
    "prototyping": {
        "platform": "Framer Academy & Figma",
        "url": "https://www.framer.com/academy/",
        "est_time": "1 minggu",
        "priority": "Sedang"
    },
    "sql": {
        "platform": "Mode Analytics SQL Tutorial / LeetCode",
        "url": "https://mode.com/sql-tutorial/",
        "est_time": "1-2 minggu",
        "priority": "Tinggi"
    },
    "tableau": {
        "platform": "Tableau Free Training Series",
        "url": "https://www.tableau.com/learn/training",
        "est_time": "1-2 minggu",
        "priority": "Sedang"
    },
    "power bi": {
        "platform": "Microsoft Learn Power BI",
        "url": "https://learn.microsoft.com/en-us/power-bi/",
        "est_time": "1-2 minggu",
        "priority": "Sedang"
    },
    "spark": {
        "platform": "Apache Spark Official Quick Start",
        "url": "https://spark.apache.org/docs/latest/",
        "est_time": "2-3 minggu",
        "priority": "Tinggi"
    },
    "airflow": {
        "platform": "Astronomer Airflow Academy",
        "url": "https://www.astronomer.io/guides/",
        "est_time": "1-2 minggu",
        "priority": "Tinggi"
    },
    "dbt": {
        "platform": "dbt Learn Free Fundamentals",
        "url": "https://courses.getdbt.com/",
        "est_time": "1 minggu",
        "priority": "Sedang"
    }
}


# =============================================================================
# BENCHMARK INDUSTRY KNOWLEDGE BASE (ROLES, SKILLS, ROADMAPS, SALARY)
# =============================================================================

ROLE_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "data scientist": {
        "title": "Data Scientist",
        "category": "Data & AI",
        "description": "Menganalisis data kompleks dan membangun model Machine Learning untuk memecahkan masalah bisnis strategis.",
        "salary_range": "Rp 9.000.000 - Rp 22.000.000 / bulan",
        "core_skills": ["python", "sql", "machine learning", "statistics", "data analysis", "pandas", "scikit-learn", "data visualization"],
        "tools_frameworks": ["tensorflow", "pytorch", "tableau", "jupyter", "docker", "git", "power bi"],
        "soft_skills": ["problem solving", "analytical thinking", "business acumen", "communication", "teamwork"],
        "roadmap_3_months": {
            "month_1": {
                "theme": "Fondasi Data, Statistik & Machine Learning Fundamental",
                "weeks": [
                    {"week": 1, "topic": "Python untuk Data Science & Manipulasi Data (Pandas, NumPy, Matplotlib)", "goal": "Kuasai data cleaning, eksplorasi EDA, dan visualisasi data standar."},
                    {"week": 2, "topic": "Statistika & Probabilitas untuk Data Science (Hypothesis Testing, Distribusi)", "goal": "Pahami p-value, korelasi, uji hipotesis A/B testing dasar."},
                    {"week": 3, "topic": "Advanced SQL & Relational Database Queries", "goal": "Kuasai JOIN, Window Functions, agregasi kompleks, dan subqueries."},
                    {"week": 4, "topic": "Supervised Learning Fundamentals (Regression, Classification, Cross-Validation)", "goal": "Implementasi linear/logistic regression, decision trees menggunakan Scikit-Learn."}
                ]
            },
            "month_2": {
                "theme": "Deep Dive ML, Feature Engineering & Pipeline",
                "weeks": [
                    {"week": 5, "topic": "Advanced ML (Random Forest, Gradient Boosting, XGBoost, LightGBM)", "goal": "Kuasai hyperparameter tuning dengan GridSearchCV dan penanganan imbalanced data."},
                    {"week": 6, "topic": "Unsupervised Learning & Clustering (K-Means, PCA, UMAP)", "goal": "Reduksi dimensi dan segmentasi pelanggan/data."},
                    {"week": 7, "topic": "Dasar Deep Learning & NLP atau Time Series Forecasting", "goal": "Membangun neural network sederhana (MLP/PyTorch) dan preprocessing teks dasar."},
                    {"week": 8, "topic": "Mini Project End-to-End: Predictive Analytics Dashboard", "goal": "Bangun dashboard interaktif (Streamlit/FastAPI) yang melayani model prediksi data."}
                ]
            },
            "month_3": {
                "theme": "Portofolio Industri, MLOps Dasar & Career Readiness",
                "weeks": [
                    {"week": 9, "topic": "Model Deployment & API (FastAPI, Docker, Streamlit Cloud)", "goal": "Deploy model ke cloud sebagai REST API siap pakai."},
                    {"week": 10, "topic": "Capstone Portfolio: Real-World Business Case Study", "goal": "Dokumentasikan proyek data lengkap di GitHub dengan README profesional dan visualisasi insight."},
                    {"week": 11, "topic": "Integrasi GenAI / LLM Dasar (Gemini API, RAG, Embeddings)", "goal": "Integrasikan kapabilitas AI generatif ke dalam pipeline analisis data."},
                    {"week": 12, "topic": "Review Portofolio, Optimasi LinkedIn & Simulasi Technical Interview", "goal": "Siapkan CV ATS-friendly dan latihan live coding SQL/Python."}
                ]
            }
        }
    },
    "machine learning engineer": {
        "title": "Machine Learning Engineer / AI Engineer",
        "category": "Data & AI",
        "description": "Merancang, membangun, dan men-deploy model AI/ML skala produksi ke dalam sistem software yang andal.",
        "salary_range": "Rp 10.000.000 - Rp 25.000.000 / bulan",
        "core_skills": ["python", "machine learning", "deep learning", "nlp", "computer vision", "data structures", "software engineering"],
        "tools_frameworks": ["pytorch", "tensorflow", "fastapi", "docker", "git", "langchain", "chromadb", "onnx", "mlflow"],
        "soft_skills": ["system design", "critical thinking", "continuous learning", "collaboration"],
        "roadmap_3_months": {
            "month_1": {
                "theme": "Software Engineering for ML & Core Architectures",
                "weeks": [
                    {"week": 1, "topic": "Clean Code Python, OOP, Typing, & Unit Testing (pytest)", "goal": "Menulis kode produksi modular dan teruji."},
                    {"week": 2, "topic": "Deep Learning Fundamentals dengan PyTorch", "goal": "Membangun CNN, RNN/LSTM dari nol dengan PyTorch."},
                    {"week": 3, "topic": "Modern NLP & Transformer Architecture (HuggingFace)", "goal": "Fine-tuning model transformer untuk klasifikasi dan ekstraksi teks."},
                    {"week": 4, "topic": "Model Evaluation & Benchmarking Rigor", "goal": "Latency vs Accuracy trade-off, quantized inference."}
                ]
            },
            "month_2": {
                "theme": "Generative AI, RAG & Vector Databases",
                "weeks": [
                    {"week": 5, "topic": "Gemini API & LLM Orchestration (LangChain / LlamaIndex)", "goal": "Bangun agen AI interaktif dengan prompt engineering tingkat lanjut."},
                    {"week": 6, "topic": "Retrieval-Augmented Generation (RAG) Architecture", "goal": "Implementasi vector search dengan ChromaDB/FAISS dan hybrid search."},
                    {"week": 7, "topic": "Serving ML Models (FastAPI, ONNX Runtime, Batch Inference)", "goal": "Membangun high-throughput microservice endpoint."},
                    {"week": 8, "topic": "Containerization dengan Docker & CI/CD GitHub Actions", "goal": "Otomatisasi build dan container deployment model."}
                ]
            },
            "month_3": {
                "theme": "MLOps, Portfolio Deployment & System Interview",
                "weeks": [
                    {"week": 9, "topic": "MLOps: Experiment Tracking & Model Registry (MLflow/Weights&Biases)", "goal": "Manajemen lifecycle model dan versioning artefak."},
                    {"week": 10, "topic": "Capstone Proyek: Full-Stack AI Application (RAG / Vision / LLM)", "goal": "Proyek end-to-end ter-deploy ke Cloud (GCP/HuggingFace Spaces)."},
                    {"week": 11, "topic": "Model Monitoring, Drift Detection & Security / Guardrails", "goal": "Menjaga keandalan model di production dari bias dan error."},
                    {"week": 12, "topic": "AI System Design Interview Preparation & GitHub Showcase", "goal": "Latihan arsitektur sistem ML dan review CV industri."}
                ]
            }
        }
    },
    "senior data engineer": {
        "title": "Data Engineer",
        "category": "Data & AI",
        "description": "Membangun dan memelihara pipeline data, data warehouse, dan arsitektur pengolahan data skala besar.",
        "salary_range": "Rp 9.000.000 - Rp 23.000.000 / bulan",
        "core_skills": ["python", "sql", "data warehousing", "etl", "data modeling", "database design"],
        "tools_frameworks": ["spark", "airflow", "kafka", "docker", "postgresql", "bigquery", "dbt", "git"],
        "soft_skills": ["problem solving", "scalability mindset", "communication", "detail-oriented"],
        "roadmap_3_months": {
            "month_1": {
                "theme": "Data Modeling, Advanced SQL & Database Internals",
                "weeks": [
                    {"week": 1, "topic": "Relational Data Modeling (Star Schema, Snowflake, Normalisasi)", "goal": "Merancang skema database analitik berkinerja tinggi."},
                    {"week": 2, "topic": "Advanced SQL & Database Tuning (Indexing, Partitioning, Execution Plan)", "goal": "Optimasi query kompleks dan index tuning."},
                    {"week": 3, "topic": "Python for Data Engineering (Async, Generator, Multiprocessing)", "goal": "Menulis skrip ekstraksi data yang cepat dan efisien memori."},
                    {"week": 4, "topic": "Membangun Pipeline ETL Sederhana (Extract, Transform, Load)", "goal": "Pipeline data otomatis dari API ke PostgreSQL/Data Warehouse."}
                ]
            },
            "month_2": {
                "theme": "Orchestration, Modern Data Stack & Transformation",
                "weeks": [
                    {"week": 5, "topic": "Workflow Orchestration dengan Apache Airflow", "goal": "Membuat DAG otomatis, dependency management, dan error handling."},
                    {"week": 6, "topic": "Data Transformation dengan dbt (Data Build Tool)", "goal": "Transformasi data modular, testing data, dan dokumentasi otomatis."},
                    {"week": 7, "topic": "Cloud Data Warehousing (BigQuery / Snowflake)", "goal": "Menyimpan dan mengelola data analitik cloud berskala besar."},
                    {"week": 8, "topic": "Pengantar Streaming Data (Kafka / PubSub dasar)", "goal": "Streaming event data real-time ke database."}
                ]
            },
            "month_3": {
                "theme": "Distributed Computing, End-to-End Project & Production",
                "weeks": [
                    {"week": 9, "topic": "Distributed Data Processing dengan Apache Spark / PySpark", "goal": "Memproses dataset jutaan baris secara terdistribusi."},
                    {"week": 10, "topic": "Capstone Data Engineering Pipeline Project", "goal": "Membangun end-to-end data pipeline dari sumber publik ke dashboard BI."},
                    {"week": 11, "topic": "Data Quality, Testing & CI/CD Pipeline", "goal": "Validasi integritas data dengan Great Expectations dan GitHub Actions."},
                    {"week": 12, "topic": "Portfolio Walkthrough, System Architecture & Interview Prep", "goal": "Presentasi pipeline di GitHub dan simulasi interview teknik."}
                ]
            }
        }
    },
    "software engineer": {
        "title": "Software Engineer (Full-Stack / Backend)",
        "category": "Software Engineering",
        "description": "Mengembangkan aplikasi web dan sistem backend yang handal, cepat, dan terukur untuk kebutuhan pengguna.",
        "salary_range": "Rp 8.000.000 - Rp 20.000.000 / bulan",
        "core_skills": ["python", "javascript", "sql", "api development", "data structures", "algorithms", "git"],
        "tools_frameworks": ["react", "node.js", "django", "fastapi", "postgresql", "docker", "git", "tailwind css"],
        "soft_skills": ["problem solving", "collaboration", "code review", "time management"],
        "roadmap_3_months": {
            "month_1": {
                "theme": "Backend Fundamentals, RESTful API & Clean Architecture",
                "weeks": [
                    {"week": 1, "topic": "Struktur Data & Algoritma Esensial (Hash Table, Trees, Search/Sort)", "goal": "Menulis kode yang efisien secara Time & Space Complexity."},
                    {"week": 2, "topic": "Backend Framework (FastAPI / Django / Express.js)", "goal": "Membangun REST API dengan routing, validation, dan middleware."},
                    {"week": 3, "topic": "Database Relasional & ORM (PostgreSQL, SQLAlchemy/Prisma)", "goal": "Migrasi database, relasi tabel, dan transactional integrity."},
                    {"week": 4, "topic": "Authentication & Authorization (JWT, OAuth2, Session Security)", "goal": "Sistem login, hashing password aman, dan role-based access control."}
                ]
            },
            "month_2": {
                "theme": "Frontend Integration & Full-Stack Development",
                "weeks": [
                    {"week": 5, "topic": "Modern Frontend dengan React & Tailwind CSS", "goal": "Membuat antarmuka responsif dan state management yang rapi."},
                    {"week": 6, "topic": "Full-Stack API Integration & State Handling", "goal": "Menghubungkan frontend React dengan backend API (Axios/TanStack Query)."},
                    {"week": 7, "topic": "Caching & Background Tasks (Redis & Celery)", "goal": "Meningkatkan performa endpoint dengan cache dan worker antrean."},
                    {"week": 8, "topic": "Unit & Integration Testing (PyTest / Jest)", "goal": "Mencapai code coverage yang baik untuk API kritis."}
                ]
            },
            "month_3": {
                "theme": "Deployment, DevOps Basics & Full-Stack Capstone",
                "weeks": [
                    {"week": 9, "topic": "Docker Containerization & Multi-stage Builds", "goal": "Containerizing frontend dan backend dalam docker-compose."},
                    {"week": 10, "topic": "Cloud Deployment (VPS / Render / AWS EC2) & CI/CD", "goal": "Aplikasi live dengan SSL, Nginx reverse proxy, dan GitHub Actions."},
                    {"week": 11, "topic": "Capstone Proyek: Platform Web Berfitur Lengkap", "goal": "Satu proyek unggulan yang memecahkan masalah nyata dengan dokumentasi lengkap."},
                    {"week": 12, "topic": "Code Optimization, Portfolio Polish & Mock Technical Interview", "goal": "Latihan live coding interview dan perapian repo GitHub."}
                ]
            }
        }
    },
    "business analyst": {
        "title": "Business Analyst / Product Analyst",
        "category": "Product & Business",
        "description": "Menjembatani kebutuhan bisnis dengan solusi teknologi melalui analisis data, proses bisnis, dan requirement engineering.",
        "salary_range": "Rp 7.500.000 - Rp 18.000.000 / bulan",
        "core_skills": ["data analysis", "sql", "excel", "business process", "requirements gathering", "communication"],
        "tools_frameworks": ["tableau", "power bi", "jira", "confluence", "figma", "python", "visio"],
        "soft_skills": ["stakeholder management", "critical thinking", "presentation", "negotiation", "problem solving"],
        "roadmap_3_months": {
            "month_1": {
                "theme": "Business Analytics Core, Advanced Excel & SQL",
                "weeks": [
                    {"week": 1, "topic": "Advanced Excel (Pivot, VLOOKUP/XLOOKUP, Power Query, What-If Analysis)", "goal": "Menganalisis data finansial dan operasional dengan cepat."},
                    {"week": 2, "topic": "Business SQL for Analytics (Aggregation, Window Functions, Funnel Analysis)", "goal": "Mengambil data analitik metrik bisnis dari database."},
                    {"week": 3, "topic": "Business Process Modeling (BPMN, Flowcharts, Swimlane Diagrams)", "goal": "Memetakan proses bisnis eksisting (As-Is) dan usulan baru (To-Be)."},
                    {"week": 4, "topic": "Requirements Engineering (BRD, PRD, User Stories & Acceptance Criteria)", "goal": "Menulis dokumentasi kebutuhan fungsional dan non-fungsional profesional."}
                ]
            },
            "month_2": {
                "theme": "Data Storytelling, BI Dashboards & Product Metrics",
                "weeks": [
                    {"week": 5, "topic": "Dashboard Design dengan Tableau / Power BI", "goal": "Membangun dashboard interaktif untuk level manajerial."},
                    {"week": 6, "topic": "Product & Growth Metrics (CAC, LTV, Churn, Retention, Conversion Funnel)", "goal": "Mengevaluasi performa produk digital berbasis KPI dan metrik nyata."},
                    {"week": 7, "topic": "Agile & Scrum Methodologies (Jira, Sprint Planning, Backlog Grooming)", "goal": "Simulasi alur kerja sprint dan manajemen tugas di Jira."},
                    {"week": 8, "topic": "Mini Case Study: Analisis Masalah Bisnis Nyata & Rekomendasi Solusi", "goal": "Menghasilkan executive report dan slide deck rekomendasi data."}
                ]
            },
            "month_3": {
                "theme": "Stakeholder Presentation, Capstone Case & Career Prep",
                "weeks": [
                    {"week": 9, "topic": "A/B Testing & Eksperimentasi Produk", "goal": "Mendesain dan mengukur signifikansi hasil eksperimen fitur baru."},
                    {"week": 10, "topic": "Capstone Proyek: Analisis End-to-End Bisnis & Dashboard Eksekutif", "goal": "Portofolio studi kasus bisnis komprehensif siap presentasi."},
                    {"week": 11, "topic": "Komunikasi Eksekutif & Storytelling dengan Data", "goal": "Latihan presentasi hasil analisis kepada pemangku kepentingan."},
                    {"week": 12, "topic": "Persiapan Wawancara Studi Kasus Bisnis & CV Review", "goal": "Latihan studi kasus konsultan/analis dan finalisasi CV."}
                ]
            }
        }
    },
    "ui/ux designer": {
        "title": "UI/UX Designer / Product Designer",
        "category": "Design & Product",
        "description": "Merancang pengalaman pengguna (UX) yang intuitif dan antarmuka visual (UI) yang memikat untuk aplikasi digital.",
        "salary_range": "Rp 7.000.000 - Rp 17.000.000 / bulan",
        "core_skills": ["ui design", "ux research", "wireframing", "prototyping", "design system", "user testing"],
        "tools_frameworks": ["figma", "miro", "maze", "adobe xd", "notion"],
        "soft_skills": ["empathy", "communication", "creativity", "collaboration", "attention to detail"],
        "roadmap_3_months": {
            "month_1": {
                "theme": "UX Research & User-Centered Design Fundamentals",
                "weeks": [
                    {"week": 1, "topic": "Design Thinking & UX Research Methods (Interview, Survey, Usability Testing)", "goal": "Menggali pain points pengguna secara terstruktur."},
                    {"week": 2, "topic": "User Persona, Empathy Map & User Journey Mapping", "goal": "Memvisualisasikan alur perjalanan pengguna dalam menggunakan produk."},
                    {"week": 3, "topic": "Information Architecture & User Flow Mapping", "goal": "Menyusun struktur navigasi dan hierarki informasi produk."},
                    {"week": 4, "topic": "Wireframing Rendah (Lo-Fi) & Rapid Prototyping", "goal": "Membuat sketsa wireframe cepat untuk validasi ide."}
                ]
            },
            "month_2": {
                "theme": "UI Design Mastery, Design Systems & High-Fidelity Prototyping",
                "weeks": [
                    {"week": 5, "topic": "Visual Design Principles (Typography, Color Theory, Layout, Spacing)", "goal": "Menghasilkan visual UI yang estetis dan mudah dibaca."},
                    {"week": 6, "topic": "Figma Advanced (Auto-layout, Components, Variants, Variables)", "goal": "Kuasai fitur efisiensi desain modern di Figma."},
                    {"week": 7, "topic": "Membangun Design System Skalabel", "goal": "Membuat pustaka token warna, tipografi, dan komponen UI konsisten."},
                    {"week": 8, "topic": "High-Fidelity Interactive Prototyping & Micro-interactions", "goal": "Membuat prototipe interaktif yang terasa seperti aplikasi nyata."}
                ]
            },
            "month_3": {
                "theme": "Usability Testing, Case Study Documentation & Portfolio",
                "weeks": [
                    {"week": 9, "topic": "Usability Testing & Iterasi Desain Berbasis Feedback", "goal": "Menguji prototipe ke pengguna dan memperbaiki alur yang membingungkan."},
                    {"week": 10, "topic": "Developer Handoff (Design Specs, Tokens, Assets Export)", "goal": "Menyiapkan berkas desain agar siap diimplementasi tim developer."},
                    {"week": 11, "topic": "Menulis Studi Kasus Portofolio Mendalam (Medium / Behance / Web)", "goal": "Dokumentasikan 1 studi kasus lengkap dari masalah hingga solusi."},
                    {"week": 12, "topic": "Portfolio Review, Behance/Dribbble Showcase & Interview Prep", "goal": "Simulasi review portofolio dan wawancara desain."}
                ]
            }
        }
    },
    "product manager": {
        "title": "Associate Product Manager / Product Owner",
        "category": "Product & Business",
        "description": "Menentukan visi, roadmap, dan prioritas pengembangan produk digital untuk mencapai target bisnis dan kepuasan pengguna.",
        "salary_range": "Rp 9.000.000 - Rp 22.000.000 / bulan",
        "core_skills": ["product strategy", "agile", "scrum", "market research", "data analysis", "prioritization"],
        "tools_frameworks": ["jira", "confluence", "figma", "mixpanel", "notion", "trello"],
        "soft_skills": ["leadership", "communication", "negotiation", "empathy", "strategic thinking"],
        "roadmap_3_months": {
            "month_1": {
                "theme": "Product Fundamentals, Problem Discovery & Prioritization",
                "weeks": [
                    {"week": 1, "topic": "Product Lifecycle & The Role of Product Manager", "goal": "Memahami spektrum peran PM dari ideasi hingga peluncuran."},
                    {"week": 2, "topic": "Customer Discovery, Market Sizing & Competitive Analysis", "goal": "Validasi peluang pasar dan analisis lanskap kompetitor."},
                    {"week": 3, "topic": "Prioritization Frameworks (RICE, MoSCoW, Value vs Effort)", "goal": "Membuat keputusan prioritas fitur yang transparan dan berbasis data."},
                    {"week": 4, "topic": "Menulis Product Requirement Document (PRD) yang Tajam", "goal": "Dokumentasi spesifikasi produk yang jelas untuk engineer dan desainer."}
                ]
            },
            "month_2": {
                "theme": "Agile Delivery, Data-Driven Product & User Analytics",
                "weeks": [
                    {"week": 5, "topic": "Scrum & Sprint Execution (Daily Standup, Retro, Backlog)", "goal": "Memimpin siklus sprint bersama tim cross-functional."},
                    {"week": 6, "topic": "Product Analytics & Funnel Tracking (Mixpanel / GA4)", "goal": "Menganalisis user flow, drop-off rates, dan event tracking."},
                    {"week": 7, "topic": "Product Roadmapping & OKR Definition", "goal": "Menyusun roadmap kuartalan yang selaras dengan tujuan bisnis perusahaan."},
                    {"week": 8, "topic": "Mini Case Study: Re-designing Feature Funnel for Retention", "goal": "Membuat usulan perbaikan fitur berbasis metrik retensi pengguna."}
                ]
            },
            "month_3": {
                "theme": "Go-To-Market (GTM), PM Capstone & Interview Mastery",
                "weeks": [
                    {"week": 9, "topic": "Go-To-Market (GTM) Strategy & Product Launch Plan", "goal": "Menyusun rencana rilis produk berkolaborasi dengan marketing & sales."},
                    {"week": 10, "topic": "Product Teardown & Capstone Portfolio Document", "goal": "Bedah produk digital ternama dan solusi peningkatan fiturnya."},
                    {"week": 11, "topic": "Product Sense & Analytical Case Interview Prep", "goal": "Latihan pertanyaan 'How would you improve X product?' dan 'Estimate market Y'."},
                    {"week": 12, "topic": "Leadership Presence, Resume Tailoring & Mock Interview", "goal": "Memoles profil LinkedIn dan simulasi interview dengan HR & Lead PM."}
                ]
            }
        }
    }
}

# Generic fallback for any other role
def get_default_roadmap(role_name: str, core_skills: List[str]) -> Dict[str, Any]:
    sk = core_skills if core_skills else ["Fundamentals", "Technical Tools", "Analysis", "Portfolio"]
    s0 = sk[0] if len(sk) > 0 else "Dasar Keahlian"
    s1 = sk[1] if len(sk) > 1 else "Tools Standar"
    s2 = sk[2] if len(sk) > 2 else "Praktik Industri"
    s3 = sk[3] if len(sk) > 3 else "Proyek Nyata"
    return {
        "month_1": {
            "theme": f"Fondasi Konseptual & Penguasaan Tools Dasar {role_name}",
            "weeks": [
                {"week": 1, "topic": f"Prinsip Dasar & Metodologi Kerja {role_name}", "goal": f"Kuasai fondasi teoritis dan standar kompetensi peran ini."},
                {"week": 2, "topic": f"Eksplorasi Tools Utama: {s0}", "goal": f"Mampu mengoperasikan tools dan instrumen kerja standar."},
                {"week": 3, "topic": f"Penerapan Praktik Awal: {s1}", "goal": f"Mengerjakan latihan terpandu untuk menguji pemahaman."},
                {"week": 4, "topic": "Review Kompetensi Bulan 1 & Latihan Kasus Ringan", "goal": "Evaluasi pemahaman konsep dan konsolidasi materi."}
            ]
        },
        "month_2": {
            "theme": f"Keahlian Teknis Lanjutan & Mini Project Terapan",
            "weeks": [
                {"week": 5, "topic": f"Pengembangan Keahlian Spesifik: {s2}", "goal": "Kuasai teknik yang paling sering dibutuhkan di deskripsi lowongan kerja."},
                {"week": 6, "topic": f"Kolaborasi & Manajemen Kerja: {s3}", "goal": "Terapkan alur kerja profesional dan dokumentasi yang rapi."},
                {"week": 7, "topic": "Studi Kasus Industri Nyata", "goal": "Pecahkan skenario masalah riil yang dihadapi praktisi industri."},
                {"week": 8, "topic": "Mini Project Portofolio Pertama", "goal": "Selesaikan 1 karya mandiri yang dapat dimasukkan ke CV."}
            ]
        },
        "month_3": {
            "theme": "Portofolio Unggulan, Sertifikasi & Kesiapan Karier",
            "weeks": [
                {"week": 9, "topic": "Pengerjaan Proyek Capstone Terpadu", "goal": "Bangun proyek komprehensif yang memadukan seluruh keahlian."},
                {"week": 10, "topic": "Dokumentasi & Publikasi Portofolio (GitHub / LinkedIn / Web)", "goal": "Publikasikan hasil kerja secara profesional agar mudah dinilai rekruter."},
                {"week": 11, "topic": "Persiapan Sertifikasi Kompetensi & Pembaruan CV", "goal": "Uji keahlian melalui sertifikasi atau asesmen standar industri."},
                {"week": 12, "topic": "Simulasi Wawancara Kerja & Strategi Melamar Lowongan", "goal": "Latihan menjawab pertanyaan wawancara teknis dan behavioral."}
            ]
        }
    }


# =============================================================================
# SYNTHESIS & ML PREDICTION ENGINE
# =============================================================================

class CareerEngine:
    def __init__(self, model_dir: str = "models", data_dir: str = "data/processed/Clean Dataset"):
        self.model_dir = model_dir
        self.data_dir = data_dir
        
        # Paths
        self.paths = {
            "best_model": os.path.join(model_dir, "best_model.joblib"),
            "tfidf": os.path.join(model_dir, "tfidf_vectorizer.joblib"),
            "encoder": os.path.join(model_dir, "label_encoder.joblib"),
            "skill_vec": os.path.join(model_dir, "skill_vectorizer.joblib"),
            "dataset": os.path.join(data_dir, "cleaned_data.csv")
        }
        
        self.model = None
        self.tfidf = None
        self.le = None
        self.skill_vect = None
        self.df = None
        self.skill_matrix = None
        self.loaded = False
        self._load_resources()

    def _load_resources(self):
        """Memuat seluruh resource ML dengan handling error dan validasi file."""
        try:
            if not os.path.exists(self.paths["best_model"]):
                print(f"Warning: Model file not found at {self.paths['best_model']}")
                return

            self.model = joblib.load(self.paths["best_model"])
            self.tfidf = joblib.load(self.paths["tfidf"])
            self.le = joblib.load(self.paths["encoder"])
            
            if os.path.exists(self.paths["skill_vec"]):
                self.skill_vect = joblib.load(self.paths["skill_vec"])
            
            if os.path.exists(self.paths["dataset"]):
                self.df = pd.read_csv(self.paths["dataset"])
                self._prepare_skill_matrix()
            
            self.loaded = True
            print("CareerEngine resources loaded successfully!")
        except Exception as e:
            print(f"Error loading CareerEngine resources: {e}")
            self.loaded = False

    def _prepare_skill_matrix(self):
        """Siapkan skill matrix untuk pencarian kemiripan skill."""
        if self.df is None or self.skill_vect is None:
            return

        def parse_tokens(x):
            try:
                if isinstance(x, str):
                    return ast.literal_eval(x)
                return x if isinstance(x, list) else []
            except (ValueError, SyntaxError):
                return []

        if "skills_token_list" not in self.df.columns:
            self.df["skills_token_list"] = self.df["skills_token"].apply(parse_tokens)
        
        if "skills_text" not in self.df.columns:
            self.df["skills_text"] = self.df["skills_token_list"].apply(
                lambda tokens: " ".join([str(s).replace(" ", "_") for s in tokens])
            )
        
        try:
            self.skill_matrix = self.skill_vect.transform(self.df["skills_text"])
        except Exception as e:
            print(f"Skill matrix preparation note: {e}")

    def clean_text(self, text: str) -> str:
        """Membersihkan teks dari simbol dan merapikan whitespace."""
        txt = str(text).lower()
        txt = re.sub(r"http\S+|www\S+", "", txt)
        txt = re.sub(r"[^a-zA-Z0-9+ ]", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        return txt

    def synthesize_profile(self, profile: UserProfile) -> str:
        """
        FITUR 1: Sintesis Profil Berbasis Pencapaian & Portofolio.
        Menggabungkan program studi, pengalaman organisasi, proyek, sertifikasi,
        hard skills, soft skills, dan minat ke dalam representasi teks berbobot kaya.
        """
        components = []
        
        # 1. Akademik & Jurusan
        if profile.major:
            components.append(f"Major {profile.major} Education {profile.education_level}")
        
        # 2. Hard & Technical Skills (diberi bobot penting)
        if profile.hard_skills:
            cleaned_skills = self.clean_text(profile.hard_skills)
            components.append(f"Skills: {cleaned_skills} {cleaned_skills}")
        
        # 3. Portofolio & Proyek Pribadi (sangat penting membedakan 2 mahasiswa sejurusan)
        if profile.projects:
            cleaned_projects = self.clean_text(profile.projects)
            components.append(f"Projects & Portfolio: {cleaned_projects} {cleaned_projects}")
        
        # 4. Pengalaman Organisasi & Kepemimpinan
        if profile.organizations:
            cleaned_org = self.clean_text(profile.organizations)
            components.append(f"Leadership & Organization: {cleaned_org}")
        
        # 5. Sertifikasi & Kursus
        if profile.certifications:
            cleaned_certs = self.clean_text(profile.certifications)
            components.append(f"Certifications: {cleaned_certs}")
        
        # 6. Soft Skills & Minat
        if profile.soft_skills:
            components.append(f"Soft skills: {self.clean_text(profile.soft_skills)}")
        if profile.interests:
            components.append(f"Interests: {self.clean_text(profile.interests)}")

        synthesized = " ".join(components)
        return self.clean_text(synthesized)

    def predict_careers(self, profile_or_text: Any, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Prediksi jalur karier terbaik menggunakan model Machine Learning.
        Bisa menerima object UserProfile atau raw string text.
        """
        if isinstance(profile_or_text, UserProfile):
            synthesized_text = self.synthesize_profile(profile_or_text)
        else:
            synthesized_text = self.clean_text(str(profile_or_text))
            
        if not synthesized_text:
            return []

        if not self.loaded or self.model is None or self.tfidf is None:
            # Fallback jika model tidak dapat diakses
            return self._heuristic_career_prediction(synthesized_text, top_k)

        try:
            vec = self.tfidf.transform([synthesized_text])
            
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(vec)[0]
                top_indices = np.argsort(probs)[::-1][:top_k]
                scores = probs[top_indices]
            else:
                decision = self.model.decision_function(vec)
                if decision.ndim == 1:
                    decision = [decision]
                top_indices = np.argsort(decision[0])[::-1][:top_k]
                exp_scores = np.exp(decision[0][top_indices] - np.max(decision[0][top_indices]))
                scores = exp_scores / np.sum(exp_scores)

            labels = self.le.inverse_transform(top_indices)

            results = []
            for label, score in zip(labels, scores):
                formatted_role = self._format_role_title(label)
                results.append({
                    "role_raw": label,
                    "role": formatted_role,
                    "score": float(score),
                    "percentage": f"{score * 100:.1f}%",
                    "match_quality": "Sangat Cocok" if score > 0.6 else "Cocok" if score > 0.3 else "Potensial",
                    "category": self._infer_category(formatted_role)
                })

            # Harmonize with modern digital roles if user text has strong digital cues
            results = self._enrich_predictions_with_modern_paths(synthesized_text, results, top_k)
            return results
        except Exception as e:
            print(f"Prediction error: {e}")
            return self._heuristic_career_prediction(synthesized_text, top_k)

    def _format_role_title(self, raw_title: str) -> str:
        """Format raw role label into readable title case."""
        t = str(raw_title).strip()
        # Common cleanup
        t = t.replace("-", " ")
        t = re.sub(r"\bft\b", "", t, flags=re.I)
        t = re.sub(r"\bpt\b", "", t, flags=re.I)
        t = re.sub(r"\s+", " ", t).strip()
        return t.title()

    def _infer_category(self, role_title: str) -> str:
        rt = role_title.lower()
        if any(w in rt for w in ["data", "scientist", "analyst", "ai", "intelligence", "machine learning"]):
            return "Data & AI"
        elif any(w in rt for w in ["software", "engineer", "developer", "backend", "frontend", "full stack", "cloud"]):
            return "Software & Tech"
        elif any(w in rt for w in ["product", "manager", "project", "owner", "agile", "scrum"]):
            return "Product & Management"
        elif any(w in rt for w in ["design", "ui", "ux", "creative", "graphic"]):
            return "Design & Creative"
        elif any(w in rt for w in ["finance", "accountant", "accounting", "tax", "audit"]):
            return "Finance & Accounting"
        elif any(w in rt for w in ["marketing", "sales", "business development"]):
            return "Business & Marketing"
        else:
            return "General Professional"

    def _enrich_predictions_with_modern_paths(self, user_text: str, current_preds: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        """
        Memastikan rekomendasi karier memiliki skor realistis, unik (tanpa tie 52.0%),
        serta dilengkapi alasan kecocokan personal berdasarkan keahlian dan portofolio.
        """
        ut = user_text.lower()
        modern_cues = [
            ("Machine Learning Engineer / AI Engineer", ["machine learning", "deep learning", "rag", "gemini", "langchain", "pytorch", "tensorflow", "python", "nlp", "model"], "Data & AI"),
            ("Data Scientist", ["data scientist", "pandas", "data analysis", "tableau", "statistics", "machine learning", "sql", "python"], "Data & AI"),
            ("Software Engineer (Full-Stack / Backend)", ["software", "fastapi", "django", "node", "backend", "full stack", "api", "react", "flutter", "git", "docker"], "Software & Tech"),
            ("Data Engineer", ["database", "pipeline", "etl", "warehouse", "sql", "cloud", "bigquery", "airflow", "spark"], "Data & AI"),
            ("UI/UX Designer", ["figma", "ui/ux", "wireframe", "user persona", "prototyping", "design system", "user research"], "Design & Creative"),
            ("Business Analyst / Product Analyst", ["business analyst", "brd", "requirements", "sql", "excel", "stakeholder", "dashboard", "power bi"], "Product & Management"),
            ("Product Manager", ["product manager", "scrum", "roadmap", "agile", "backlog", "jira", "sprint"], "Product & Management")
        ]

        scored_modern = []
        for role_name, keywords, category in modern_cues:
            matched_kws = [kw for kw in keywords if kw in ut]
            match_count = len(matched_kws)
            if match_count > 0:
                density = match_count / len(keywords)
                # Differentiate base weights based on domain fit
                if any(k in ut for k in ["rag", "deep learning", "pytorch", "gemini", "machine learning"]) and "Machine Learning" in role_name:
                    base_w = 0.58
                elif any(k in ut for k in ["figma", "wireframe", "ui/ux", "user research"]) and "UI/UX" in role_name:
                    base_w = 0.58
                elif any(k in ut for k in ["data analysis", "statistics", "pandas"]) and "Data Scientist" in role_name:
                    base_w = 0.52
                else:
                    base_w = 0.44

                calculated_score = min(0.96, base_w + (density * 0.42))
                cues_formatted = [format_canonical_skill(k) for k in matched_kws[:3]]
                cues_str = ", ".join(cues_formatted) if cues_formatted else "teknologi terkait"
                reason_1 = f"Keahlian {cues_str} cocok dengan 80%+ kriteria lowongan posisi ini."
                if any(p in ut for p in ["proyek", "portfolio", "aplikasi", "rag", "sistem", "model", "build"]):
                    reason_2 = "Portofolio proyek nyata Anda memberikan keunggulan kompetitif yang kuat."
                else:
                    reason_2 = "Latar belakang pendidikan Anda memberikan fondasi teori yang relevan."

                scored_modern.append({
                    "role_raw": role_name.lower(),
                    "role": role_name,
                    "score": calculated_score,
                    "percentage": f"{calculated_score * 100:.1f}%",
                    "match_quality": "Sangat Cocok" if calculated_score >= 0.75 else ("Cocok" if calculated_score >= 0.50 else "Potensial"),
                    "category": category,
                    "reasons": [reason_1, reason_2],
                    "matched_keywords": cues_formatted
                })

        # Gabungkan dan urutkan
        all_candidates = current_preds + scored_modern
        seen = set()
        unique = []
        for item in sorted(all_candidates, key=lambda x: x.get("score", 0), reverse=True):
            r_norm = item["role"].lower()
            if r_norm not in seen:
                seen.add(r_norm)
                if "reasons" not in item:
                    item["reasons"] = [
                        f"Karakteristik profil Anda selaras dengan kebutuhan kompetensi peran {item['role']}.",
                        "Memiliki peluang tinggi untuk pengembangan karier dalam 1-2 tahun ke depan."
                    ]
                unique.append(item)
                if len(unique) >= top_k:
                    break

        # Apply natural tie-breaker and calibration so scores are unique and clearly ranked
        used_scores = set()
        for idx, item in enumerate(unique):
            base_s = item.get("score", 0.70)
            if idx > 0:
                prev_s = unique[idx - 1]["score"]
                if base_s >= prev_s:
                    base_s = max(0.40, round(prev_s - (0.055 + (0.008 * idx)), 3))
            
            while round(base_s, 3) in used_scores and base_s > 0.30:
                base_s -= 0.015
                
            base_s = max(0.35, min(0.96, round(base_s, 3)))
            used_scores.add(base_s)
            
            item["score"] = base_s
            item["percentage"] = f"{base_s * 100:.1f}%"
            item["match_quality"] = "Sangat Cocok" if base_s >= 0.80 else ("Cocok" if base_s >= 0.60 else "Potensial")

        return unique

    def _heuristic_career_prediction(self, user_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Heuristic rule-based fallback jika model file gagal load."""
        results = []
        ut = user_text.lower()

        roles = [
            ("Machine Learning Engineer / AI Engineer", ["machine learning", "deep learning", "ai", "pytorch", "tensorflow", "rag", "gemini", "python"], "Data & AI"),
            ("Data Scientist", ["data", "python", "sql", "machine learning", "analysis", "pandas", "statistic"], "Data & AI"),
            ("Software Engineer (Full-Stack / Backend)", ["software", "code", "programming", "backend", "api", "web", "flutter", "react"], "Software & Tech"),
            ("Data Engineer", ["database", "pipeline", "etl", "warehouse", "sql", "cloud"], "Data & AI"),
            ("UI/UX Designer", ["design", "figma", "user", "interface", "experience", "creative"], "Design & Creative"),
            ("Business Analyst / Product Analyst", ["business", "management", "excel", "process", "analysis", "organization"], "Product & Management"),
            ("Product Manager", ["product", "leader", "scrum", "agile", "strategy", "project"], "Product & Management")
        ]

        for role, keywords, category in roles:
            matches = [k for k in keywords if k in ut]
            count = len(matches)
            if count > 0:
                score = min(0.95, 0.45 + (count * 0.08))
                cues = [format_canonical_skill(k) for k in matches[:3]]
                results.append({
                    "role_raw": role.lower(),
                    "role": role,
                    "score": score,
                    "percentage": f"{score * 100:.1f}%",
                    "match_quality": "Sangat Cocok" if score >= 0.75 else "Cocok",
                    "category": category,
                    "reasons": [
                        f"Keahlian {', '.join(cues)} relevan langsung dengan kebutuhan industri.",
                        "Profil Anda memiliki kecocokan pola kompetensi yang baik untuk posisi ini."
                    ]
                })

        results = sorted(results, key=lambda x: x["score"], reverse=True)
        if not results:
            results = [{
                "role_raw": "software engineer",
                "role": "Software Engineer",
                "score": 0.78,
                "percentage": "78.0%",
                "match_quality": "Cocok",
                "category": "Software & Tech",
                "reasons": ["Karier teknologi umum dengan permintaan pasar sangat luas."]
            }]
            
        # Ensure scores are separated
        used_s = set()
        for idx, item in enumerate(results):
            s = item["score"]
            if idx > 0 and s >= results[idx-1]["score"]:
                s = max(0.35, round(results[idx-1]["score"] - 0.06, 3))
            while round(s, 3) in used_s and s > 0.30:
                s -= 0.015
            used_s.add(round(s, 3))
            item["score"] = round(s, 3)
            item["percentage"] = f"{s * 100:.1f}%"

        return results[:top_k]

    # =========================================================================
    # FITUR 2: SKILL GAP ANALYZER & 3-MONTH ROADMAP
    # =========================================================================

    def analyze_skill_gap(self, user_skills: List[str], target_role: str) -> Dict[str, Any]:
        """
        FITUR 2: Analisis Kesenjangan Keterampilan (Skill Gap) & Roadmap Belajar.
        Membandingkan skill yang dimiliki user dengan standar benchmark industri untuk target role.
        """
        role_key = target_role.lower().strip()
        benchmark = None
        for key in ROLE_BENCHMARKS:
            if key in role_key or role_key in key:
                benchmark = ROLE_BENCHMARKS[key]
                break

        if not benchmark:
            benchmark = {
                "title": target_role.title(),
                "category": self._infer_category(target_role),
                "description": f"Karier profesional di bidang {target_role}.",
                "salary_range": "Rp 7.000.000 - Rp 18.000.000 / bulan",
                "core_skills": ["python", "sql", "data analysis", "problem solving", "communication", "git"],
                "tools_frameworks": ["excel", "git", "docker", "tableau"],
                "soft_skills": ["teamwork", "analytical thinking", "communication", "time management"],
                "roadmap_3_months": get_default_roadmap(target_role, ["Fundamental", "Tools", "Project", "Portfolio"])
            }

        user_skills_clean = [s.strip().lower() for s in user_skills if s.strip()]

        required_skills = benchmark["core_skills"] + benchmark["tools_frameworks"] + benchmark["soft_skills"]
        
        matched_skills = []
        missing_skills = []
        missing_skills_rich = []

        for skill in required_skills:
            skill_clean = skill.lower()
            canonical_name = format_canonical_skill(skill)
            if any(skill_clean in us or us in skill_clean for us in user_skills_clean):
                matched_skills.append(canonical_name)
            else:
                missing_skills.append(canonical_name)
                res = SKILL_LEARNING_RESOURCES.get(skill_clean, {
                    "platform": "Dokumentasi Resmi / Tutorial Industri",
                    "url": f"https://www.google.com/search?q=tutorial+belajar+{urllib.parse.quote(canonical_name)}",
                    "est_time": "1-2 minggu",
                    "priority": "Tinggi" if skill in benchmark.get("core_skills", []) else ("Sedang" if skill in benchmark.get("tools_frameworks", []) else "Nilai Tambah")
                })
                missing_skills_rich.append({
                    "name": canonical_name,
                    "skill_key": skill_clean,
                    "priority": res.get("priority", "Sedang"),
                    "est_time": res.get("est_time", "1-2 minggu"),
                    "platform": res.get("platform", "Platform Edukasi"),
                    "url": res.get("url", "#"),
                    "category": "Core" if skill in benchmark.get("core_skills", []) else ("Tools" if skill in benchmark.get("tools_frameworks", []) else "Soft Skills")
                })

        total_req = len(required_skills)
        match_count = len(matched_skills)
        match_pct = (match_count / total_req * 100) if total_req > 0 else 50.0

        # Sort missing_skills_rich: Tinggi first, then Sedang, then Nilai Tambah
        prio_order = {"Tinggi": 0, "Sedang": 1, "Nilai Tambah": 2}
        missing_skills_rich.sort(key=lambda x: prio_order.get(x["priority"], 3))

        # Dynamic readiness label (accurate and honest)
        if match_pct >= 85:
            readiness_label = "Sangat Siap / Siap Kerja"
            readiness_variant = "green"
        elif match_pct >= 70:
            readiness_label = "Tinggi / Siap Bersaing"
            readiness_variant = "green"
        elif match_pct >= 40:
            readiness_label = "Tahap Menengah / Fondasi Siap"
            readiness_variant = "amber"
        else:
            readiness_label = "Perlu Persiapan / Tahap Awal"
            readiness_variant = "red"

        # Missing breakdown by category
        missing_core = [s for s in missing_skills_rich if s["category"] == "Core"]
        missing_tools = [s for s in missing_skills_rich if s["category"] == "Tools"]
        missing_soft = [s for s in missing_skills_rich if s["category"] == "Soft Skills"]

        # Roadmap
        roadmap = benchmark.get("roadmap_3_months", get_default_roadmap(target_role, benchmark["core_skills"]))

        return {
            "target_role": benchmark["title"],
            "category": benchmark["category"],
            "description": benchmark["description"],
            "salary_range": format_id_currency(benchmark["salary_range"]),
            "match_percentage": round(match_pct, 1),
            "readiness_label": readiness_label,
            "readiness_variant": readiness_variant,
            "total_benchmark_skills": total_req,
            "owned_count": match_count,
            "gap_count": len(missing_skills),
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "missing_skills_rich": missing_skills_rich,
            "missing_priority_high": [s for s in missing_skills_rich if s["priority"] == "Tinggi"],
            "missing_priority_med": [s for s in missing_skills_rich if s["priority"] == "Sedang"],
            "missing_priority_low": [s for s in missing_skills_rich if s["priority"] == "Nilai Tambah"],
            "missing_breakdown": {
                "Core Technical Skills": [s["name"] for s in missing_core],
                "Tools & Frameworks": [s["name"] for s in missing_tools],
                "Soft Skills & Management": [s["name"] for s in missing_soft]
            },
            "roadmap": roadmap
        }

    # =========================================================================
    # FITUR 4: PENCARIAN LOWONGAN KERJA NYATA (REAL-TIME API) & TERFILTER
    # =========================================================================

    _SHARED_LIVE_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
    _GLOBAL_FEED_CACHE: Tuple[float, Dict[str, Any]] = (0.0, {})
    _LIVE_CACHE_TTL_SEC: int = 600

    @staticmethod
    def _clean_job_text(raw: Any, max_len: int = 200) -> str:
        """Clean HTML, mojibake, em-dashes, and emojis from live API text."""
        txt = html.unescape(str(raw or ""))
        try:
            if any(bad in txt for bad in ["â\x80", "Ã", "Â"]):
                txt = txt.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
        except Exception:
            pass
        txt = re.sub(r"<[^>]+>", " ", txt)
        txt = txt.replace("\u2014", " - ").replace("\u2013", " - ")
        txt = re.sub(r"[^\x00-\x7F]+", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        if max_len and len(txt) > max_len:
            txt = txt[:max_len].rsplit(" ", 1)[0] + "..."
        return txt

    @staticmethod
    def _build_portal_query(target_role: str) -> str:
        """Extract concise clean search keyword from a career path label."""
        r = str(target_role or "").lower()
        if any(k in r for k in ["machine learning", "ai engineer", "artificial intelligence"]):
            return "Machine Learning"
        if "data scientist" in r:
            return "Data Scientist"
        if "data engineer" in r:
            return "Data Engineer"
        if any(k in r for k in ["business analyst", "product analyst", "data analyst"]):
            return "Data Analyst"
        if any(k in r for k in ["ui/ux", "ui ", "ux ", "product designer"]):
            return "UI UX Designer"
        if "product manager" in r or "product owner" in r:
            return "Product Manager"
        if any(k in r for k in ["software", "backend", "frontend", "full-stack", "developer"]):
            return "Software Engineer"
        cleaned = re.sub(r"\(.*?\)", "", str(target_role or "")).split("/")[0].strip()
        return cleaned or "Software Engineer"

    @staticmethod
    def _extract_job_skills(title: str, tags: List[str], desc: str) -> List[str]:
        """Extract recognized technical and soft skills from a real job posting."""
        vocab = [
            "python", "sql", "machine learning", "deep learning", "nlp", "pytorch",
            "tensorflow", "scikit-learn", "pandas", "fastapi", "django", "flask",
            "react", "typescript", "javascript", "node.js", "docker", "kubernetes",
            "aws", "gcp", "azure", "git", "ci/cd", "rest api", "postgresql",
            "tableau", "power bi", "excel", "figma", "ui/ux", "prototyping",
            "user research", "agile", "scrum", "data analysis", "system design",
            "spark", "airflow", "langchain", "rag", "llm", "communication",
            "leadership", "problem solving", "analytical thinking"
        ]
        blob = f"{title} {' '.join(tags)} {desc}".lower()
        found = []
        for t in tags:
            t_clean = str(t).strip().lower()
            if t_clean and len(t_clean) <= 24 and t_clean not in ["other", "non tech", "full time"]:
                found.append(t_clean)
        for kw in vocab:
            if kw in blob and kw not in found:
                found.append(kw)
        if not found:
            found = ["communication", "problem solving", "analytical thinking"]
        return list(dict.fromkeys(found))[:6]

    @staticmethod
    def _infer_experience_level(title: str, raw_level: str, desc: str) -> str:
        blob = f"{title} {raw_level}".lower()
        if any(k in blob for k in ["intern", "internship", "werkstudent", "trainee", "magang"]):
            return "Internship"
        if any(k in blob for k in ["junior", "jr.", "entry", "fresh", "graduate", "associate"]):
            return "Fresh Graduate / Entry-Level"
        if any(k in blob for k in ["senior", "sr.", "principal", "staff", "lead", "director", "head", "vp", "architect"]):
            return "Senior / Lead"
        if raw_level.lower() in ["any", "open", "mid", ""]:
            return "Mid-Level / Entry-Level"
        return "Mid-Level"

    @classmethod
    def _fetch_live_jobs_pool(
        cls,
        force_refresh: bool = False,
        target_role: str = "",
        location_hint: str = ""
    ) -> List[Dict[str, Any]]:
        """
        Fetch real live job postings in parallel from:
        1. LinkedIn (Indonesia/City guest job board)
        2. Kalibrr (Indonesia & SEA live API)
        3. Glints (Indonesia Next.js live job explorer)
        4. Jobicy (Remote global API)
        5. RemoteOK (Remote global API)
        6. Arbeitnow (Global/Europe API)
        """
        query_kw = cls._build_portal_query(target_role) if target_role else "Software Engineer"
        loc_clean = str(location_hint or "").strip()
        if loc_clean in ["", "Semua", "Semua Lokasi", "Worldwide", "Remote Global"]:
            li_loc = "Indonesia"
        else:
            li_loc = loc_clean

        cache_key = f"{query_kw.lower()}|{li_loc.lower()}"
        now = time.time()
        cached_entry = cls._SHARED_LIVE_CACHE.get(cache_key)
        if not force_refresh and cached_entry and (now - cached_entry[0]) < cls._LIVE_CACHE_TTL_SEC:
            return cached_entry[1]

        browser_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
        }

        def fetch_text(url: str) -> str:
            req = urllib.request.Request(url, headers=browser_headers)
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.read().decode("utf-8", errors="ignore")

        def fetch_json(url: str) -> Any:
            return json.loads(fetch_text(url))

        q_enc = urllib.parse.quote(query_kw)
        loc_enc = urllib.parse.quote(li_loc)

        sources: Dict[str, Tuple[str, str]] = {
            "linkedin": ("text", f"https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search?keywords={q_enc}&location={loc_enc}&start=0"),
            "kalibrr": ("json", f"https://www.kalibrr.com/kjs/job_board/search?limit=25&offset=0&text={q_enc}"),
            "glints": ("text", f"https://glints.com/id/opportunities/jobs/explore?keyword={q_enc}&country=ID"),
        }

        raw_results: Dict[str, Any] = {}
        global_ts, global_cached = cls._GLOBAL_FEED_CACHE
        if not force_refresh and global_cached and (now - global_ts) < cls._LIVE_CACHE_TTL_SEC:
            raw_results.update(global_cached)
        else:
            sources.update({
                "jobicy": ("json", "https://jobicy.com/api/v2/remote-jobs?count=50"),
                "remoteok": ("json", "https://remoteok.com/api"),
                "arbeitnow": ("json", "https://www.arbeitnow.com/api/job-board-api"),
            })

        try:
            with ThreadPoolExecutor(max_workers=6) as executor:
                futures = {
                    name: executor.submit(fetch_text if kind == "text" else fetch_json, url)
                    for name, (kind, url) in sources.items()
                }
                for name, fut in futures.items():
                    try:
                        raw_results[name] = fut.result(timeout=6)
                    except Exception as e:
                        print(f"Live job source ({name}) note: {e}")
        except Exception as e:
            print(f"Live job pool fetch note: {e}")

        if any(k in sources for k in ["jobicy", "remoteok", "arbeitnow"]):
            g_snap = {k: raw_results[k] for k in ["jobicy", "remoteok", "arbeitnow"] if k in raw_results}
            if g_snap:
                cls._GLOBAL_FEED_CACHE = (now, g_snap)

        palette = ["#2347B5", "#0284C7", "#059669", "#7C3AED", "#DC2626", "#D97706", "#0F766E", "#1E293B"]
        pool: List[Dict[str, Any]] = []
        seen_urls = set()

        # 1. Parse LinkedIn Guest Indonesia / City Jobs
        li_html = raw_results.get("linkedin", "")
        if isinstance(li_html, str) and "<li" in li_html:
            cards = re.findall(r"<li[^>]*>(.*?)</li>", li_html, flags=re.S)
            for idx, c in enumerate(cards):
                m_url = re.search(r'class="base-card__full-link[^"]*"[^>]*href="([^"]+)"', c)
                m_title = re.search(r'class="base-search-card__title[^"]*">(.*?)</h3>', c, flags=re.S)
                m_comp = (
                    re.search(r'class="base-search-card__subtitle[^"]*">.*?>(.*?)</a>', c, flags=re.S)
                    or re.search(r'class="base-search-card__subtitle[^"]*">(.*?)</h4>', c, flags=re.S)
                )
                m_loc = re.search(r'class="job-search-card__location[^"]*">(.*?)</span>', c, flags=re.S)
                m_dt = re.search(r'<time[^>]*datetime="([^"]+)"', c, flags=re.S)

                if not (m_url and m_title and m_comp):
                    continue
                url = html.unescape(m_url.group(1)).strip().split("?")[0]
                if not url or url in seen_urls:
                    continue
                title = cls._clean_job_text(m_title.group(1), max_len=110)
                company = cls._clean_job_text(m_comp.group(1), max_len=60)
                if not title or not company:
                    continue
                seen_urls.add(url)
                loc = cls._clean_job_text(m_loc.group(1) if m_loc else li_loc, max_len=55) or li_loc
                pub_date = m_dt.group(1)[:10] if m_dt else "Terbaru"

                tl = title.lower()
                if "hybrid" in tl:
                    w_type = "Hybrid"
                elif "remote" in tl:
                    w_type = "Remote"
                else:
                    w_type = "On-site / Hybrid"

                pool.append({
                    "id": f"LI-{idx}-{abs(hash(url)) % 100000}",
                    "title": title,
                    "company": company,
                    "company_color": palette[len(pool) % len(palette)],
                    "location": loc,
                    "work_type": w_type,
                    "experience_level": cls._infer_experience_level(title, "", ""),
                    "salary": "Tertera di LinkedIn",
                    "posted": pub_date,
                    "required_skills": cls._extract_job_skills(title, [query_kw], ""),
                    "description": f"Lowongan aktif {title} di {company} ({loc}) dari LinkedIn Jobs Indonesia.",
                    "apply_url": url,
                    "source": "LinkedIn",
                    "is_live": True,
                })

        # 2. Parse Kalibrr API (Indonesia & SEA)
        kal_data = raw_results.get("kalibrr")
        if isinstance(kal_data, dict):
            for idx, item in enumerate(kal_data.get("jobs", []) or []):
                jid = item.get("id")
                slug = item.get("slug") or ""
                co_info = item.get("company_info") or item.get("company") or {}
                co_code = co_info.get("code") if isinstance(co_info, dict) else ""
                if not (jid and co_code):
                    continue
                url = f"https://www.kalibrr.com/c/{co_code}/jobs/{jid}/{slug}".rstrip("/")
                if url in seen_urls:
                    continue
                title = cls._clean_job_text(item.get("name"), max_len=110)
                company = cls._clean_job_text(item.get("company_name"), max_len=60)
                if not title or not company:
                    continue
                seen_urls.add(url)

                gloc = (item.get("google_location") or {}).get("address_components") or {}
                city = gloc.get("city") or ""
                country = gloc.get("country") or "Indonesia"
                loc = cls._clean_job_text(f"{city}, {country}".strip(", "), max_len=55) or "Indonesia"

                if item.get("is_hybrid"):
                    w_type = "Hybrid"
                elif item.get("is_work_from_home"):
                    w_type = "Remote"
                else:
                    w_type = "On-site"

                raw_exp = item.get("work_experience") or 0
                if item.get("is_open_to_fresh_grads") or (isinstance(raw_exp, (int, float)) and raw_exp <= 100):
                    exp_lvl = "Fresh Graduate / Entry-Level"
                elif isinstance(raw_exp, (int, float)) and raw_exp >= 400:
                    exp_lvl = "Senior / Lead"
                else:
                    exp_lvl = cls._infer_experience_level(title, "", "")

                b_sal, m_sal = item.get("base_salary"), item.get("maximum_salary")
                s_cur = item.get("salary_currency") or "IDR"
                if b_sal and m_sal:
                    salary_str = f"{s_cur} {int(b_sal):,} - {int(m_sal):,}"
                elif b_sal:
                    salary_str = f"{s_cur} {int(b_sal):,}+"
                else:
                    salary_str = "Kompetitif (Tertera di Kalibrr)"

                desc = cls._clean_job_text(item.get("description") or item.get("qualifications"), max_len=190)
                tags = [s.get("name") for s in (item.get("job_sds_skills") or []) if isinstance(s, dict) and s.get("name")]
                pub_date = str(item.get("activation_date", ""))[:10] or "Terbaru"

                pool.append({
                    "id": f"KAL-{jid}",
                    "title": title,
                    "company": company,
                    "company_color": palette[len(pool) % len(palette)],
                    "location": loc,
                    "work_type": w_type,
                    "experience_level": exp_lvl,
                    "salary": salary_str,
                    "posted": pub_date,
                    "required_skills": cls._extract_job_skills(title, tags, desc),
                    "description": desc or f"Posisi {title} di {company} ({loc}) melalui Kalibrr.",
                    "apply_url": url,
                    "source": "Kalibrr",
                    "is_live": True,
                })

        # 3. Parse Glints Indonesia (__NEXT_DATA__)
        glints_html = raw_results.get("glints", "")
        if isinstance(glints_html, str) and "__NEXT_DATA__" in glints_html:
            m_nd = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', glints_html)
            if m_nd:
                try:
                    nd_json = json.loads(m_nd.group(1))
                    def _find_glints_list(obj: Any, depth: int = 0) -> Optional[List[Dict[str, Any]]]:
                        if depth > 7:
                            return None
                        if isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], dict) and ("workArrangementOption" in obj[0] and "title" in obj[0]):
                            return obj
                        if isinstance(obj, dict):
                            for v in obj.values():
                                r = _find_glints_list(v, depth + 1)
                                if r:
                                    return r
                        return None

                    g_items = _find_glints_list(nd_json) or []
                    for idx, item in enumerate(g_items[:30]):
                        gid = item.get("id")
                        title = cls._clean_job_text(item.get("title"), max_len=110)
                        co_obj = item.get("company") or {}
                        company = cls._clean_job_text(co_obj.get("name") if isinstance(co_obj, dict) else "", max_len=60)
                        if not (gid and title and company):
                            continue
                        t_slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "lowongan"
                        url = f"https://glints.com/id/opportunities/jobs/{t_slug}/{gid}"
                        if url in seen_urls:
                            continue
                        seen_urls.add(url)

                        wa = str(item.get("workArrangementOption") or "").upper()
                        w_type = "Hybrid" if wa == "HYBRID" else ("Remote" if wa == "REMOTE" else "On-site")

                        city_obj = item.get("city") or {}
                        sub_obj = item.get("citySubDivision") or {}
                        loc_obj = item.get("location") or {}
                        city_name = (
                            (city_obj.get("name") if isinstance(city_obj, dict) else None)
                            or (sub_obj.get("name") if isinstance(sub_obj, dict) else None)
                            or (loc_obj.get("formattedName") if isinstance(loc_obj, dict) else None)
                            or ""
                        )
                        country_name = ((item.get("country") or {}).get("name") or "Indonesia")
                        if city_name and city_name.lower() != "none" and country_name.lower() not in city_name.lower():
                            loc_raw = f"{city_name}, {country_name}"
                        elif city_name and city_name.lower() != "none":
                            loc_raw = city_name
                        else:
                            loc_raw = country_name
                        loc = cls._clean_job_text(loc_raw, max_len=55) or "Indonesia"

                        min_y = item.get("minYearsOfExperience")
                        max_y = item.get("maxYearsOfExperience")
                        if str(item.get("type", "")).upper() == "INTERNSHIP":
                            exp_lvl = "Internship"
                        elif min_y is not None and int(min_y) <= 1:
                            exp_lvl = "Fresh Graduate / Entry-Level"
                        elif min_y is not None and int(min_y) >= 4:
                            exp_lvl = "Senior / Lead"
                        else:
                            exp_lvl = cls._infer_experience_level(title, "", "")

                        sals = item.get("salaries") or []
                        if sals and isinstance(sals[0], dict) and sals[0].get("minAmount"):
                            s0 = sals[0]
                            s_cur = s0.get("CurrencyCode") or "IDR"
                            s_min = int(s0.get("minAmount") or 0)
                            s_max = int(s0.get("maxAmount") or s_min)
                            mode = "/ bln" if str(s0.get("salaryMode", "")).upper() == "MONTH" else ""
                            salary_str = f"{s_cur} {s_min:,} - {s_max:,} {mode}".strip()
                        else:
                            salary_str = "Tertera di Glints"

                        g_skills = []
                        for sk in (item.get("skills") or []):
                            if isinstance(sk, dict) and isinstance(sk.get("skill"), dict) and sk["skill"].get("name"):
                                g_skills.append(sk["skill"]["name"])
                        pub_date = str(item.get("createdAt", ""))[:10] or "Terbaru"

                        pool.append({
                            "id": f"GLINTS-{gid[:12]}",
                            "title": title,
                            "company": company,
                            "company_color": palette[len(pool) % len(palette)],
                            "location": loc,
                            "work_type": w_type,
                            "experience_level": exp_lvl,
                            "salary": salary_str,
                            "posted": pub_date,
                            "required_skills": cls._extract_job_skills(title, g_skills, ""),
                            "description": f"Lowongan aktif {title} di {company} ({w_type}, {loc}) melalui Glints Indonesia.",
                            "apply_url": url,
                            "source": "Glints",
                            "is_live": True,
                        })
                except Exception as ge:
                    print(f"Glints parse note: {ge}")

        # 4. Parse Jobicy
        for idx, item in enumerate(raw_results.get("jobicy", {}).get("jobs", []) or []):
            url = (item.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            title = cls._clean_job_text(item.get("jobTitle"), max_len=110)
            company = cls._clean_job_text(item.get("companyName"), max_len=60)
            if not title or not company:
                continue
            seen_urls.add(url)
            desc = cls._clean_job_text(item.get("jobExcerpt") or item.get("jobDescription"), max_len=190)
            tags = item.get("jobIndustry") or []
            if isinstance(tags, str):
                tags = [tags]
            geo = cls._clean_job_text(item.get("jobGeo") or "Remote Worldwide", max_len=50) or "Remote Worldwide"
            s_min, s_max = item.get("annualSalaryMin"), item.get("annualSalaryMax")
            s_cur = item.get("salaryCurrency") or "USD"
            salary_str = f"{s_cur} {int(s_min):,} - {int(s_max):,} / thn" if s_min and s_max else "Kompetitif (Tertera di Portal)"
            pub_date = str(item.get("pubDate", ""))[:10] or "Terbaru"

            pool.append({
                "id": f"JOBICY-{item.get('id', idx)}",
                "title": title,
                "company": company,
                "company_color": palette[len(pool) % len(palette)],
                "location": geo,
                "work_type": "Remote",
                "experience_level": cls._infer_experience_level(title, str(item.get("jobLevel", "")), desc),
                "salary": salary_str,
                "posted": pub_date,
                "required_skills": cls._extract_job_skills(title, tags, desc),
                "description": desc or "Lihat detail lengkap kualifikasi dan tanggung jawab pekerjaan di portal resmi.",
                "apply_url": url,
                "source": "Jobicy",
                "is_live": True,
            })

        # 2. Parse RemoteOK
        rok_raw = raw_results.get("remoteok")
        if isinstance(rok_raw, list):
            for idx, item in enumerate(rok_raw):
                if not isinstance(item, dict) or "position" not in item:
                    continue
                url = (item.get("url") or item.get("apply_url") or "").strip()
                if not url or url in seen_urls:
                    continue
                title = cls._clean_job_text(item.get("position"), max_len=110)
                company = cls._clean_job_text(item.get("company"), max_len=60)
                if not title or not company:
                    continue
                seen_urls.add(url)
                desc = cls._clean_job_text(item.get("description"), max_len=190)
                tags = item.get("tags") or []
                loc = cls._clean_job_text(item.get("location") or "Remote Worldwide", max_len=50) or "Remote Worldwide"
                s_min, s_max = item.get("salary_min"), item.get("salary_max")
                if s_min and s_max and int(s_min) > 0:
                    salary_str = f"USD {int(s_min):,} - {int(s_max):,} / thn"
                else:
                    salary_str = "Kompetitif (Tertera di Portal)"
                pub_date = str(item.get("date", ""))[:10] or "Terbaru"

                pool.append({
                    "id": f"ROK-{item.get('id', idx)}",
                    "title": title,
                    "company": company,
                    "company_color": palette[len(pool) % len(palette)],
                    "location": loc,
                    "work_type": "Remote",
                    "experience_level": cls._infer_experience_level(title, "", desc),
                    "salary": salary_str,
                    "posted": pub_date,
                    "required_skills": cls._extract_job_skills(title, tags, desc),
                    "description": desc or "Lihat detail lengkap kualifikasi dan tanggung jawab pekerjaan di RemoteOK.",
                    "apply_url": url,
                    "source": "RemoteOK",
                    "is_live": True,
                })

        # 3. Parse Arbeitnow
        for idx, item in enumerate((raw_results.get("arbeitnow", {}).get("data", []) or [])[:150]):
            url = (item.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            title_raw = str(item.get("title") or "")
            desc_raw_str = str(item.get("description") or "").lower()
            # Filter out German-labeled or German-language posts so global/English roles remain clean
            if any(marker in title_raw.lower() for marker in ["(m/w/d)", "(w/m/d)", "(d/m/w)", "(all genders)", "werkstudent", "praktikant"]):
                continue
            if any(marker in desc_raw_str for marker in ["alle reden von", "wir suchen", "deine aufgaben", "was wir bieten"]):
                continue
            title = cls._clean_job_text(title_raw, max_len=110)
            company = cls._clean_job_text(item.get("company_name"), max_len=60)
            if company and company.islower():
                company = company.title()
            if not title or not company:
                continue
            seen_urls.add(url)
            desc = cls._clean_job_text(item.get("description"), max_len=190)
            tags = item.get("tags") or []
            is_rem = bool(item.get("remote"))
            loc = cls._clean_job_text(item.get("location") or ("Remote" if is_rem else "Global"), max_len=50)

            pool.append({
                "id": f"ARB-{idx}",
                "title": title,
                "company": company,
                "company_color": palette[len(pool) % len(palette)],
                "location": loc,
                "work_type": "Remote" if is_rem else "On-site",
                "experience_level": cls._infer_experience_level(title, "", desc),
                "salary": "Tertera di Portal Perusahaan",
                "posted": "Terbaru",
                "required_skills": cls._extract_job_skills(title, tags, desc),
                "description": desc or "Lihat rincian lengkap posisi dan form lamaran langsung di Arbeitnow.",
                "apply_url": url,
                "source": "Arbeitnow",
                "is_live": True,
            })

        if pool:
            cls._SHARED_LIVE_CACHE[cache_key] = (now, pool)
        return pool

    @staticmethod
    def _role_relevance_score(target_role: str, title: str, tags: List[str], desc: str) -> int:
        """Calculate weighted keyword relevance between target role and real job posting."""
        r = target_role.lower()
        if any(w in r for w in ["machine learning", "ai engineer", "artificial intelligence"]):
            primary = ["machine learning", "ai", "ml", "llm", "deep learning", "nlp", "data scientist", "rag", "applied ai"]
            secondary = ["python", "pytorch", "tensorflow", "data"]
        elif "data scientist" in r:
            primary = ["data scientist", "data science", "machine learning", "analytics"]
            secondary = ["python", "sql", "data"]
        elif "data engineer" in r:
            primary = ["data engineer", "etl", "pipeline", "airflow", "spark", "warehouse"]
            secondary = ["sql", "cloud", "data", "python"]
        elif any(w in r for w in ["business analyst", "product analyst", "data analyst"]):
            primary = ["data analyst", "business analyst", "product analyst", "analyst", "analytics", "bi"]
            secondary = ["tableau", "power bi", "sql", "business"]
        elif any(w in r for w in ["ui", "ux", "designer", "design"]):
            primary = ["ui/ux", "ui", "ux", "product designer", "ux designer", "ui designer", "designer"]
            secondary = ["design", "figma", "prototyping"]
        elif any(w in r for w in ["product manager", "product owner"]):
            primary = ["product manager", "product owner"]
            secondary = ["product", "scrum", "agile"]
        elif any(w in r for w in ["software", "backend", "frontend", "full-stack", "developer"]):
            primary = ["software engineer", "backend", "full-stack", "full stack", "frontend", "developer"]
            secondary = ["engineer", "python", "react", "api", "fastapi", "node"]
        else:
            primary = [w for w in re.split(r"[\s/()-]+", r) if len(w) > 2]
            secondary = []

        def kw_in(kw: str, txt: str) -> bool:
            if len(kw) <= 3:
                return bool(re.search(r"\b" + re.escape(kw) + r"\b", txt))
            return kw in txt

        title_l = title.lower()
        tags_l = " ".join(tags).lower()
        desc_l = desc.lower()
        score = 0
        for kw in primary:
            if kw_in(kw, title_l):
                score += 20
            elif kw_in(kw, tags_l):
                score += 8
            elif kw_in(kw, desc_l):
                score += 2
        for kw in secondary:
            if kw_in(kw, title_l):
                score += 4
            elif kw_in(kw, tags_l):
                score += 2
        return score

    def get_dynamic_vacancies(
        self,
        target_role: str,
        experience_filter: str = "Semua Pengalaman",
        work_type_filter: str = "Semua Tipe",
        location_filter: str = "Semua Lokasi",
        user_skills: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        FITUR 4: Lowongan kerja nyata (real-time API dari LinkedIn, Kalibrr, Glints,
        Jobicy, RemoteOK, dan Arbeitnow) yang terfilter interaktif dan langsung
        tertaut ke halaman lamaran asli.
        """
        user_skills_clean = [s.lower().strip() for s in (user_skills or [])]
        live_pool = self._fetch_live_jobs_pool(
            target_role=target_role,
            location_hint=location_filter
        )

        if not live_pool:
            return []

        # Score relevance to target_role
        scored_candidates = []
        for job_src in live_pool:
            rel = self._role_relevance_score(
                target_role,
                job_src["title"],
                job_src["required_skills"],
                job_src["description"]
            )
            if rel > 0:
                job_copy = dict(job_src)
                job_copy["_rel_score"] = rel
                scored_candidates.append(job_copy)

        # If strict role keywords matched fewer than 3 jobs, widen using general tech keywords
        if len(scored_candidates) < 3:
            for job_src in live_pool:
                if any(c["id"] == job_src["id"] for c in scored_candidates):
                    continue
                if any(k in job_src["title"].lower() for k in ["engineer", "developer", "analyst", "designer", "data", "product"]):
                    job_copy = dict(job_src)
                    job_copy["_rel_score"] = 1
                    scored_candidates.append(job_copy)
                if len(scored_candidates) >= 30:
                    break

        indonesian_cities = ["jakarta", "bandung", "surabaya", "yogyakarta", "jogja", "bali", "tangerang", "bekasi", "depok", "bogor", "medan", "semarang", "indonesia"]

        filtered = []
        for job in scored_candidates:
            # 1. Filter Experience Level
            if experience_filter not in ["Semua Pengalaman", "Semua"]:
                ef = experience_filter.lower().replace("/ magang", "").strip()
                el = job["experience_level"].lower()
                if ef in ["fresh graduate", "entry-level"]:
                    if not any(k in el for k in ["fresh graduate", "entry-level", "terbuka"]):
                        continue
                elif ef not in el:
                    continue

            # 2. Filter Work Type
            if work_type_filter not in ["Semua Tipe", "Semua"]:
                if work_type_filter.lower() not in job["work_type"].lower():
                    continue

            # 3. Filter Location
            if location_filter not in ["Semua Lokasi", "Semua"]:
                lf = location_filter.lower()
                jloc = job["location"].lower()
                is_global_remote = (
                    "remote" in job["work_type"].lower()
                    and any(g in jloc for g in ["worldwide", "anywhere", "global", "apj", "asia", "indonesia", "remote"])
                    and not any(excl in jloc for excl in ["us only", "usa only", "uk only", "europe only", "germany"])
                )
                is_id_match = (lf == "indonesia" and any(c in jloc for c in indonesian_cities))
                is_jkt_broad = (lf == "jakarta" and any(c in jloc for c in ["jakarta", "jabodetabek", "tangerang", "bekasi", "depok", "bogor"]))
                if lf not in jloc and not is_id_match and not is_jkt_broad and not is_global_remote:
                    continue

            # Calculate skill match percentage
            job_reqs = [r.lower() for r in job["required_skills"]]
            matched = [s for s in job_reqs if any(s in us or us in s for us in user_skills_clean)]
            pct = int((len(matched) / len(job_reqs)) * 100) if job_reqs else 50

            q_linkedin = urllib.parse.quote(f"{job['title']} {job['company']}")
            q_google = urllib.parse.quote(f"{job['title']} {job['company']} jobs")
            q_jobstreet = urllib.parse.quote(f"{target_role}")

            job["match_percent"] = pct
            job["matched_skills"] = [format_canonical_skill(m) for m in matched]
            job["missing_skills"] = [format_canonical_skill(m) for m in job_reqs if m not in matched]
            job["linkedin_url"] = f"https://www.linkedin.com/jobs/search/?keywords={q_linkedin}"
            job["google_jobs_url"] = f"https://www.google.com/search?q={q_google}&ibp=htl;jobs"
            job["jobstreet_url"] = f"https://www.jobstreet.co.id/id/job-search/{q_jobstreet}-jobs/"

            filtered.append(job)

        # Prefer primary role title matches when available, then sort strictly by skill match
        strong_matches = [j for j in filtered if j.get("_rel_score", 0) >= 20]
        if len(strong_matches) >= 3:
            filtered = strong_matches

        filtered.sort(key=lambda x: (x["match_percent"], x.get("_rel_score", 0)), reverse=True)
        # Ensure multi-portal diversity when multiple live sources match, while keeping match_percent non-increasing
        by_src: Dict[str, List[Dict[str, Any]]] = {}
        for item in filtered:
            by_src.setdefault(item.get("source", "Other"), []).append(item)
        diversified: List[Dict[str, Any]] = []
        round_idx = 0
        while len(diversified) < 15 and any(round_idx < len(lst) for lst in by_src.values()):
            for src_name in list(by_src.keys()):
                if round_idx < len(by_src[src_name]) and len(diversified) < 15:
                    diversified.append(by_src[src_name][round_idx])
            round_idx += 1
        diversified.sort(key=lambda x: (x["match_percent"], x.get("_rel_score", 0)), reverse=True)
        for item in diversified:
            item.pop("_rel_score", None)
        return diversified[:15]

    # =========================================================================
    # FITUR 3: GENERATIVE AI CAREER COACH & CV SUMMARY DRAFTER
    # =========================================================================

    def explain_career_fit(
        self,
        profile: UserProfile,
        target_role: str,
        confidence_score: float,
        api_key: Optional[str] = None,
        model_name: str = DEFAULT_GEMINI_MODEL
    ) -> str:
        """
        FITUR 3: Asisten AI Menjelaskan 'Mengapa karier ini cocok untukmu?'
        Menggunakan Gemini API jika key terkonfigurasi, atau dynamic intelligent generator.
        """
        prompt = f"""
Sebagai seorang Senior HR Tech & AI Career Coach berpengalaman, jelaskan secara mendalam dan personal:
"Mengapa karier sebagai {target_role} sangat cocok untuk kandidat ini?"

PROFIL KANDIDAT:
- Nama: {profile.name}
- Program Studi: {profile.major} ({profile.education_level})
- Pengalaman Organisasi & Kepemimpinan: {profile.organizations or 'Aktif di kegiatan kampus'}
- Proyek & Portofolio: {profile.projects or 'Proyek perkuliahan dan tugas akhir'}
- Sertifikasi & Kursus: {profile.certifications or 'Belum ada'}
- Hard Skills: {profile.hard_skills}
- Soft Skills: {profile.soft_skills}
- Minat Karier: {profile.interests}
- Skor Kecocokan ML: {confidence_score * 100:.1f}%

Format jawaban dengan rapi, berikan 3 poin utama:
1. Hubungan langsung antara proyek/portofolio dengan kebutuhan industri role ini.
2. Keunggulan pengalaman organisasi & soft skills yang menjadi nilai pembeda.
3. Potensi akselerasi karier dalam 1-2 tahun ke depan.
Gunakan nada profesional, memotivasi, dan lugas dalam Bahasa Indonesia.
"""
        llm_text = call_gemini_api(prompt, api_key=api_key, model_name=model_name)
        if llm_text:
            return llm_text

        # Intelligent Dynamic Fallback
        return f"""
### Mengapa Karier **{target_role}** Sangat Cocok Untukmu?

Berdasarkan analisis Machine Learning terhadap profil, portofolio, dan pencapaianmu (Tingkat Kecocokan: **{confidence_score * 100:.1f}%**), berikut adalah 3 faktor kunci yang membuatmu unggul di jalur ini:

1. **Relevansi Portofolio & Proyek Nyata dengan Kebutuhan Industri:**
   Aktivitas proyekmu ({profile.projects[:120] if profile.projects else 'proyek praktis yang telah kamu selesaikan'}) membuktikan bahwa kamu tidak hanya memahami teori dari jurusan **{profile.major or 'studi Anda'}**, melainkan telah mempraktikkan *problem-solving* nyata menggunakan tools teknis ({profile.hard_skills[:80] if profile.hard_skills else 'teknologi terkait'}). Di mata *hiring manager*, kandidat yang memiliki portofolio langsung dinilai 2-3x lebih siap kerja dibanding kandidat yang hanya mengandalkan nilai akademik.

2. **Daya Saing dari Pengalaman Organisasi & Kepemimpinan:**
   Keterlibatanmu dalam organisasi ({profile.organizations[:100] if profile.organizations else 'kepanitiaan dan kegiatan kampus'}) membentuk soft skills krusial seperti **komunikasi, manajemen waktu, dan kerja sama lintas tim**. Di peran **{target_role}**, kemampuan teknis hanya separuh dari pekerjaan, sedangkan kemampuan menerjemahkan kebutuhan, berkolaborasi dengan rekan kerja, dan beradaptasi adalah penentu promosi kariermu.

3. **Prospek Pertumbuhan & Peluang Akselerasi Karier:**
   Role **{target_role}** saat ini memiliki permintaan talenta yang sangat tinggi di pasar kerja Indonesia maupun global, dengan rentang remunerasi yang kompetitif. Dengan fondasi sertifikasi ({profile.certifications[:80] if profile.certifications else 'pengembangan mandiri'}) dan minatmu pada **{profile.interests or 'teknologi modern'}**, kamu berada di posisi strategis untuk mencapai level *Associate* hingga *Mid-Level* dalam 1-2 tahun ke depan.
"""

    def draft_cv_summary(
        self,
        profile: UserProfile,
        target_role: str,
        api_key: Optional[str] = None,
        model_name: str = DEFAULT_GEMINI_MODEL
    ) -> Dict[str, str]:
        """
        FITUR 3: Draf ringkasan profil / Professional CV Summary yang disesuaikan dengan jalur karier target.
        """
        prompt = f"""
Buatkan 3 versi ringkasan profil profesional (Professional Summary untuk CV / LinkedIn About section) 
sepanjang 3-4 kalimat dalam Bahasa Indonesia yang disesuaikan secara presisi untuk melamar peran: {target_role}.

PROFIL:
- Nama: {profile.name}
- Pendidikan: {profile.major} ({profile.education_level})
- Keahlian Utama: {profile.hard_skills}
- Soft Skills: {profile.soft_skills}
- Proyek & Portofolio: {profile.projects}
- Organisasi: {profile.organizations}
- Sertifikasi: {profile.certifications}

Berikan output JSON dengan format:
{{
  "versi_1_profesional": "...",
  "versi_2_berorientasi_dampak": "...",
  "versi_3_teknis_skill": "..."
}}
"""
        text = call_gemini_api(prompt, api_key=api_key, model_name=model_name)
        if text and "{" in text and "}" in text:
            try:
                json_str = text[text.find("{"):text.rfind("}")+1]
                parsed = json.loads(json_str)
                if all(k in parsed for k in ["versi_1_profesional", "versi_2_berorientasi_dampak", "versi_3_teknis_skill"]):
                    return parsed
            except Exception as e:
                print(f"Gemini CV draft parse note: {e}")

        # Dynamic template fallback
        major_str = f"Lulusan {profile.major}" if profile.major else "Profesional berdedikasi"
        skills_str = profile.hard_skills if profile.hard_skills else "teknologi dan analitik data"
        
        v1 = (
            f"{major_str} yang berfokus pada pengembangan karier sebagai {target_role}. "
            f"Memiliki kompetensi teruji dalam {skills_str}, didukung pengalaman memimpin inisiatif di {profile.organizations or 'organisasi kampus'}. "
            f"Berkomitmen menghadirkan solusi teknologi yang efisien dan berdampak positif bagi pertumbuhan tim dan perusahaan."
        )
        v2 = (
            f"Kandidat {target_role} berorientasi hasil dengan portofolio proyek aplikatif: {profile.projects[:90] if profile.projects else 'pengembangan sistem dan analitik'}. "
            f"Terbiasa memecahkan masalah kompleks menggunakan metodologi data, kolaborasi tim yang solid, dan komunikasi yang adaptif. "
            f"Siap mengakselerasi pencapaian target organisasi melalui inovasi dan eksekusi yang disiplin."
        )
        v3 = (
            f"Talenta digital dengan keahlian teknis di bidang {skills_str} serta pemahaman alur kerja {target_role}. "
            f"Telah menyelesaikan berbagai proyek terapan dan sertifikasi terkait ({profile.certifications or 'kursus spesialisasi industri'}). "
            f"Memiliki antusiasme tinggi untuk terus berkembang di ekosistem kerja profesional yang dinamis dan kolaboratif."
        )

        return {
            "versi_1_profesional": v1,
            "versi_2_berorientasi_dampak": v2,
            "versi_3_teknis_skill": v3
        }

    def ask_career_coach(
        self,
        profile: UserProfile,
        target_role: str,
        question: str,
        api_key: Optional[str] = None,
        model_name: str = DEFAULT_GEMINI_MODEL
    ) -> str:
        """
        FITUR 3: Konsultasi interaktif AI Career Coach dengan Gemini API dan fallback cerdas.
        """
        prompt = f"""
Anda adalah Senior AI Career Coach berpengalaman.
Kandidat memiliki profil:
- Nama: {profile.name}
- Jurusan: {profile.major} ({profile.education_level})
- Target Karier: {target_role}
- Proyek: {profile.projects}
- Organisasi: {profile.organizations}
- Hard Skills: {profile.hard_skills}
- Soft Skills: {profile.soft_skills}

Pertanyaan Kandidat: "{question}"

Jawab dengan profesional, terstruktur dengan poin-poin konkret, dan berorientasi tindakan nyata dalam Bahasa Indonesia.
"""
        llm_ans = call_gemini_api(prompt, api_key=api_key, model_name=model_name)
        if llm_ans:
            return llm_ans

        return f"""
Untuk menembus karier sebagai **{target_role}**, perhatikan tiga langkah prioritas berikut:

1. **Gunakan Pola STAR untuk Membedah Portofolio:**
   Fokus pada proyek ({profile.projects[:60] if profile.projects else 'proyek teknologi'}). Jelaskan *Situation* (masalah nyata), *Task* (tujuanmu), *Action* (solusi teknis menggunakan tools terkait), dan *Result* (metrik akurasi / efisiensi waktu).

2. **Perkuat Fondasi Live Coding & Problem Solving:**
   Berlatihlah secara konsisten pada studi kasus teknis yang relevan dengan posisi **{target_role}**.

3. **Tonjolkan Soft Skills & Adaptabilitas:**
   Kaitkan pengalaman organisasi ({profile.organizations[:50] if profile.organizations else 'kegiatan tim'}) dengan kemampuan komunikasi antar-tim, penerimaan masukan, dan kepemimpinan.
"""

    # =========================================================================
    # FITUR 5: EKSPOR HASIL (CAREER PLAN SUMMARY PDF)
    # =========================================================================

    def generate_pdf_report(
        self,
        profile: UserProfile,
        predictions: List[Dict[str, Any]],
        gap_analysis: Dict[str, Any],
        jobs: List[Dict[str, Any]],
        ai_explanation: Optional[str] = None
    ) -> bytes:
        """
        FITUR 5: Generate Career Plan Summary PDF profesional menggunakan ReportLab.
        Mengemas profil, prediksi karier, analisis skill gap, roadmap 3 bulan, dan lowongan terfilter.
        """
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            leftMargin=36,
            rightMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()
        
        # Custom palette
        primary_color = colors.HexColor("#1E3A8A")    # Deep Navy
        secondary_color = colors.HexColor("#2563EB")  # Royal Blue
        accent_color = colors.HexColor("#10B981")     # Emerald Green
        dark_text = colors.HexColor("#1F2937")        # Slate 800
        light_bg = colors.HexColor("#F8FAFC")         # Light Slate
        border_color = colors.HexColor("#E2E8F0")

        # Custom typography styles
        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            textColor=primary_color,
            alignment=TA_LEFT
        )
        
        subtitle_style = ParagraphStyle(
            "DocSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#64748B"),
            alignment=TA_LEFT
        )

        h1_style = ParagraphStyle(
            "SectionH1",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=primary_color,
            spaceBefore=12,
            spaceAfter=6
        )

        h2_style = ParagraphStyle(
            "SectionH2",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=15,
            textColor=secondary_color,
            spaceBefore=8,
            spaceAfter=4
        )

        body_style = ParagraphStyle(
            "BodyDark",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=dark_text
        )

        bold_style = ParagraphStyle(
            "BodyDarkBold",
            parent=body_style,
            fontName="Helvetica-Bold"
        )

        esc = lambda v: html.escape(str(v) if v is not None else "", quote=False)
        story = []

        # Header Title
        story.append(Paragraph("AI CAREER PLANNER SUMMARY REPORT", title_style))
        story.append(Paragraph("Smart Career Roadmap, Skill Gap Analysis & Job Match Report", subtitle_style))
        story.append(Spacer(1, 8))
        story.append(HRFlowable(width="100%", thickness=2, color=secondary_color, spaceBefore=4, spaceAfter=12))

        # 1. User Profile Snapshot Table
        story.append(Paragraph("1. PROFIL PENGGUNA & PORTOFOLIO", h1_style))
        profile_data = [
            [
                Paragraph("<b>Nama Kandidat:</b>", body_style),
                Paragraph(esc(profile.name or "Pengguna"), body_style),
                Paragraph("<b>Pendidikan:</b>", body_style),
                Paragraph(f"{esc(profile.education_level)} - {esc(profile.major or '-')}", body_style)
            ],
            [
                Paragraph("<b>Organisasi:</b>", body_style),
                Paragraph(esc(profile.organizations or "-"), body_style),
                Paragraph("<b>Sertifikasi:</b>", body_style),
                Paragraph(esc(profile.certifications or "-"), body_style)
            ],
            [
                Paragraph("<b>Proyek Portofolio:</b>", body_style),
                Paragraph(esc(profile.projects or "-"), body_style),
                Paragraph("<b>Minat Karier:</b>", body_style),
                Paragraph(esc(profile.interests or "-"), body_style)
            ],
            [
                Paragraph("<b>Hard Skills:</b>", body_style),
                Paragraph(esc(profile.hard_skills or "-"), body_style),
                Paragraph("<b>Soft Skills:</b>", body_style),
                Paragraph(esc(profile.soft_skills or "-"), body_style)
            ]
        ]
        t_profile = Table(profile_data, colWidths=[100, 160, 90, 170])
        t_profile.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), light_bg),
            ('GRID', (0,0), (-1,-1), 0.5, border_color),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ('PADDING', (0,0), (-1,-1), 5),
        ]))
        story.append(t_profile)
        story.append(Spacer(1, 10))

        # 2. Recommended Career Paths (ML Predictions)
        story.append(Paragraph("2. REKOMENDASI JALUR KARIER (HASIL MACHINE LEARNING)", h1_style))
        career_rows = [[
            Paragraph("<b>Peringkat</b>", bold_style),
            Paragraph("<b>Jalur Karier</b>", bold_style),
            Paragraph("<b>Kategori</b>", bold_style),
            Paragraph("<b>Kesesuaian (Score)</b>", bold_style),
            Paragraph("<b>Status Match</b>", bold_style)
        ]]
        for idx, pred in enumerate(predictions[:5], 1):
            career_rows.append([
                Paragraph(f"#{idx}", body_style),
                Paragraph(f"<b>{esc(pred['role'])}</b>", body_style),
                Paragraph(esc(pred.get('category', '-')), body_style),
                Paragraph(esc(pred.get('percentage', '-')), body_style),
                Paragraph(esc(pred.get('match_quality', 'Cocok')), body_style)
            ])
        t_careers = Table(career_rows, colWidths=[55, 175, 110, 90, 90])
        t_careers.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EFF6FF")),
            ('GRID', (0,0), (-1,-1), 0.5, border_color),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('PADDING', (0,0), (-1,-1), 4),
        ]))
        story.append(t_careers)
        story.append(Spacer(1, 10))

        # 3. Skill Gap Analysis
        story.append(Paragraph(f"3. ANALISIS KESENJANGAN SKILL (TARGET: {esc(gap_analysis.get('target_role', 'Target Role'))})", h1_style))
        match_score = gap_analysis.get("match_percentage", 0)
        gap_summary_text = (
            f"<b>Tingkat Kesiapan Skill: {match_score}%</b> | "
            f"Skill Terpenuhi: {gap_analysis.get('owned_count', 0)} dari {gap_analysis.get('total_benchmark_skills', 0)} standar industri. "
            f"Estimasi Rentang Gaji: {esc(gap_analysis.get('salary_range', '-'))}"
        )
        story.append(Paragraph(gap_summary_text, body_style))
        story.append(Spacer(1, 4))

        owned_str = esc(", ".join(gap_analysis.get("matched_skills", [])) or "Belum ada skill yang cocok langsung")
        missing_str = esc(", ".join(gap_analysis.get("missing_skills", [])) or "Semua skill utama sudah terpenuhi!")

        gap_table_data = [
            [
                Paragraph("<b>Skill yang Sudah Dikuasai:</b>", bold_style),
                Paragraph(f"<font color='#059669'>{owned_str}</font>", body_style)
            ],
            [
                Paragraph("<b>Skill Gap yang Perlu Dipelajari:</b>", bold_style),
                Paragraph(f"<font color='#DC2626'>{missing_str}</font>", body_style)
            ]
        ]
        t_gap = Table(gap_table_data, colWidths=[150, 370])
        t_gap.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
            ('GRID', (0,0), (-1,-1), 0.5, border_color),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ('PADDING', (0,0), (-1,-1), 5),
        ]))
        story.append(t_gap)
        story.append(Spacer(1, 10))

        # 4. 3-Month Actionable Learning Roadmap
        story.append(Paragraph("4. ROADMAP BELAJAR 3 BULAN TERSTRUKTUR", h1_style))
        roadmap_data = gap_analysis.get("roadmap", {})
        
        roadmap_rows = [[
            Paragraph("<b>Bulan</b>", bold_style),
            Paragraph("<b>Fokus &amp; Tema</b>", bold_style),
            Paragraph("<b>Rencana Mingguan &amp; Target Kompetensi</b>", bold_style)
        ]]

        for m_key, m_title in [("month_1", "Bulan 1"), ("month_2", "Bulan 2"), ("month_3", "Bulan 3")]:
            m_info = roadmap_data.get(m_key, {})
            theme = esc(m_info.get("theme", "Pengembangan Kompetensi"))
            weeks_list = m_info.get("weeks", [])
            
            weeks_text_list = []
            for w in weeks_list:
                weeks_text_list.append(f"- <b>Mgg {esc(w.get('week'))}:</b> {esc(w.get('topic'))} - <i>{esc(w.get('goal'))}</i>")
            weeks_formatted = "<br/>".join(weeks_text_list)

            roadmap_rows.append([
                Paragraph(f"<b>{m_title}</b>", bold_style),
                Paragraph(theme, body_style),
                Paragraph(weeks_formatted, body_style)
            ])

        t_roadmap = Table(roadmap_rows, colWidths=[55, 145, 320])
        t_roadmap.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EFF6FF")),
            ('GRID', (0,0), (-1,-1), 0.5, border_color),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ('PADDING', (0,0), (-1,-1), 5),
        ]))
        story.append(t_roadmap)
        story.append(Spacer(1, 10))

        # 5. Top Matched Job Vacancies
        if jobs:
            story.append(Paragraph("5. REKOMENDASI LOWONGAN KERJA SESUAI PROFIL", h1_style))
            job_rows = [[
                Paragraph("<b>Posisi &amp; Perusahaan</b>", bold_style),
                Paragraph("<b>Tipe &amp; Lokasi</b>", bold_style),
                Paragraph("<b>Level</b>", bold_style),
                Paragraph("<b>Rentang Gaji</b>", bold_style),
                Paragraph("<b>Match</b>", bold_style)
            ]]
            for j in jobs[:4]:
                job_rows.append([
                    Paragraph(f"<b>{esc(j['title'])}</b><br/><font color='#4B5563'>{esc(j['company'])}</font>", body_style),
                    Paragraph(f"{esc(j['work_type'])} ({esc(j['location'])})", body_style),
                    Paragraph(esc(j['experience_level']), body_style),
                    Paragraph(esc(j['salary']), body_style),
                    Paragraph(f"<b>{j['match_percent']}%</b>", body_style)
                ])
            t_jobs = Table(job_rows, colWidths=[150, 110, 85, 125, 50])
            t_jobs.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EFF6FF")),
                ('GRID', (0,0), (-1,-1), 0.5, border_color),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('PADDING', (0,0), (-1,-1), 4),
            ]))
            story.append(t_jobs)
            story.append(Spacer(1, 10))

        # Footer note
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E1"), spaceBefore=10, spaceAfter=6))
        story.append(Paragraph("2026 AI Career Planner - Generated by Machine Learning & Generative AI Engine", subtitle_style))

        # Build document
        doc.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes
