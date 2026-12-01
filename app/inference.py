"""
AI Career Planner - Inference Module
Backwards-compatible API for CareerAI & integration with CareerEngine.
"""

import os
import re
import ast
from collections import Counter
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# Import new engine
from career_engine import CareerEngine, UserProfile

class CareerAI:
    def __init__(self, model_dir="models", data_dir="data/processed/Clean Dataset"):
        """
        Inisialisasi CareerAI dengan memuat model dan data yang diperlukan.
        Mengintegrasikan CareerEngine baru untuk kapabilitas analitik canggih.
        """
        self.model_dir = model_dir
        self.data_dir = data_dir
        self.engine = CareerEngine(model_dir=model_dir, data_dir=data_dir)
        
        self.model = self.engine.model
        self.tfidf = self.engine.tfidf
        self.le = self.engine.le
        self.skill_vect = self.engine.skill_vect
        self.df = self.engine.df
        self.skill_matrix = self.engine.skill_matrix

    def _clean_text(self, text: str) -> str:
        """Membersihkan teks input (lowercase, regex, strip)."""
        return self.engine.clean_text(text)

    def predict_job_role(self, user_text, top_k=5) -> List[Dict[str, Any]]:
        """
        Memprediksi pekerjaan berdasarkan deskripsi input user atau portofolio.
        """
        preds = self.engine.predict_careers(user_text, top_k=top_k)
        results = []
        for p in preds:
            results.append({
                "role": p["role"],
                "confidence_score": float(p["score"]),
                "confidence_percent": p["percentage"],
                "category": p.get("category", "General")
            })
        return results

    def recommend_skills(self, user_skills_str, top_jobs=50, top_n_recommendations=10):
        """
        Merekomendasikan skill berdasarkan input skill user menggunakan Cosine Similarity.
        """
        if self.skill_vect is None or self.skill_matrix is None or self.df is None:
            return []

        clean_input = self._clean_text(user_skills_str).replace(" ", "_")
        user_vec = self.skill_vect.transform([clean_input])
        similarity = cosine_similarity(user_vec, self.skill_matrix).ravel()
        top_indices = np.argsort(similarity)[::-1][:top_jobs]

        candidate_skills = self.df.iloc[top_indices]["skills_token_list"].tolist()

        skill_counter = Counter()
        for skill_list in candidate_skills:
            readable_skills = [str(s).replace("_", " ") for s in skill_list]
            skill_counter.update(readable_skills)

        user_tokens = {t.strip().lower() for t in user_skills_str.split(",")}
        final_recommendations = []
        for skill, count in skill_counter.most_common():
            if skill.lower() not in user_tokens:
                final_recommendations.append({"skill": skill, "relevance_count": count})
                if len(final_recommendations) >= top_n_recommendations:
                    break

        return final_recommendations

    def analyze_skill_gap(self, user_skills: List[str], target_role: str):
        """Analisis skill gap & roadmap 3 bulan."""
        return self.engine.analyze_skill_gap(user_skills, target_role)

    def get_vacancies(self, target_role: str, **kwargs):
        """Pencarian lowongan terfilter."""
        return self.engine.get_dynamic_vacancies(target_role, **kwargs)

    def generate_pdf(self, profile: UserProfile, predictions: list, gap: dict, jobs: list):
        """Ekspor hasil ke PDF."""
        return self.engine.generate_pdf_report(profile, predictions, gap, jobs)


# =============================================================================
# MAIN TESTING
# =============================================================================
if __name__ == "__main__":
    ai_system = CareerAI()
    print("Testing CareerAI...")
    sample_text = "I have experience in Python, SQL, Machine Learning with PyTorch and built a RAG app using Gemini API."
    preds = ai_system.predict_job_role(sample_text)
    for i, p in enumerate(preds, 1):
        print(f"{i}. {p['role']} ({p['confidence_percent']})")
