import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# 1. SKILL TAXONOMY (120+ Industry Skills Grouped by Domain)
# ---------------------------------------------------------------------------
SKILL_CATEGORIES = {
    "Languages": [
        "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "C", "Go",
        "Rust", "SQL", "R", "Kotlin", "Swift", "PHP", "Bash", "Solidity"
    ],
    "Frontend": [
        "React", "Next.js", "Angular", "Vue.js", "HTML", "CSS", "Tailwind CSS",
        "Bootstrap", "Redux", "Three.js", "Webpack", "Vite", "GSAP", "SASS"
    ],
    "Backend & APIs": [
        "Django", "FastAPI", "Flask", "Node.js", "Express.js", "Spring Boot",
        "REST API", "GraphQL", "gRPC", "Microservices", "WebSockets", "Celery",
        "OAuth", "JWT", "Gunicorn"
    ],
    "AI / ML & Data": [
        "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
        "Scikit-learn", "TensorFlow", "PyTorch", "Keras", "OpenCV", "YOLO",
        "Pandas", "NumPy", "SciPy", "SpaCy", "Hugging Face", "LangChain",
        "LLM", "RAG", "Prompt Engineering", "Spark", "Hadoop", "Tableau", "Power BI"
    ],
    "Databases": [
        "PostgreSQL", "MySQL", "MongoDB", "Redis", "SQLite", "Firebase",
        "Supabase", "Elasticsearch", "DynamoDB", "Oracle", "Cassandra"
    ],
    "Cloud & DevOps": [
        "AWS", "GCP", "Azure", "Docker", "Kubernetes", "CI/CD", "Git", "GitHub",
        "GitHub Actions", "Linux", "Nginx", "Terraform", "Jenkins", "Vercel", "Render"
    ],
    "Core CS & Practices": [
        "Data Structures", "Algorithms", "System Design", "OOP", "DBMS",
        "Operating Systems", "Computer Networks", "Agile", "Unit Testing", "Pytest", "Jest"
    ]
}

ALL_SKILLS = [skill for skills in SKILL_CATEGORIES.values() for skill in skills]

# Pre-compile boundary-safe regex patterns (handles C++, C#, Node.js, CI/CD properly)
SKILL_PATTERNS = {
    skill: re.compile(
        r"(?<![a-zA-Z0-9+#.])" + re.escape(skill) + r"(?![a-zA-Z0-9+#.])",
        re.IGNORECASE
    )
    for skill in ALL_SKILLS
}

STRONG_ACTION_VERBS = {
    "architected", "automated", "built", "created", "delivered", "deployed",
    "designed", "developed", "drove", "engineered", "enhanced", "executed",
    "implemented", "improved", "increased", "integrated", "launched", "led",
    "migrated", "optimized", "orchestrated", "pioneered", "reduced", "refactored",
    "resolved", "scaled", "shipped", "spearheaded", "streamlined", "trained"
}

WEAK_PHRASES = [
    "worked on", "helped with", "responsible for", "assisted in",
    "participated in", "familiar with", "basic knowledge", "duties included",
    "involved in", "tasked with", "tried to"
]

METRIC_REGEX = re.compile(
    r"(\b\d+(\.\d+)?\s*(%|x|ms|sec|s|k|m|b|lpa|users|requests|rps|fps|gb|mb)\b"
    r"|[$₹€£]\s*\d+[\d,\.]*|\b\d{2,}\+?)",
    re.IGNORECASE
)

# ---------------------------------------------------------------------------
# 2. TRAIN & EVALUATE CORE ML MODEL ON STARTUP
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")

data = pd.read_csv(DATASET_PATH).dropna(subset=["resume_text", "job_role"])
X = data["resume_text"].astype(str)
y = data["job_role"].astype(str)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english",
    sublinear_tf=True,
    max_features=5000
)
X_vectorized = vectorizer.fit_transform(X)

# Stratified split when all classes have >= 2 samples
stratify_arg = y if y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42, stratify=stratify_arg
)

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

_y_pred = model.predict(X_test)
MODEL_METRICS = {
    "algorithm": "TF-IDF (1-2 n-grams) + Balanced Logistic Regression",
    "dataset_samples": int(len(data)),
    "num_roles": int(y.nunique()),
    "roles_supported": sorted(y.unique().tolist()),
    "accuracy": round(float(accuracy_score(y_test, _y_pred)) * 100, 1),
    "macro_f1": round(float(f1_score(y_test, _y_pred, average="macro", zero_division=0)) * 100, 1),
    "vocab_size": int(len(vectorizer.vocabulary_))
}


# ---------------------------------------------------------------------------
# 3. EXPLAINABLE ROLE PREDICTION (Top-3 Roles + Feature Attribution)
# ---------------------------------------------------------------------------
def predict_role_detailed(text: str):
    """Returns primary role, confidence, Top-3 role distribution, and XAI top driving keywords."""
    if not text or not text.strip():
        return {
            "predicted_role": "Unknown",
            "confidence": 0.0,
            "confidence_status": "Low",
            "top_roles": [],
            "xai_keywords": []
        }

    text_vector = vectorizer.transform([text])
    probabilities = model.predict_proba(text_vector)[0]
    classes = model.classes_

    ranked_indices = np.argsort(probabilities)[::-1]
    top_idx = int(ranked_indices[0])
    predicted_role = str(classes[top_idx])
    confidence = round(float(probabilities[top_idx]) * 100, 1)

    if confidence >= 75:
        confidence_status = "High"
    elif confidence >= 45:
        confidence_status = "Medium"
    else:
        confidence_status = "Low"

    top_roles = [
        {
            "role": str(classes[int(i)]),
            "probability": round(float(probabilities[int(i)]) * 100, 1)
        }
        for i in ranked_indices[:3]
    ]

    # XAI: Compute contribution = tfidf_value * logistic_regression_weight for predicted class
    feature_names = vectorizer.get_feature_names_out()
    if model.coef_.shape[0] == 1:
        class_weights = model.coef_[0] if top_idx == 1 else -model.coef_[0]
    else:
        class_weights = model.coef_[top_idx]

    nonzero_cols = text_vector.nonzero()[1]
    contributions = []
    for col in nonzero_cols:
        impact = float(text_vector[0, col] * class_weights[col])
        if impact > 0:
            contributions.append((str(feature_names[col]), impact))

    contributions.sort(key=lambda x: x[1], reverse=True)
    max_impact = contributions[0][1] if contributions else 1.0
    xai_keywords = [
        {
            "term": term,
            "weight": round((val / max_impact) * 100, 1)
        }
        for term, val in contributions[:8]
    ]

    return {
        "predicted_role": predicted_role,
        "confidence": confidence,
        "confidence_status": confidence_status,
        "top_roles": top_roles,
        "xai_keywords": xai_keywords
    }


def predict_role(text: str):
    """Backward-compatible wrapper."""
    res = predict_role_detailed(text)
    return res["predicted_role"], res["confidence"]


# ---------------------------------------------------------------------------
# 4. SKILL EXTRACTION & TF-IDF COSINE JD MATCHING
# ---------------------------------------------------------------------------
def extract_skills(text: str):
    """Returns flat list of matched skills and category breakdown."""
    found = []
    by_category = {}
    for category, skills in SKILL_CATEGORIES.items():
        cat_matches = [s for s in skills if SKILL_PATTERNS[s].search(text)]
        if cat_matches:
            by_category[category] = cat_matches
            found.extend(cat_matches)
    return found, by_category


def compute_jd_similarity(resume_text: str, job_description: str):
    """Computes TF-IDF Cosine Similarity + dynamic JD skill gap analysis."""
    if not job_description or len(job_description.strip()) < 15:
        return {
            "has_jd": False,
            "cosine_similarity": None,
            "jd_skills_matched": [],
            "jd_skills_missing": [],
            "jd_skill_coverage": None
        }

    # Semantic TF-IDF Cosine Similarity (1-2 n-grams, English stopwords removed)
    pair_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    try:
        tfidf_matrix = pair_vec.fit_transform([resume_text, job_description])
        cos_sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    except ValueError:
        cos_sim = 0.0

    # Calibrate raw TF-IDF cosine (typically 0.15 - 0.65 for real resumes) to intuitive 0-100 scale
    calibrated_sim = min(100, round(cos_sim * 145))

    resume_skills, _ = extract_skills(resume_text)
    jd_skills, _ = extract_skills(job_description)

    resume_set = set(resume_skills)
    jd_matched = [s for s in jd_skills if s in resume_set]
    jd_missing = [s for s in jd_skills if s not in resume_set]

    if jd_skills:
        skill_coverage = round((len(jd_matched) / len(jd_skills)) * 100)
        # Blend 60% explicit JD skill coverage + 40% TF-IDF semantic cosine similarity
        overall_jd_match = round(0.60 * skill_coverage + 0.40 * calibrated_sim)
    else:
        skill_coverage = calibrated_sim
        overall_jd_match = calibrated_sim

    return {
        "has_jd": True,
        "cosine_similarity": overall_jd_match,
        "raw_cosine_pct": round(cos_sim * 100, 1),
        "jd_skills_matched": jd_matched,
        "jd_skills_missing": jd_missing,
        "jd_skill_coverage": skill_coverage
    }


# ---------------------------------------------------------------------------
# 5. DETERMINISTIC ATS FORENSICS & WEAK BULLET DETECTOR
# ---------------------------------------------------------------------------
def run_ats_forensics(text: str, page_count: int = 1):
    """Pure Python/NLP forensics: metrics, action verbs, structure, and weak bullet extraction."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)
    lower_text = text.lower()

    # Contact & Link Detection
    contacts = {
        "Email": bool(re.search(r"[\w\.-]+@[\w\.-]+\.\w+", text)),
        "Phone": bool(re.search(r"(\+?\d[\d\s\-()]{8,15})", text)),
        "GitHub": "github.com" in lower_text or "github" in lower_text,
        "LinkedIn": "linkedin.com" in lower_text or "linkedin" in lower_text,
    }

    # Core Section Detection
    sections = {
        "Education": bool(re.search(r"\b(education|university|b\.?tech|b\.?e\.?|bachelor|college)\b", lower_text)),
        "Skills": bool(re.search(r"\b(skills|technologies|tech stack|tools)\b", lower_text)),
        "Projects": bool(re.search(r"\b(projects?|personal projects?|academic projects?)\b", lower_text)),
        "Experience": bool(re.search(r"\b(experience|internship|employment|work history)\b", lower_text)),
    }

    # Bullet & Sentence Extraction for Impact Analysis
    bullet_candidates = []
    for ln in lines:
        cleaned = re.sub(r"^[•\-\*\u2022\u25cf\u25e6▪►]+\s*", "", ln).strip()
        w_len = len(cleaned.split())
        if 7 <= w_len <= 42 and not re.search(r"@|http|linkedin|github", cleaned.lower()):
            bullet_candidates.append(cleaned)

    quantified_bullets = 0
    strong_verb_bullets = 0
    weak_bullets = []

    for b in bullet_candidates:
        b_lower = b.lower()
        first_word = re.sub(r"[^a-z]", "", b_lower.split()[0]) if b_lower.split() else ""
        has_metric = bool(METRIC_REGEX.search(b))
        has_strong_verb = first_word in STRONG_ACTION_VERBS
        has_weak_phrase = any(wp in b_lower for wp in WEAK_PHRASES)

        if has_metric:
            quantified_bullets += 1
        if has_strong_verb:
            strong_verb_bullets += 1

        if (has_weak_phrase or (not has_metric and not has_strong_verb)) and len(weak_bullets) < 6:
            reason = (
                "Uses passive phrase"
                if has_weak_phrase
                else "Missing quantified metric & strong action verb"
            )
            weak_bullets.append({"text": b, "reason": reason})

    total_bullets = max(len(bullet_candidates), 1)
    quantified_pct = min(100, round((quantified_bullets / total_bullets) * 100))
    action_verb_pct = min(100, round((strong_verb_bullets / total_bullets) * 100))

    # Structure score (out of 100)
    structure_score = 0
    structure_score += sum(10 for v in contacts.values() if v)        # up to 40
    structure_score += sum(10 for v in sections.values() if v)        # up to 40
    if 300 <= word_count <= 850:
        structure_score += 15
    elif 180 <= word_count <= 1100:
        structure_score += 8
    if page_count <= 2:
        structure_score += 5

    # Impact score (out of 100)
    impact_score = min(100, round(min(quantified_pct * 1.6, 65) + min(action_verb_pct * 0.9, 35)))

    return {
        "word_count": word_count,
        "page_count": page_count,
        "contacts": contacts,
        "sections": sections,
        "total_bullets_analyzed": len(bullet_candidates),
        "quantified_bullets": quantified_bullets,
        "quantified_pct": quantified_pct,
        "action_verb_pct": action_verb_pct,
        "structure_score": min(100, structure_score),
        "impact_score": impact_score,
        "weak_bullets": weak_bullets
    }


# ---------------------------------------------------------------------------
# 6. UNIFIED HYBRID ANALYSIS PIPELINE (Core ML + Forensics + Explainable Score)
# ---------------------------------------------------------------------------
def analyze_resume_full(resume_text: str, job_description: str = "", page_count: int = 1):
    """Runs the complete deterministic ML + NLP pipeline for a single resume."""
    role_info = predict_role_detailed(resume_text)
    found_skills, skills_by_category = extract_skills(resume_text)
    jd_info = compute_jd_similarity(resume_text, job_description)
    forensics = run_ats_forensics(resume_text, page_count=page_count)

    # Skill Breadth Score (out of 100) — rewards depth across >= 12 real skills without punishing specialization
    skill_breadth_score = min(100, round((len(found_skills) / 14) * 100))

    # Weighted Explainable Composite ATS Score
    if jd_info["has_jd"]:
        jd_component = jd_info["cosine_similarity"]
        composite_score = round(
            0.40 * jd_component
            + 0.25 * forensics["impact_score"]
            + 0.20 * forensics["structure_score"]
            + 0.15 * skill_breadth_score
        )
        score_breakdown = {
            "JD & Skill Match": jd_component,
            "Quantified Impact": forensics["impact_score"],
            "ATS Structure": forensics["structure_score"],
            "Tech Stack Depth": skill_breadth_score,
            "ML Role Fit": round(role_info["confidence"])
        }
    else:
        composite_score = round(
            0.35 * skill_breadth_score
            + 0.30 * forensics["impact_score"]
            + 0.20 * forensics["structure_score"]
            + 0.15 * role_info["confidence"]
        )
        score_breakdown = {
            "Tech Stack Depth": skill_breadth_score,
            "Quantified Impact": forensics["impact_score"],
            "ATS Structure": forensics["structure_score"],
            "ML Role Fit": round(role_info["confidence"]),
            "Action Verbs": forensics["action_verb_pct"]
        }

    if composite_score >= 82:
        ats_status = "Excellent"
    elif composite_score >= 68:
        ats_status = "Good"
    elif composite_score >= 50:
        ats_status = "Average"
    else:
        ats_status = "Needs Work"

    # Dynamic Actionable Suggestions (Zero hardcoded Django/PostgreSQL bias!)
    suggestions = []
    if jd_info["has_jd"] and jd_info["jd_skills_missing"]:
        top_missing = ", ".join(jd_info["jd_skills_missing"][:5])
        suggestions.append(f"Add JD-required skills you have experience with: {top_missing}.")
    if forensics["quantified_pct"] < 35:
        suggestions.append(
            f"Only {forensics['quantified_pct']}% of your bullet points contain numbers/metrics — add measurable impact (%, latency, scale)."
        )
    if forensics["action_verb_pct"] < 35:
        suggestions.append("Start bullet points with strong engineering verbs (Architected, Optimized, Deployed, Reduced) instead of passive phrases.")
    if not forensics["contacts"]["GitHub"]:
        suggestions.append("Add a clickable GitHub profile link so technical reviewers can inspect your code.")
    if not forensics["contacts"]["LinkedIn"]:
        suggestions.append("Include your LinkedIn profile URL in the header.")
    if forensics["word_count"] < 280:
        suggestions.append("Resume looks sparse — expand project architecture details and measurable outcomes.")
    elif forensics["word_count"] > 900:
        suggestions.append("Resume is text-heavy — tighten bullets to keep recruiter scan time under 10 seconds.")
    if not suggestions:
        suggestions.append("Strong baseline resume! Tailor your top 3 project bullets directly to each company's tech stack.")

    # Missing skills list for display/PDF (JD-missing if JD provided, else key role suggestions)
    missing_skills = jd_info["jd_skills_missing"] if jd_info["has_jd"] else [
        s for s in ["Docker", "CI/CD", "System Design", "Unit Testing", "PostgreSQL", "AWS", "Redis"]
        if s not in found_skills
    ]

    return {
        "score": composite_score,
        "ats": ats_status,
        "predicted_role": role_info["predicted_role"],
        "confidence": role_info["confidence"],
        "confidence_status": role_info["confidence_status"],
        "top_roles": role_info["top_roles"],
        "xai_keywords": role_info["xai_keywords"],
        "found_skills": found_skills,
        "skills_by_category": skills_by_category,
        "missing_skills": missing_skills,
        "jd_info": jd_info,
        "match_percentage": jd_info["cosine_similarity"] if jd_info["has_jd"] else skill_breadth_score,
        "forensics": forensics,
        "score_breakdown": score_breakdown,
        "suggestions": suggestions,
        "model_metrics": MODEL_METRICS
    }