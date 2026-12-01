import json
import os
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def _get_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=your_key to your .env file (or Render Environment Variables)."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is not installed. Run: pip install google-genai"
        ) from exc
    return genai.Client(api_key=api_key)


def _call_json(prompt: str, schema: dict):
    from google.genai import types

    client = _get_client()
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.4,
        ),
    )
    return json.loads(response.text)


def rewrite_weak_bullets(resume_text: str, weak_bullets: list, target_role: str, job_description: str = ""):
    """Rewrites weak resume bullets into metric-backed STAR statements."""
    bullet_lines = [b["text"] if isinstance(b, dict) else str(b) for b in weak_bullets[:5]]
    bullets_block = "\n".join(f"- {b}" for b in bullet_lines) if bullet_lines else "(Extract the 4 weakest bullets from the resume text.)"
    jd_block = job_description[:1800] if job_description else "No specific JD provided; optimize for top-tier software engineering recruiters."

    prompt = f"""You are a staff engineering hiring manager and ATS specialist.
Target Role: {target_role}

Job Description Context:
{jd_block}

Weak Bullets Detected by Local NLP Forensics:
{bullets_block}

Full Resume Context (truncated):
{resume_text[:3500]}

Task:
Rewrite 4 weak bullets into high-impact, concise, STAR-format engineering bullets.
Rules:
- Start every rewrite with a strong action verb.
- Where exact numbers are missing from the original resume, insert clear realistic placeholders in brackets like [X%] or [N ms] so the candidate fills in true data (never fabricate fake metrics silently).
- Estimate a realistic integer score_boost (between 2 and 6) if the user applies that rewrite.
"""

    schema = {
        "type": "OBJECT",
        "properties": {
            "rewrites": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "original": {"type": "STRING"},
                        "rewritten": {"type": "STRING"},
                        "why_it_works": {"type": "STRING"},
                        "score_boost": {"type": "INTEGER"},
                    },
                    "required": ["original", "rewritten", "why_it_works", "score_boost"],
                },
            },
            "summary_tip": {"type": "STRING"},
        },
        "required": ["rewrites", "summary_tip"],
    }

    return _call_json(prompt, schema)


def generate_interview_prep(resume_text: str, predicted_role: str, missing_skills: list, job_description: str = ""):
    """Generates candidate-specific technical grill questions based on actual projects & JD gaps."""
    gaps_str = ", ".join(missing_skills[:8]) if missing_skills else "System design & scalability depth"
    jd_block = job_description[:1800] if job_description else "Standard software engineering technical round."

    prompt = f"""You are a tough technical interviewer at a top tech/fintech company interviewing this candidate for a {predicted_role} role.

Candidate's Missing / Gap Skills: {gaps_str}

Job Description:
{jd_block}

Candidate Resume:
{resume_text[:4000]}

Task:
Generate 6 sharp, specific interview questions directly targeting THIS candidate's listed projects, architectural choices, and skill gaps (avoid generic textbook questions like "What is OOP?").
Include a concise 'what_interviewer_tests' note and a crisp 'ideal_answer_blueprint' (3-4 bullet points packed into a short paragraph) for each question.
"""

    schema = {
        "type": "OBJECT",
        "properties": {
            "questions": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "question": {"type": "STRING"},
                        "category": {"type": "STRING"},
                        "difficulty": {"type": "STRING"},
                        "what_interviewer_tests": {"type": "STRING"},
                        "ideal_answer_blueprint": {"type": "STRING"},
                    },
                    "required": [
                        "question",
                        "category",
                        "difficulty",
                        "what_interviewer_tests",
                        "ideal_answer_blueprint",
                    ],
                },
            },
            "recruiter_red_flag": {"type": "STRING"},
        },
        "required": ["questions", "recruiter_red_flag"],
    }

    return _call_json(prompt, schema)