import json
import time
import uuid
import pdfplumber
from django.core.cache import cache
from django.http import FileResponse, HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from analyzer.ai_coach import generate_interview_prep, rewrite_weak_bullets
from analyzer.ml_model import MODEL_METRICS, analyze_resume_full
from analyzer.pdf_generator import generate_report_buffer

CACHE_TTL_SECONDS = 3600  # 1 hour

DEMO_RESUME_TEXT = """
AARAV SHARMA
aarav.sharma@email.com | +91 98765 43210 | github.com/aarav-dev | linkedin.com/in/aarav-sharma

EDUCATION
B.E. in Computer Engineering, Mumbai University (2022 - 2026) | CGPA: 8.6/10

TECHNICAL SKILLS
Languages: Python, JavaScript, TypeScript, SQL, C++
Frameworks: React, Django, FastAPI, Node.js, Tailwind CSS
AI & Data: Scikit-learn, Pandas, NumPy, OpenCV, NLP, Machine Learning
Databases & Cloud: PostgreSQL, MongoDB, Git, GitHub, Vercel, Render

PROJECTS
1. Smart Warehouse Damage Detector (FastAPI, OpenCV, Python, React)
- Worked on building a computer vision pipeline to detect damaged cardboard boxes on conveyor belts.
- Built REST API endpoints in FastAPI to handle video uploads and return bounding-box predictions in under 120 ms per frame.
- Helped with frontend integration in React and reduced manual inspection time by 45%.

2. NutriTrack Full-Stack AI Nutrition App (React, FastAPI, MongoDB, OAuth)
- Developed a full-stack nutrition tracking web app deployed on Vercel and Render with Google OAuth 2.0 authentication.
- Responsible for designing MongoDB schemas and integrating meal macro analysis for 150+ test logs.

EXPERIENCE
Software Engineering Intern — FinEdge Labs (May 2025 - Jul 2025)
- Assisted in maintaining backend Python scripts and fixing SQL query bugs.
- Participated in Agile sprint reviews and improved API response latency by 28% using query indexing.
""".strip()

DEMO_JOB_DESCRIPTION = """
Role: Software Development Engineer (Full-Stack / Backend)
Requirements:
- Strong proficiency in Python, JavaScript/TypeScript, SQL, and Data Structures & Algorithms.
- Experience building scalable REST APIs using FastAPI, Django, or Node.js.
- Frontend experience with React and modern CSS frameworks (Tailwind CSS).
- Hands-on experience with PostgreSQL, MongoDB, and Redis caching.
- Familiarity with Docker, CI/CD pipelines, AWS cloud deployments, and Unit Testing (Pytest/Jest).
- Bonus: Experience integrating Machine Learning or NLP models into production web services.
""".strip()


def _extract_pdf_text(uploaded_file):
    extracted_text = ""
    page_count = 1
    with pdfplumber.open(uploaded_file) as pdf:
        page_count = len(pdf.pages) or 1
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                extracted_text += text + "\n"
    return extracted_text.strip(), page_count


def home(request):
    return render(
        request,
        "analyzer/dashboard.html",
        {"model_metrics_json": json.dumps(MODEL_METRICS)},
    )


def upload_resume(request):
    """Keeps /upload/ working and renders the unified workspace."""
    return home(request)


@require_POST
def analyze_api(request):
    """Core Local ML + NLP Forensics endpoint (handles single, bulk, and 1-click demo mode)."""
    start_ts = time.perf_counter()
    job_description = request.POST.get("job_description", "").strip()
    is_demo = request.POST.get("demo", "").lower() == "true"

    candidates = []

    if is_demo:
        if not job_description:
            job_description = DEMO_JOB_DESCRIPTION
        analysis = analyze_resume_full(DEMO_RESUME_TEXT, job_description, page_count=1)
        report_id = uuid.uuid4().hex[:12]
        item = {
            "report_id": report_id,
            "name": "Aarav_Sharma_SDE_Resume.pdf (Demo)",
            **analysis,
        }
        cache.set(
            f"report:{report_id}",
            {"report": item, "resume_text": DEMO_RESUME_TEXT, "job_description": job_description},
            timeout=CACHE_TTL_SECONDS,
        )
        candidates.append(item)
    else:
        resumes = request.FILES.getlist("resume")
        if not resumes:
            return JsonResponse({"error": "Please upload at least one PDF resume."}, status=400)

        for resume in resumes:
            if not resume.name.lower().endswith(".pdf"):
                return JsonResponse(
                    {"error": f"Unsupported file '{resume.name}'. Please upload PDF files only."},
                    status=400,
                )
            try:
                extracted_text, page_count = _extract_pdf_text(resume)
            except Exception:
                return JsonResponse(
                    {"error": f"Could not read '{resume.name}'. Make sure it is a valid text-based PDF."},
                    status=400,
                )

            if len(extracted_text) < 40:
                return JsonResponse(
                    {
                        "error": f"'{resume.name}' looks like a scanned image PDF with no selectable text. Export it as a text PDF first."
                    },
                    status=400,
                )

            analysis = analyze_resume_full(extracted_text, job_description, page_count=page_count)
            report_id = uuid.uuid4().hex[:12]
            item = {
                "report_id": report_id,
                "name": resume.name,
                **analysis,
            }
            cache.set(
                f"report:{report_id}",
                {"report": item, "resume_text": extracted_text, "job_description": job_description},
                timeout=CACHE_TTL_SECONDS,
            )
            candidates.append(item)

    candidates.sort(key=lambda x: x["score"], reverse=True)
    processing_ms = round((time.perf_counter() - start_ts) * 1000, 1)

    return JsonResponse(
        {
            "processing_ms": processing_ms,
            "count": len(candidates),
            "demo_jd": job_description if is_demo else None,
            "results": candidates,
        }
    )


@require_POST
def ai_rewrite_api(request):
    """On-demand Gemini endpoint: rewrites weak bullets into metric-backed STAR format."""
    try:
        body = json.loads(request.body.decode("utf-8"))
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON body."}, status=400)

    report_id = body.get("report_id")
    cached = cache.get(f"report:{report_id}")
    if not cached:
        return JsonResponse({"error": "Session expired. Please re-run the analysis."}, status=404)

    try:
        data = rewrite_weak_bullets(
            resume_text=cached["resume_text"],
            weak_bullets=cached["report"]["forensics"]["weak_bullets"],
            target_role=cached["report"]["predicted_role"],
            job_description=cached["job_description"],
        )
        return JsonResponse(data)
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=500)


@require_POST
def ai_interview_api(request):
    """On-demand Gemini endpoint: generates tailored technical grill questions."""
    try:
        body = json.loads(request.body.decode("utf-8"))
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON body."}, status=400)

    report_id = body.get("report_id")
    cached = cache.get(f"report:{report_id}")
    if not cached:
        return JsonResponse({"error": "Session expired. Please re-run the analysis."}, status=404)

    try:
        data = generate_interview_prep(
            resume_text=cached["resume_text"],
            predicted_role=cached["report"]["predicted_role"],
            missing_skills=cached["report"]["missing_skills"],
            job_description=cached["job_description"],
        )
        return JsonResponse(data)
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=500)


@require_GET
def download_report(request):
    report_id = request.GET.get("id")
    cached = cache.get(f"report:{report_id}")
    if not cached:
        return HttpResponse("Report expired or not found. Please analyze again.", status=404)

    report = cached["report"]
    pdf_buffer = generate_report_buffer(report)
    safe_name = report["name"].replace(".pdf", "").replace(" ", "_")
    return FileResponse(
        pdf_buffer,
        as_attachment=True,
        filename=f"{safe_name}_ATS_Audit.pdf",
        content_type="application/pdf",
    )