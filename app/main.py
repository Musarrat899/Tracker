import os
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, Request, Form, BackgroundTasks
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from .database import Base, engine, SessionLocal, get_db
from .models import Professor, ProfileSnapshot, ProfileChange, ResearchTopic, ProfessorMatch
from . import scraper, ai_engine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Startup / Scheduler ─────────────────────────────────────────────────────

def _refresh_all_job():
    db = SessionLocal()
    try:
        professors = db.query(Professor).filter(Professor.active.is_(True)).all()
        for prof in professors:
            _do_refresh(prof, db)
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    interval = int(os.getenv("REFRESH_INTERVAL_HOURS", "24"))
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        sched = BackgroundScheduler()
        sched.add_job(_refresh_all_job, "interval", hours=interval, id="refresh_all")
        sched.start()
        app.state.scheduler = sched
    except Exception as e:
        logger.warning(f"Scheduler not started: {e}")
    yield
    if hasattr(app.state, "scheduler"):
        app.state.scheduler.shutdown(wait=False)


app = FastAPI(title="Professor Tracker", lifespan=lifespan)
Base.metadata.create_all(bind=engine)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Jinja2 filters ───────────────────────────────────────────────────────────

def score_color(score):
    if score is None:
        return "secondary"
    if score >= 80:
        return "success"
    if score >= 60:
        return "warning"
    if score >= 40:
        return "info"
    return "secondary"


def ago(dt: datetime) -> str:
    if not dt:
        return "never"
    diff = datetime.utcnow() - dt
    if diff.days > 30:
        return dt.strftime("%b %d, %Y")
    if diff.days > 0:
        return f"{diff.days}d ago"
    hours = diff.seconds // 3600
    if hours > 0:
        return f"{hours}h ago"
    mins = diff.seconds // 60
    return f"{mins}m ago" if mins > 0 else "just now"


import jinja2 as _j2
_jenv = _j2.Environment(loader=_j2.FileSystemLoader("templates"), autoescape=_j2.select_autoescape())
_jenv.filters["score_color"] = score_color
_jenv.filters["ago"] = ago
templates = Jinja2Templates(env=_jenv)


# ── Core refresh logic ───────────────────────────────────────────────────────

def _latest_snapshot(db: Session, professor_id: int) -> Optional[ProfileSnapshot]:
    return (
        db.query(ProfileSnapshot)
        .filter(ProfileSnapshot.professor_id == professor_id)
        .order_by(ProfileSnapshot.snapshot_date.desc())
        .first()
    )


def _do_refresh(professor: Professor, db: Session) -> bool:
    try:
        new_data = scraper.build_professor_profile(
            professor.profile_url, professor.name, professor.institution
        )

        prev = _latest_snapshot(db, professor.id)
        old_data: dict = {}
        if prev:
            old_data = {
                "papers": prev.papers or [],
                "citation_count": prev.citation_count,
                "h_index": prev.h_index,
                "research_interests": prev.research_interests,
            }

        snap = ProfileSnapshot(
            professor_id=professor.id,
            paper_count=new_data.get("paper_count") or len(new_data.get("papers") or []),
            citation_count=new_data.get("citation_count"),
            h_index=new_data.get("h_index"),
            papers=new_data.get("papers") or [],
            research_interests=new_data.get("research_interests"),
            raw_data=new_data,
        )
        db.add(snap)

        for field in ("name", "institution", "department", "research_interests", "bio",
                      "h_index", "citation_count", "paper_count", "email", "semantic_scholar_id"):
            val = new_data.get(field)
            if val is not None:
                if field in ("name", "email", "semantic_scholar_id"):
                    if not getattr(professor, field):
                        setattr(professor, field, val)
                else:
                    setattr(professor, field, val)

        professor.last_checked = datetime.utcnow()

        if old_data:
            snap_data = {
                "papers": new_data.get("papers") or [],
                "citation_count": new_data.get("citation_count"),
                "h_index": new_data.get("h_index"),
                "research_interests": new_data.get("research_interests"),
            }
            for ch in scraper.detect_changes(old_data, snap_data):
                db.add(ProfileChange(
                    professor_id=professor.id,
                    change_type=ch["change_type"],
                    description=ch["description"],
                    old_value=ch.get("old_value"),
                    new_value=ch.get("new_value"),
                ))

        db.commit()
        return True
    except Exception as e:
        db.rollback()
        logger.error(f"Refresh failed for professor {professor.id}: {e}")
        return False


def _refresh_bg(professor_id: int):
    db = SessionLocal()
    try:
        prof = db.get(Professor, professor_id)
        if prof:
            _do_refresh(prof, db)
    finally:
        db.close()


def _compute_match_bg(professor_id: int, topic_id: int):
    db = SessionLocal()
    try:
        prof = db.get(Professor, professor_id)
        topic = db.get(ResearchTopic, topic_id)
        if not prof or not topic:
            return
        snap = _latest_snapshot(db, professor_id)
        prof_data = {
            "name": prof.name, "institution": prof.institution,
            "department": prof.department, "research_interests": prof.research_interests,
            "bio": prof.bio, "h_index": prof.h_index, "citation_count": prof.citation_count,
            "papers": snap.papers if snap else [],
        }
        topic_data = {"title": topic.title, "description": topic.description, "keywords": topic.keywords}
        result = ai_engine.compute_match_score(prof_data, topic_data)
        if not result:
            return
        existing = (
            db.query(ProfessorMatch)
            .filter_by(professor_id=professor_id, topic_id=topic_id)
            .first()
        )
        if existing:
            existing.match_score = result.get("match_score")
            existing.match_reasons = result
            existing.computed_at = datetime.utcnow()
        else:
            db.add(ProfessorMatch(
                professor_id=professor_id, topic_id=topic_id,
                match_score=result.get("match_score"), match_reasons=result,
            ))
        db.commit()
    finally:
        db.close()


def _compute_all_bg(topic_id: int):
    db = SessionLocal()
    try:
        topic = db.get(ResearchTopic, topic_id)
        if not topic:
            return
        professors = db.query(Professor).filter(Professor.active.is_(True)).all()
        for prof in professors:
            _compute_match_bg(prof.id, topic_id)
    finally:
        db.close()


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request, db: Session = Depends(get_db)):
    professors = db.query(Professor).filter(Professor.active.is_(True)).all()
    week_ago = datetime.utcnow() - timedelta(days=7)
    recent_changes = (
        db.query(ProfileChange)
        .filter(ProfileChange.detected_at >= week_ago)
        .order_by(ProfileChange.detected_at.desc())
        .limit(20)
        .all()
    )
    prof_map = {p.id: p for p in professors}
    for ch in recent_changes:
        ch.professor_name = prof_map.get(ch.professor_id, Professor(name="Unknown")).name

    topic = db.query(ResearchTopic).order_by(ResearchTopic.updated_at.desc()).first()
    top_matches = []
    if topic:
        raw = (
            db.query(ProfessorMatch)
            .filter(ProfessorMatch.topic_id == topic.id)
            .order_by(ProfessorMatch.match_score.desc())
            .limit(5)
            .all()
        )
        for m in raw:
            m.professor = prof_map.get(m.professor_id)
        top_matches = [m for m in raw if m.professor and m.professor.active]

    return templates.TemplateResponse(request, "dashboard.html", {
        "professors": professors,
        "recent_changes": recent_changes,
        "topic": topic,
        "top_matches": top_matches,
        "stats": {
            "total": len(professors),
            "changes_week": len(recent_changes),
            "top_score": top_matches[0].match_score if top_matches else None,
        },
        "has_api_key": bool(os.getenv("ANTHROPIC_API_KEY")),
    })


@app.get("/professors", response_class=HTMLResponse)
async def professors_list(request: Request, db: Session = Depends(get_db)):
    professors = db.query(Professor).filter(Professor.active.is_(True)).all()
    topic = db.query(ResearchTopic).order_by(ResearchTopic.updated_at.desc()).first()
    match_scores: dict = {}
    if topic:
        for m in db.query(ProfessorMatch).filter(ProfessorMatch.topic_id == topic.id).all():
            match_scores[m.professor_id] = m.match_score
    change_counts: dict = {}
    for prof in professors:
        change_counts[prof.id] = db.query(ProfileChange).filter_by(professor_id=prof.id).count()

    return templates.TemplateResponse(request, "professors.html", {
        "professors": professors,
        "match_scores": match_scores,
        "change_counts": change_counts,
        "topic": topic,
    })


@app.get("/professors/add", response_class=HTMLResponse)
async def add_professor_form(request: Request):
    return templates.TemplateResponse(request, "add_professor.html", {"error": None})


@app.post("/professors/add")
async def add_professor(
    background_tasks: BackgroundTasks,
    request: Request,
    name: str = Form(...),
    profile_url: str = Form(...),
    email: str = Form(""),
    institution: str = Form(""),
    department: str = Form(""),
    db: Session = Depends(get_db),
):
    if db.query(Professor).filter_by(profile_url=profile_url).first():
        return templates.TemplateResponse(request, "add_professor.html", {
            "error": "A professor with this URL is already tracked.",
        })
    prof = Professor(
        name=name.strip(),
        profile_url=profile_url.strip(),
        email=email.strip() or None,
        institution=institution.strip() or None,
        department=department.strip() or None,
    )
    db.add(prof)
    db.commit()
    db.refresh(prof)
    background_tasks.add_task(_refresh_bg, prof.id)
    return RedirectResponse(f"/professors/{prof.id}", status_code=303)


@app.get("/professors/{professor_id}", response_class=HTMLResponse)
async def professor_detail(professor_id: int, request: Request, db: Session = Depends(get_db)):
    prof = db.get(Professor, professor_id)
    if not prof:
        raise HTTPException(status_code=404, detail="Professor not found")
    changes = (
        db.query(ProfileChange)
        .filter_by(professor_id=professor_id)
        .order_by(ProfileChange.detected_at.desc())
        .limit(50)
        .all()
    )
    topic = db.query(ResearchTopic).order_by(ResearchTopic.updated_at.desc()).first()
    match = None
    if topic:
        match = db.query(ProfessorMatch).filter_by(professor_id=professor_id, topic_id=topic.id).first()
    snap = _latest_snapshot(db, professor_id)
    papers = (snap.papers or [])[:15] if snap else []

    return templates.TemplateResponse(request, "professor_detail.html", {
        "professor": prof,
        "changes": changes,
        "topic": topic,
        "match": match,
        "papers": papers,
        "has_api_key": bool(os.getenv("ANTHROPIC_API_KEY")),
    })


@app.post("/professors/{professor_id}/refresh")
async def refresh_professor(professor_id: int, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    if not db.get(Professor, professor_id):
        raise HTTPException(status_code=404)
    background_tasks.add_task(_refresh_bg, professor_id)
    return JSONResponse({"status": "refresh started"})


@app.post("/professors/{professor_id}/delete")
async def delete_professor(professor_id: int, db: Session = Depends(get_db)):
    prof = db.get(Professor, professor_id)
    if not prof:
        raise HTTPException(status_code=404)
    prof.active = False
    db.commit()
    return RedirectResponse("/professors", status_code=303)


@app.post("/professors/{professor_id}/compute_match")
async def compute_match(professor_id: int, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    if not db.get(Professor, professor_id):
        raise HTTPException(status_code=404)
    if not os.getenv("ANTHROPIC_API_KEY"):
        return JSONResponse({"error": "ANTHROPIC_API_KEY not set"}, status_code=400)
    topic = db.query(ResearchTopic).order_by(ResearchTopic.updated_at.desc()).first()
    if not topic:
        return JSONResponse({"error": "No research topic defined"}, status_code=400)
    background_tasks.add_task(_compute_match_bg, professor_id, topic.id)
    return JSONResponse({"status": "computing"})


@app.post("/professors/{professor_id}/generate_email")
async def generate_email(professor_id: int, db: Session = Depends(get_db)):
    prof = db.get(Professor, professor_id)
    if not prof:
        raise HTTPException(status_code=404)
    if not os.getenv("ANTHROPIC_API_KEY"):
        return JSONResponse({"error": "ANTHROPIC_API_KEY not set"}, status_code=400)
    topic = db.query(ResearchTopic).order_by(ResearchTopic.updated_at.desc()).first()
    if not topic:
        return JSONResponse({"error": "No research topic defined"}, status_code=400)

    snap = _latest_snapshot(db, professor_id)
    match = db.query(ProfessorMatch).filter_by(professor_id=professor_id, topic_id=topic.id).first()
    prof_data = {
        "name": prof.name, "institution": prof.institution,
        "research_interests": prof.research_interests, "bio": prof.bio,
        "papers": snap.papers if snap else [],
    }
    email_text = ai_engine.generate_outreach_email(prof_data, {"title": topic.title, "description": topic.description}, match.match_reasons if match else {})
    if not email_text:
        return JSONResponse({"error": "Failed to generate email"}, status_code=500)
    if match:
        match.email_draft = email_text
        db.commit()
    return JSONResponse({"email": email_text})


@app.get("/topic", response_class=HTMLResponse)
async def topic_page(request: Request, db: Session = Depends(get_db)):
    topic = db.query(ResearchTopic).order_by(ResearchTopic.updated_at.desc()).first()
    return templates.TemplateResponse(request, "topic.html", {"topic": topic})


@app.post("/topic")
async def save_topic(
    request: Request,
    title: str = Form(...),
    description: str = Form(...),
    keywords: str = Form(""),
    db: Session = Depends(get_db),
):
    topic = db.query(ResearchTopic).order_by(ResearchTopic.updated_at.desc()).first()
    if topic:
        topic.title = title.strip()
        topic.description = description.strip()
        topic.keywords = keywords.strip() or None
        topic.updated_at = datetime.utcnow()
    else:
        db.add(ResearchTopic(
            title=title.strip(),
            description=description.strip(),
            keywords=keywords.strip() or None,
        ))
    db.commit()
    return RedirectResponse("/matches", status_code=303)


@app.get("/matches", response_class=HTMLResponse)
async def matches_page(request: Request, db: Session = Depends(get_db)):
    topic = db.query(ResearchTopic).order_by(ResearchTopic.updated_at.desc()).first()
    professors = db.query(Professor).filter(Professor.active.is_(True)).all()
    prof_map = {p.id: p for p in professors}

    matches = []
    if topic:
        raw = (
            db.query(ProfessorMatch)
            .filter(ProfessorMatch.topic_id == topic.id)
            .order_by(ProfessorMatch.match_score.desc())
            .all()
        )
        for m in raw:
            p = prof_map.get(m.professor_id)
            if p and p.active:
                matches.append({"professor": p, "match": m})

    matched_ids = {m["professor"].id for m in matches}
    unmatched = [p for p in professors if p.id not in matched_ids]

    return templates.TemplateResponse(request, "matches.html", {
        "topic": topic,
        "matches": matches,
        "unmatched": unmatched,
        "professors": professors,
        "has_api_key": bool(os.getenv("ANTHROPIC_API_KEY")),
    })


@app.post("/matches/compute_all")
async def compute_all_matches(background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    if not os.getenv("ANTHROPIC_API_KEY"):
        return JSONResponse({"error": "ANTHROPIC_API_KEY not set"}, status_code=400)
    topic = db.query(ResearchTopic).order_by(ResearchTopic.updated_at.desc()).first()
    if not topic:
        return JSONResponse({"error": "No research topic defined"}, status_code=400)
    count = db.query(Professor).filter(Professor.active.is_(True)).count()
    background_tasks.add_task(_compute_all_bg, topic.id)
    return JSONResponse({"status": "started", "professor_count": count})
