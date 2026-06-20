from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from datetime import datetime
from .database import Base


class Professor(Base):
    __tablename__ = "professors"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    email = Column(String(200), nullable=True)
    institution = Column(String(300), nullable=True)
    department = Column(String(200), nullable=True)
    profile_url = Column(String(500), nullable=False)
    semantic_scholar_id = Column(String(100), nullable=True)
    research_interests = Column(Text, nullable=True)
    bio = Column(Text, nullable=True)
    h_index = Column(Integer, nullable=True)
    citation_count = Column(Integer, nullable=True)
    paper_count = Column(Integer, nullable=True)
    last_checked = Column(DateTime, default=datetime.utcnow)
    added_at = Column(DateTime, default=datetime.utcnow)
    active = Column(Boolean, default=True)

    snapshots = relationship("ProfileSnapshot", back_populates="professor", cascade="all, delete-orphan")
    changes = relationship("ProfileChange", back_populates="professor", cascade="all, delete-orphan")
    matches = relationship("ProfessorMatch", back_populates="professor", cascade="all, delete-orphan")


class ProfileSnapshot(Base):
    __tablename__ = "profile_snapshots"

    id = Column(Integer, primary_key=True, index=True)
    professor_id = Column(Integer, ForeignKey("professors.id"), nullable=False)
    snapshot_date = Column(DateTime, default=datetime.utcnow)
    paper_count = Column(Integer, nullable=True)
    citation_count = Column(Integer, nullable=True)
    h_index = Column(Integer, nullable=True)
    papers = Column(JSON, nullable=True)
    research_interests = Column(Text, nullable=True)
    raw_data = Column(JSON, nullable=True)

    professor = relationship("Professor", back_populates="snapshots")


class ProfileChange(Base):
    __tablename__ = "profile_changes"

    id = Column(Integer, primary_key=True, index=True)
    professor_id = Column(Integer, ForeignKey("professors.id"), nullable=False)
    detected_at = Column(DateTime, default=datetime.utcnow)
    change_type = Column(String(100), nullable=False)
    description = Column(Text, nullable=True)
    old_value = Column(Text, nullable=True)
    new_value = Column(Text, nullable=True)

    professor = relationship("Professor", back_populates="changes")


class ResearchTopic(Base):
    __tablename__ = "research_topics"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(300), nullable=False)
    description = Column(Text, nullable=False)
    keywords = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)

    matches = relationship("ProfessorMatch", back_populates="topic", cascade="all, delete-orphan")


class ProfessorMatch(Base):
    __tablename__ = "professor_matches"

    id = Column(Integer, primary_key=True, index=True)
    professor_id = Column(Integer, ForeignKey("professors.id"), nullable=False)
    topic_id = Column(Integer, ForeignKey("research_topics.id"), nullable=False)
    match_score = Column(Float, nullable=True)
    match_reasons = Column(JSON, nullable=True)
    email_draft = Column(Text, nullable=True)
    computed_at = Column(DateTime, default=datetime.utcnow)

    professor = relationship("Professor", back_populates="matches")
    topic = relationship("ResearchTopic", back_populates="matches")
