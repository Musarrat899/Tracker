import os
import json
import logging
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


def _client():
    import anthropic
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    return anthropic.Anthropic(api_key=key)


def _call(prompt: str, max_tokens: int = 1024) -> Optional[str]:
    client = _client()
    if not client:
        return None
    try:
        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()
    except Exception as e:
        logger.error(f"Claude call failed: {e}")
        return None


def _extract_json(text: str) -> Optional[Dict]:
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def compute_match_score(professor_data: Dict, topic: Dict) -> Optional[Dict]:
    papers_text = "\n".join(
        f"- {p.get('title', '')} ({p.get('year', '')})"
        for p in (professor_data.get("papers") or [])[:10]
        if isinstance(p, dict) and p.get("title")
    ) or "No publications available"

    abstract_snippets = ""
    for p in (professor_data.get("papers") or [])[:5]:
        if isinstance(p, dict) and p.get("abstract"):
            abstract_snippets += f"\n  Abstract: {p['abstract'][:200]}..."

    prompt = f"""You are an academic advisor evaluating research fit between a professor and a student's proposal.

## Professor
Name: {professor_data.get('name', 'Unknown')}
Institution: {professor_data.get('institution', 'Unknown')}
Research Interests: {professor_data.get('research_interests', 'Not listed')}
Bio: {(professor_data.get('bio') or 'N/A')[:400]}
h-index: {professor_data.get('h_index', 'N/A')} | Citations: {professor_data.get('citation_count', 'N/A')}

Recent Publications:
{papers_text}
{abstract_snippets}

## Student's Research Topic
Title: {topic.get('title', '')}
Description: {topic.get('description', '')}
Keywords: {topic.get('keywords', '')}

## Instructions
Evaluate how well this professor's research aligns with the student's topic.
Return ONLY valid JSON (no markdown, no extra text):
{{
  "match_score": <integer 0-100>,
  "summary": "<one concise sentence>",
  "reasons": ["<reason 1>", "<reason 2>", "<reason 3>"],
  "strongest_alignment": "<what specifically aligns>",
  "potential_concerns": "<concerns or null>"
}}

Score guide: 80-100 strong, 60-79 moderate, 40-59 weak, <40 poor fit."""

    text = _call(prompt, max_tokens=800)
    if not text:
        return None
    result = _extract_json(text)
    return result


def generate_outreach_email(professor_data: Dict, topic: Dict, match_data: Dict) -> Optional[str]:
    papers_text = "\n".join(
        f"- {p.get('title', '')} ({p.get('year', '')})"
        for p in (professor_data.get("papers") or [])[:5]
        if isinstance(p, dict) and p.get("title")
    ) or "Not available"

    alignment = (match_data or {}).get("strongest_alignment", "")

    prompt = f"""Write a professional outreach email from a graduate student to a professor about a research proposal.

## Professor
Name: {professor_data.get('name', '')}
Institution: {professor_data.get('institution', '')}
Research Interests: {professor_data.get('research_interests', '')}
Recent Papers:
{papers_text}

## Research Proposal
Title: {topic.get('title', '')}
Description: {topic.get('description', '')}

## Alignment Context
{alignment}

## Rules
- Open by referencing ONE specific recent paper or research area of theirs (not generic praise)
- Introduce yourself and proposal in 2-3 sentences
- Draw a clear, specific connection between their work and the proposal
- Close with a low-pressure ask: brief call or email exchange
- Under 260 words, formal but warm academic tone
- NO generic openers like "I am writing to express my interest"
- Start with "Subject: ..." on the first line

Output only the email text, nothing else."""

    return _call(prompt, max_tokens=700)


def summarize_changes(professor_name: str, changes: List[Dict]) -> str:
    if not changes:
        return ""
    descriptions = [c.get("description", "") for c in changes]
    if not os.getenv("ANTHROPIC_API_KEY"):
        return f"{professor_name}: {'; '.join(descriptions[:3])}"

    prompt = f"""Summarize these academic profile updates for {professor_name} in 1-2 sentences. Focus on what's significant.

Updates:
{chr(10).join('- ' + d for d in descriptions)}

Write only the summary sentence(s), no preamble."""

    result = _call(prompt, max_tokens=120)
    return result or "; ".join(descriptions[:2])
