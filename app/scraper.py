import requests
import time
import re
import logging
from bs4 import BeautifulSoup
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)

SEMANTIC_SCHOLAR_BASE = "https://api.semanticscholar.org/graph/v1"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; AcademicResearchTracker/1.0; personal-use)"
}


def _get(url: str, params: dict = None, timeout: int = 12) -> Optional[requests.Response]:
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        return resp
    except requests.RequestException as e:
        logger.warning(f"GET {url} failed: {e}")
        return None


# ── Semantic Scholar ────────────────────────────────────────────────────────

def ss_search_author(name: str, affiliation: str = None) -> Optional[Dict]:
    query = f"{name} {affiliation}" if affiliation else name
    resp = _get(f"{SEMANTIC_SCHOLAR_BASE}/author/search", params={
        "query": query,
        "fields": "name,affiliations,hIndex,citationCount,paperCount",
        "limit": 5,
    })
    if not resp:
        return None
    authors = resp.json().get("data", [])
    return authors[0] if authors else None


def ss_get_author(author_id: str) -> Optional[Dict]:
    resp = _get(f"{SEMANTIC_SCHOLAR_BASE}/author/{author_id}", params={
        "fields": "name,affiliations,hIndex,citationCount,paperCount,externalIds"
    })
    return resp.json() if resp else None


def ss_get_papers(author_id: str, limit: int = 20) -> List[Dict]:
    resp = _get(f"{SEMANTIC_SCHOLAR_BASE}/author/{author_id}/papers", params={
        "fields": "title,year,abstract,venue,citationCount,publicationTypes",
        "limit": limit,
        "sort": "publicationDate:desc",
    })
    if not resp:
        return []
    return resp.json().get("data", [])


# ── Google Scholar ──────────────────────────────────────────────────────────

def scrape_google_scholar(url: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    match = re.search(r"user=([A-Za-z0-9_-]+)", url)
    if not match:
        return result
    try:
        resp = requests.get(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        name_el = soup.find(id="gsc_prf_in")
        if name_el:
            result["name"] = name_el.get_text(strip=True)

        aff_el = soup.find(class_="gsc_prf_il")
        if aff_el:
            result["institution"] = aff_el.get_text(strip=True)

        interests = soup.find_all("a", class_="gsc_prf_inta")
        if interests:
            result["research_interests"] = ", ".join(e.get_text(strip=True) for e in interests)

        metrics = soup.find_all("td", class_="gsc_rsb_std")
        if len(metrics) >= 3:
            try:
                result["citation_count"] = int(metrics[0].get_text(strip=True))
                result["h_index"] = int(metrics[2].get_text(strip=True))
            except ValueError:
                pass

        papers = []
        for row in soup.find_all("tr", class_="gsc_a_tr")[:15]:
            title_el = row.find("a", class_="gsc_a_at")
            year_el = row.find("td", class_="gsc_a_y")
            if title_el:
                papers.append({
                    "title": title_el.get_text(strip=True),
                    "year": year_el.get_text(strip=True) if year_el else "",
                })
        result["papers"] = papers
    except Exception as e:
        logger.warning(f"Google Scholar scrape failed: {e}")
    return result


# ── Generic faculty page ────────────────────────────────────────────────────

def scrape_faculty_page(url: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    resp = _get(url, timeout=15)
    if not resp:
        return result

    soup = BeautifulSoup(resp.text, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    bio_selectors = [
        "div.bio", "div.biography", "div#biography", "section.about",
        "div.profile-bio", "div.faculty-bio", "[class*='bio']", "[id*='bio']",
    ]
    for sel in bio_selectors:
        el = soup.select_one(sel)
        if el and len(el.get_text(strip=True)) > 80:
            result["bio"] = el.get_text(separator=" ", strip=True)[:2000]
            break

    text = soup.get_text(separator=" ")
    for pattern in [
        r"research interests?[:\s]+([^\.]{30,300}\.)",
        r"areas? of (research|interest)[:\s]+([^\.]{30,300}\.)",
    ]:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            result["research_interests"] = m.group(1 if "areas" not in pattern else 2).strip()[:400]
            break

    emails = re.findall(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text)
    for e in emails:
        if not any(x in e.lower() for x in ["noreply", "no-reply", "info@", "contact@", "support@"]):
            result["email"] = e
            break

    return result


# ── Main profile builder ────────────────────────────────────────────────────

def build_professor_profile(profile_url: str, name: str = None, institution: str = None) -> Dict[str, Any]:
    profile: Dict[str, Any] = {
        "name": name,
        "institution": institution,
        "department": None,
        "email": None,
        "research_interests": None,
        "bio": None,
        "h_index": None,
        "citation_count": None,
        "paper_count": None,
        "papers": [],
        "semantic_scholar_id": None,
        "source": None,
    }

    is_gs = "scholar.google.com" in profile_url
    is_ss = "semanticscholar.org" in profile_url

    if is_gs:
        data = scrape_google_scholar(profile_url)
        profile.update({k: v for k, v in data.items() if v is not None})
        profile["source"] = "google_scholar"
        if profile.get("name"):
            time.sleep(1)
            ss = ss_search_author(profile["name"], profile.get("institution"))
            if ss:
                profile["semantic_scholar_id"] = ss["authorId"]
                profile.setdefault("h_index", ss.get("hIndex"))
                profile.setdefault("citation_count", ss.get("citationCount"))
                profile["paper_count"] = ss.get("paperCount")
                if not profile.get("papers"):
                    time.sleep(0.5)
                    profile["papers"] = ss_get_papers(ss["authorId"])

    elif is_ss:
        m = re.search(r"/author/(\d+)", profile_url)
        if m:
            author_id = m.group(1)
            profile["semantic_scholar_id"] = author_id
            data = ss_get_author(author_id)
            if data:
                profile["name"] = data.get("name") or name
                affs = data.get("affiliations", [])
                if affs:
                    profile["institution"] = affs[0] if isinstance(affs[0], str) else affs[0].get("name", "")
                profile["h_index"] = data.get("hIndex")
                profile["citation_count"] = data.get("citationCount")
                profile["paper_count"] = data.get("paperCount")
            time.sleep(0.5)
            profile["papers"] = ss_get_papers(author_id)
            profile["source"] = "semantic_scholar"

    else:
        data = scrape_faculty_page(profile_url)
        profile.update({k: v for k, v in data.items() if v is not None})
        profile["source"] = "faculty_page"
        if name:
            time.sleep(1)
            ss = ss_search_author(name, institution)
            if ss:
                profile["semantic_scholar_id"] = ss["authorId"]
                profile["h_index"] = ss.get("hIndex")
                profile["citation_count"] = ss.get("citationCount")
                profile["paper_count"] = ss.get("paperCount")
                time.sleep(0.5)
                profile["papers"] = ss_get_papers(ss["authorId"])

    return profile


# ── Change detection ────────────────────────────────────────────────────────

def detect_changes(old: Dict, new: Dict) -> List[Dict]:
    changes = []

    old_titles = {
        (p.get("title") or p.get("paperId") or "").lower()
        for p in (old.get("papers") or [])
        if isinstance(p, dict)
    }
    for p in (new.get("papers") or []):
        if not isinstance(p, dict):
            continue
        title = p.get("title", "")
        if title and title.lower() not in old_titles:
            year = p.get("year", "")
            changes.append({
                "change_type": "new_publication",
                "description": f"New paper: {title}" + (f" ({year})" if year else ""),
                "old_value": None,
                "new_value": title,
            })

    old_c = old.get("citation_count") or 0
    new_c = new.get("citation_count") or 0
    if new_c > old_c and old_c > 0:
        changes.append({
            "change_type": "citation_increase",
            "description": f"Citations grew by {new_c - old_c} → now {new_c}",
            "old_value": str(old_c),
            "new_value": str(new_c),
        })

    old_h = old.get("h_index") or 0
    new_h = new.get("h_index") or 0
    if new_h > old_h and old_h > 0:
        changes.append({
            "change_type": "h_index_increase",
            "description": f"h-index climbed from {old_h} to {new_h}",
            "old_value": str(old_h),
            "new_value": str(new_h),
        })

    old_i = (old.get("research_interests") or "").strip().lower()
    new_i = (new.get("research_interests") or "").strip().lower()
    if old_i and new_i and old_i != new_i:
        changes.append({
            "change_type": "interests_updated",
            "description": "Research interests were updated",
            "old_value": old_i[:300],
            "new_value": new_i[:300],
        })

    return changes
