"""
Integrity scoring and per-student malpractice reports.

Turns the raw incident log (already stored per user in users.json) into two
things faculty actually want:

  1. A per-student REPORT -- total incidents, broken down by type, with a
     timeline. Makes the system feel complete rather than just live.
  2. An INTEGRITY SCORE (0-100) -- one number summarising exam-session risk,
     so faculty can triage who to review first.

No new data is collected. This reads what handle_video_frame already writes
to each user's malpractice_history. Drop-in for app.py.

Scoring philosophy, worth stating in the viva: the score is a TRIAGE aid, not
a verdict. It flags whose footage to review; it never accuses. Different
incident types carry different weight because a phone in frame is stronger
evidence of intent than a brief loss of face detection (which a head-turn or
bad lighting also causes). The weights are transparent and adjustable, not a
black box -- faculty can see exactly why a score is what it is.
"""

from collections import Counter
from datetime import datetime


# How much each incident type subtracts from a perfect 100.
# Phone use is deliberate; a dropped face is often innocent -> lower weight.
INCIDENT_WEIGHTS = {
    "phone": 8,        # strongest signal of intent
    "multiple_faces": 6,   # someone else in frame
    "tab_switch": 5,   # leaving the exam window is a fairly deliberate action
    "gaze_away": 3,    # weaker signal: eye-cascade is noisy, could be a glance
    "no_face": 2,      # often innocent: head-turn, lighting, leaning away
}

# Repeated incidents of the same type matter, but with diminishing weight --
# the 20th "no face" is not 10x more meaningful than the 2nd. We cap the
# contribution of any single category so one noisy signal can't zero a score.
CATEGORY_CAP = {
    "phone": 40,
    "multiple_faces": 30,
    "tab_switch": 25,
    "gaze_away": 15,
    "no_face": 20,
}


def _classify(incident_text: str) -> str:
    """Map an incident message to a type. Matches the emoji/words app.py writes."""
    text = incident_text.lower()
    if "phone" in text:
        return "phone"
    if "multiple" in text:
        return "multiple_faces"
    if "tab switch" in text:
        return "tab_switch"
    if "gaze" in text:
        return "gaze_away"
    if "no face" in text or "not visible" in text:
        return "no_face"
    return "other"


def summarise_incidents(history: list[dict]) -> dict:
    """
    Break a student's malpractice_history into counts by type.

    history is the list app.py stores per user: each item has 'incident',
    'timestamp', 'date'. Returns counts plus first/last times.
    """
    counts = Counter()
    times = []
    for item in history:
        counts[_classify(item.get("incident", ""))] += 1
        if item.get("date"):
            times.append(item["date"])

    times.sort()
    return {
        "total": len(history),
        "by_type": dict(counts),
        "phone": counts.get("phone", 0),
        "multiple_faces": counts.get("multiple_faces", 0),
        "no_face": counts.get("no_face", 0),
        "first_incident": times[0] if times else None,
        "last_incident": times[-1] if times else None,
    }


def integrity_score(history: list[dict]) -> dict:
    """
    Compute a 0-100 integrity score from a student's incident history.

    100 = clean session, no incidents. Lower = more/heavier incidents.
    Each category's penalty is capped so a single noisy signal can't dominate.

    Returns the score plus a plain-language breakdown of how it was reached,
    because a score faculty can't explain is a score they won't trust.
    """
    summary = summarise_incidents(history)
    penalty = 0
    breakdown = []

    for category, weight in INCIDENT_WEIGHTS.items():
        count = summary["by_type"].get(category, 0)
        if count == 0:
            continue
        raw = count * weight
        capped = min(raw, CATEGORY_CAP[category])
        penalty += capped
        label = category.replace("_", " ")
        breakdown.append(f"{count}x {label} (-{capped})")

    score = max(0, 100 - penalty)

    if score >= 85:
        band, action = "clean", "No review needed."
    elif score >= 60:
        band, action = "minor", "Light review suggested."
    elif score >= 35:
        band, action = "concerning", "Review recommended."
    else:
        band, action = "high risk", "Priority review."

    return {
        "score": score,
        "band": band,
        "action": action,
        "penalty": penalty,
        "breakdown": breakdown,
        "summary": summary,
    }


def student_report(user: dict) -> dict:
    """
    Full report for one student, ready for the dashboard.

    user is a record from users.json. Returns name, score, band, recommended
    action, incident breakdown, and a compact timeline of recent incidents.
    """
    history = user.get("malpractice_history", [])
    score_data = integrity_score(history)

    # Compact timeline: most recent 15, newest first, human-readable.
    timeline = []
    for item in sorted(history, key=lambda x: x.get("date", ""), reverse=True)[:15]:
        timeline.append({
            "time": item.get("timestamp", ""),
            "type": _classify(item.get("incident", "")).replace("_", " "),
            "incident": item.get("incident", ""),
            "evidence": item.get("evidence", ""),
        })

    return {
        "name": user.get("name", "Unknown"),
        "email": user.get("email", ""),
        "score": score_data["score"],
        "band": score_data["band"],
        "action": score_data["action"],
        "breakdown": score_data["breakdown"],
        "counts": score_data["summary"]["by_type"],
        "total_incidents": score_data["summary"]["total"],
        "timeline": timeline,
    }


def class_report(users: list[dict]) -> list[dict]:
    """
    Reports for every student, sorted most-at-risk first.

    This is the invigilator's triage view: whoever needs review is at the top.
    """
    reports = [student_report(u) for u in users if u.get("role") == "student"]
    reports.sort(key=lambda r: r["score"])   # lowest score = highest risk first
    return reports


if __name__ == "__main__":
    # Self-test using a roster shaped like the real users.json
    demo_users = [
        {
            "name": "Nandhini R", "email": "n1@test.com", "role": "student",
            "malpractice_history": [
                {"incident": "📱 Mobile phone detected - Nandhini using phone",
                 "timestamp": "19:40:27", "date": "2026-02-16T19:40:27"},
                {"incident": "No face detected - Nandhini not visible",
                 "timestamp": "19:40:28", "date": "2026-02-16T19:40:28"},
                {"incident": "📱 Mobile phone detected - Nandhini using phone",
                 "timestamp": "19:40:40", "date": "2026-02-16T19:40:40"},
            ],
        },
        {
            "name": "Karthik", "email": "k@test.com", "role": "student",
            "malpractice_history": [
                {"incident": "No face detected - Karthik not visible",
                 "timestamp": "19:41:00", "date": "2026-02-16T19:41:00"},
            ],
        },
        {
            "name": "Priya Kumar", "email": "p@test.com", "role": "student",
            "malpractice_history": [],
        },
    ]

    print("CLASS REPORT (most at-risk first):\n")
    for r in class_report(demo_users):
        print(f"  {r['name']:<15} score={r['score']:>3}  [{r['band']}]  "
              f"{r['action']}")
        if r["breakdown"]:
            print(f"      penalties: {', '.join(r['breakdown'])}")
        print(f"      incidents: {r['total_incidents']}  {r['counts']}")
        print()
