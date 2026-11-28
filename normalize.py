import re
SKILL_ALIASES = {
    "powerbi": "power bi",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "js": "javascript",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "postgres": "postgresql",
    "python3": "python",
    "python 3": "python",
    "tensor flow": "tensorflow",
    "ml": "machine learning",
}


def normalize_skill(skill: str) -> str:
    s = re.sub(r"\s+", " ", str(skill).strip().lower())
    return SKILL_ALIASES.get(s, s)


def normalize_skills(skills: list[str]) -> list[str]:
    
    seen, result = set(), []
    for skill in skills:
        s = normalize_skill(skill)
        if s and s not in seen:
            seen.add(s)
            result.append(s)
    return result


def normalize_label(value: str) -> str:
    s = str(value).strip().lower()
    return re.sub(r"[\s\-]+", "_", s)