
from typing import Literal

from pydantic import BaseModel, field_validator

from normalize import normalize_label, normalize_skills

# Що модель може написати іншими словами -> наше значення.
REMOTE_ALIASES = {
    "on_site": "onsite",
    "office": "onsite",
    "in_office": "onsite",
    "work_from_home": "remote",
    "wfh": "remote",
    "fully_remote": "remote",
    "unspecified": "not_specified",
    "unknown": "not_specified",
    "none": "not_specified",
}
EDUCATION_ALIASES = {
    "bachelors": "bachelor",
    "bachelor's": "bachelor",
    "bachelors_degree": "bachelor",
    "masters": "master",
    "master's": "master",
    "masters_degree": "master",
    "doctorate": "phd",
    "ph.d.": "phd",
    "unspecified": "not_specified",
    "unknown": "not_specified",
    "none": "not_specified",
}


class JobFeatures(BaseModel):
    remote: Literal["remote", "hybrid", "onsite", "not_specified"]
    skills: list[str]
    years_experience_min: int | None
    education: Literal["bachelor", "master", "phd", "not_specified"]
    salary_mentioned: bool

    @field_validator("remote", mode="before")
    @classmethod
    def _clean_remote(cls, v):
        if isinstance(v, str):
            v = normalize_label(v)
            return REMOTE_ALIASES.get(v, v)
        return v

    @field_validator("education", mode="before")
    @classmethod
    def _clean_education(cls, v):
        if isinstance(v, str):
            v = normalize_label(v)
            return EDUCATION_ALIASES.get(v, v)
        return v

    @field_validator("skills", mode="before")
    @classmethod
    def _clean_skills(cls, v):
        if isinstance(v, list):
            return normalize_skills(v)
        return v


if __name__ == "__main__":
    ok = JobFeatures.model_validate({
        "remote": "Remote ", "skills": ["Python", "python", "PowerBI", " SQL "],
        "years_experience_min": 3, "education": "Bachelor's",
        "salary_mentioned": False,
    })
    print(ok)  # remote='remote', skills=['python', 'power bi', 'sql'], education='bachelor'
    try:
        JobFeatures.model_validate({
            "remote": "somewhere", "skills": [], "years_experience_min": None,
            "education": "master", "salary_mentioned": True,
        })
    except Exception as e:
        print("Очікувана помилка:", type(e).__name__)