import re

def clean_text(t: str) -> str:
    t = re.sub(r"\{[a-zA-Z][^}]*\}", " ", t or "")
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"&(nbsp|amp|lt|gt|quot);?", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def to_fib(sp: float) -> int:
    return min((1, 2, 3, 5, 8, 13), key=lambda f: (abs(f - sp), f))