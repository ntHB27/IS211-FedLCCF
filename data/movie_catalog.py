"""
Movie catalog helper shared by the Central Server recommendation API and the
per-store recommendation API.

Loads public movie metadata (title, release year, genres) from item_mapping.json,
keyed by the 0-based internal item_id used everywhere in Fed-LCCF.
"""
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_MAPPING_PATH = DATA_DIR / "item_mapping.json"
DEFAULT_MODEL_DIR = DATA_DIR / "models"

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")
# MovieLens stores "Godfather, The" / "Net, The (Uomo...)" style titles
_ARTICLE_RE = re.compile(r"^(?P<body>.+?), (?P<art>The|A|An|Les|La|Le|L'|Il|El|Das|Der|Die)(?P<rest> \(.*\))?$")


def _natural_title(title: str) -> str:
    m = _ARTICLE_RE.match(title)
    if not m:
        return title
    art = m.group("art")
    sep = "" if art.endswith("'") else " "
    return f"{art}{sep}{m.group('body')}{m.group('rest') or ''}"


class MovieCatalog:
    """In-memory lookup of public movie metadata by internal item_id."""

    def __init__(self, mapping_path: Path = DEFAULT_MAPPING_PATH) -> None:
        self.mapping_path = Path(mapping_path)
        self._items: Dict[int, Dict[str, Any]] = {}
        if self.mapping_path.exists():
            raw = json.loads(self.mapping_path.read_text(encoding="utf-8"))
            for key, meta in raw.items():
                item_id = int(key)
                full_title = str(meta.get("title", f"Item {item_id}"))
                match = _YEAR_RE.search(full_title)
                year = int(match.group(1)) if match else None
                title = _natural_title(_YEAR_RE.sub("", full_title).strip() if match else full_title)
                genres = [g for g in meta.get("genres", []) if g and g != "unknown"]
                self._items[item_id] = {
                    "item_id": item_id,
                    "title": title,
                    "year": year,
                    "genres": genres,
                }

    def __len__(self) -> int:
        return len(self._items)

    def get(self, item_id: int) -> Dict[str, Any]:
        """Return metadata for item_id (a placeholder if unknown)."""
        meta = self._items.get(int(item_id))
        if meta is None:
            return {"item_id": int(item_id), "title": f"Item {item_id}", "year": None, "genres": []}
        return dict(meta)

    def search(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Case-insensitive title search; prefix matches rank before substring matches."""
        q = query.strip().lower()
        if not q:
            return []
        prefix: List[Dict[str, Any]] = []
        contains: List[Dict[str, Any]] = []
        for meta in self._items.values():
            t = meta["title"].lower()
            if t.startswith(q) or re.sub(r"^(the|a|an) ", "", t).startswith(q):
                prefix.append(meta)
            elif q in t:
                contains.append(meta)
        ranked = sorted(prefix, key=lambda m: m["title"]) + sorted(contains, key=lambda m: m["title"])
        return [dict(m) for m in ranked[: max(1, int(limit))]]


@lru_cache(maxsize=4)
def get_catalog(mapping_path: Optional[str] = None) -> MovieCatalog:
    """Cached catalog accessor."""
    return MovieCatalog(Path(mapping_path) if mapping_path else DEFAULT_MAPPING_PATH)
