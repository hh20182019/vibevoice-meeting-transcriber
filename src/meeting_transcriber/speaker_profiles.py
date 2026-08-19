from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

DEFAULT_SPEAKER_PROFILES_PATH: Final = (
    Path.home() / ".config" / "meeting-transcriber" / "speaker-profiles.json"
)
PROFILE_VERSION: Final = 1
MATCH_THRESHOLD: Final = 0.55
PROFILE_FORMAT_ERROR: Final = "声纹库格式无效"
PROFILE_LIST_ERROR: Final = "声纹库缺少 profiles"
PROFILE_RECORD_ERROR: Final = "声纹库中的讲话人记录无效"
PROFILE_VECTOR_ERROR: Final = "声纹库中的嵌入向量无效"
EMPTY_NAME_ERROR: Final = "讲话人名称不能为空"
DIMENSION_ERROR: Final = "声纹嵌入维度不一致"
ZERO_VECTOR_ERROR: Final = "声纹嵌入向量不能为零"


@dataclass(frozen=True, slots=True)
class SpeakerProfile:
    embedding: tuple[float, ...]
    sample_count: int


class SpeakerProfileStore:
    path: Path
    _profiles: dict[str, SpeakerProfile]

    def __init__(self, path: Path, profiles: dict[str, SpeakerProfile]) -> None:
        self.path = path
        self._profiles = profiles

    @property
    def speaker_count(self) -> int:
        return len(self._profiles)

    @classmethod
    def load(cls, path: Path = DEFAULT_SPEAKER_PROFILES_PATH) -> SpeakerProfileStore:
        if not path.is_file():
            return cls(path, {})
        raw = cast("object", json.loads(path.read_text(encoding="utf-8")))
        if not isinstance(raw, dict):
            raise TypeError(PROFILE_FORMAT_ERROR)
        raw_data = cast("dict[str, object]", raw)
        raw_profiles_value = raw_data.get("profiles")
        if not isinstance(raw_profiles_value, dict):
            raise TypeError(PROFILE_LIST_ERROR)
        raw_profiles = cast("dict[str, object]", raw_profiles_value)
        profiles: dict[str, SpeakerProfile] = {}
        for name, raw_profile in raw_profiles.items():
            if not isinstance(raw_profile, dict):
                raise TypeError(PROFILE_RECORD_ERROR)
            profile_data = cast("dict[str, object]", raw_profile)
            raw_embedding = profile_data.get("embedding")
            sample_count = profile_data.get("sample_count", 1)
            if not isinstance(raw_embedding, list) or not isinstance(sample_count, int):
                raise TypeError(PROFILE_VECTOR_ERROR)
            embedding_values: list[float] = []
            for value in cast("list[object]", raw_embedding):
                if not isinstance(value, int | float):
                    raise TypeError(PROFILE_VECTOR_ERROR)
                embedding_values.append(float(value))
            if sample_count < 1:
                raise TypeError(PROFILE_VECTOR_ERROR)
            profiles[name] = SpeakerProfile(
                embedding=_normalize(tuple(embedding_values)),
                sample_count=sample_count,
            )
        return cls(path, profiles)

    def register(self, name: str, embedding: tuple[float, ...]) -> None:
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError(EMPTY_NAME_ERROR)
        vector = _normalize(embedding)
        previous = self._profiles.get(normalized_name)
        if previous is None:
            self._profiles[normalized_name] = SpeakerProfile(vector, 1)
            return
        if len(previous.embedding) != len(vector):
            raise ValueError(DIMENSION_ERROR)
        total = previous.sample_count + 1
        averaged = tuple(
            (old_value * previous.sample_count + new_value) / total
            for old_value, new_value in zip(previous.embedding, vector, strict=True)
        )
        self._profiles[normalized_name] = SpeakerProfile(_normalize(averaged), total)

    def match(self, embedding: tuple[float, ...]) -> str | None:
        scores = self._scores(embedding)
        best_name: str | None = None
        best_score = MATCH_THRESHOLD
        for name, score in scores.items():
            if score > best_score:
                best_name = name
                best_score = score
        return best_name

    def match_distinct(self, embeddings: tuple[tuple[float, ...], ...]) -> tuple[str | None, ...]:
        scores = tuple(self._scores(embedding) for embedding in embeddings)

        def assign(
            index: int,
            used_names: frozenset[str],
            labels: tuple[str | None, ...],
            total_score: float,
        ) -> tuple[float, tuple[str | None, ...]]:
            if index == len(scores):
                return total_score, labels
            best = assign(index + 1, used_names, (*labels, None), total_score)
            for name, score in scores[index].items():
                if name in used_names or score <= MATCH_THRESHOLD:
                    continue
                candidate = assign(
                    index + 1,
                    used_names | {name},
                    (*labels, name),
                    total_score + score,
                )
                if candidate[0] > best[0]:
                    best = candidate
            return best

        return assign(0, frozenset(), (), 0.0)[1]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": PROFILE_VERSION,
            "profiles": {
                name: {
                    "embedding": list(profile.embedding),
                    "sample_count": profile.sample_count,
                }
                for name, profile in sorted(self._profiles.items())
            },
        }
        temporary_path = self.path.with_suffix(f"{self.path.suffix}.tmp")
        _ = temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _ = temporary_path.replace(self.path)

    def _scores(self, embedding: tuple[float, ...]) -> dict[str, float]:
        vector = _normalize(embedding)
        return {
            name: sum(left * right for left, right in zip(profile.embedding, vector, strict=True))
            for name, profile in self._profiles.items()
            if len(profile.embedding) == len(vector)
        }


def _normalize(embedding: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.sqrt(sum(value * value for value in embedding))
    if norm == 0.0:
        raise ValueError(ZERO_VECTOR_ERROR)
    return tuple(value / norm for value in embedding)
