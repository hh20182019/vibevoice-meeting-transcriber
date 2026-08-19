from pathlib import Path

from meeting_transcriber.speaker_profiles import SpeakerProfileStore


def test_speaker_profile_store_persists_and_matches_by_cosine_similarity(tmp_path: Path) -> None:
    # Given
    path = tmp_path / "speaker-profiles.json"
    store = SpeakerProfileStore.load(path)
    store.register("主持人", (1.0, 0.0, 0.0))

    # When
    store.save()
    restored = SpeakerProfileStore.load(path)

    # Then
    assert restored.speaker_count == 1
    assert restored.match((0.98, 0.1, 0.0)) == "主持人"
    assert restored.match((0.0, 1.0, 0.0)) is None


def test_speaker_profile_store_averages_multiple_enrollment_embeddings(tmp_path: Path) -> None:
    # Given
    store = SpeakerProfileStore.load(tmp_path / "speaker-profiles.json")

    # When
    store.register("销售", (1.0, 0.0))
    store.register("销售", (0.0, 1.0))

    # Then
    assert store.match((0.7, 0.7)) == "销售"
