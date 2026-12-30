"""Unit tests for the Mobitab timeline builder."""

from datetime import datetime, timedelta

from src.mobitab_builder import MobitabBuilder

T0 = datetime(2026, 1, 1, 12, 0, 0)


def audio_result(stress=60.0, pitch=55.0, silence=0.5, duration=12.5):
    return {
        'stress_level': stress,
        'pitch_volatility': pitch,
        'silence_ratio': silence,
        'intensity': {'max': -6.0},
        'duration': duration,
    }


class TestTimelineEntries:
    def test_chat_message_is_indexed_and_complete(self):
        builder = MobitabBuilder()
        builder.add_chat_message("m1", T0, "Alice", "Hello", "text")
        entry = builder.timeline_data[0]

        assert entry['Index'] == 1
        assert entry['Msg_ID'] == "m1"
        assert entry['Sender'] == "Alice"
        assert entry['Speaker_Count'] == 1
        assert entry['Message_Type'] == "text"

    def test_audio_entry_sets_flags_and_emotion(self):
        builder = MobitabBuilder()
        builder.add_audio_analysis("a1", T0, "Bob", "transcript", audio_result(), speaker_count=2)
        entry = builder.timeline_data[0]

        assert entry['Message_Type'] == "audio"
        assert entry['Speaker_Count'] == 2
        assert entry['Stress_Level'] == 60.0
        assert entry['Duration'] == 12.5
        assert entry['Forensic_Flag'] == "HIGH_STRESS|HIGH_COGNITIVE_LOAD|PITCH_VOLATILITY"
        assert entry['Tone_Emotion'] == "Stressed"

    def test_audio_entry_without_flags(self):
        builder = MobitabBuilder()
        builder.add_audio_analysis("a1", T0, "Bob", "t", audio_result(stress=10, pitch=10, silence=0.1))
        entry = builder.timeline_data[0]
        assert entry['Forensic_Flag'] == ""
        assert entry['Tone_Emotion'] == "Calm"

    def test_indices_increment_across_entries(self):
        builder = MobitabBuilder()
        builder.add_chat_message("m1", T0, "A", "one")
        builder.add_audio_analysis("a1", T0, "B", "two", audio_result())
        builder.add_chat_message("m2", T0, "A", "three")
        assert [entry['Index'] for entry in builder.timeline_data] == [1, 2, 3]


class TestEmotionInference:
    def test_bands(self):
        builder = MobitabBuilder()
        assert builder._infer_emotion(80, 0) == "Highly Stressed"
        assert builder._infer_emotion(60, 0) == "Stressed"
        assert builder._infer_emotion(40, 70) == "Anxious"
        assert builder._infer_emotion(35, 0) == "Concerned"
        assert builder._infer_emotion(10, 10) == "Calm"


class TestAiAnalysisMerge:
    def test_updates_matching_entry_only(self):
        builder = MobitabBuilder()
        builder.add_chat_message("m1", T0, "A", "first")
        builder.add_chat_message("m2", T0, "A", "second")

        builder.add_ai_analysis(
            "m2",
            {'emotion': 'negative', 'toxicity_score': 0.8, 'gaslighting_detected': True, 'contradiction_detected': False},
        )

        first, second = builder.timeline_data
        assert first['Tone_Emotion'] == ""
        assert second['Tone_Emotion'] == "negative"
        assert second['AI_Toxicity'] == 0.8
        assert second['AI_Gaslighting'] is True

    def test_unknown_id_is_a_noop(self):
        builder = MobitabBuilder()
        builder.add_chat_message("m1", T0, "A", "first")
        builder.add_ai_analysis("missing", {'emotion': 'negative'})
        assert builder.timeline_data[0]['Tone_Emotion'] == ""


class TestDataFrameAndMetadata:
    def test_empty_dataframe(self):
        assert MobitabBuilder().get_timeline_dataframe().empty

    def test_dataframe_is_sorted_and_reindexed(self):
        builder = MobitabBuilder()
        builder.add_chat_message("late", T0 + timedelta(hours=1), "A", "late")
        builder.add_chat_message("early", T0, "A", "early")

        frame = builder.get_timeline_dataframe()
        assert list(frame['Msg_ID']) == ["early", "late"]
        assert list(frame['Index']) == [1, 2]

    def test_metadata(self):
        builder = MobitabBuilder()
        builder.add_chat_message("m1", T0, "A", "x")
        builder.set_metadata("CASE_1", "Chat", ["A", "B"], (T0, T0 + timedelta(days=1)))
        assert builder.metadata['case_id'] == "CASE_1"
        assert builder.metadata['total_entries'] == 1


class TestMarkdownAndExports:
    def test_empty_markdown(self):
        assert "No entries" in MobitabBuilder().generate_markdown_report()

    def test_markdown_contains_audio_details(self):
        builder = MobitabBuilder()
        builder.add_audio_analysis("a1", T0, "Bob", "spraak", audio_result())
        markdown = builder.generate_markdown_report()
        assert "🎙️ Voice Note" in markdown
        assert "Stress Level" in markdown
        assert "Pitch Volatility" in markdown

    def test_markdown_contains_ai_warnings(self):
        builder = MobitabBuilder()
        builder.add_chat_message("m1", T0, "A", "text")
        builder.add_ai_analysis("m1", {'toxicity_score': 0.9, 'gaslighting_detected': True, 'contradiction_detected': True})
        markdown = builder.generate_markdown_report()
        assert "Toxicity Detected" in markdown
        assert "Gaslighting Pattern Detected" in markdown
        assert "Contradiction Detected" in markdown

    def test_export_to_markdown_and_csv(self, tmp_path):
        builder = MobitabBuilder()
        builder.add_chat_message("m1", T0, "A", "hello")

        ok_md, msg_md = builder.export_to_markdown(tmp_path / "timeline.md")
        ok_csv, msg_csv = builder.export_to_csv(tmp_path / "timeline.csv")

        assert ok_md, msg_md
        assert ok_csv, msg_csv
        assert (tmp_path / "timeline.md").exists()
        assert "hello" in (tmp_path / "timeline.csv").read_text(encoding="utf-8")

    def test_empty_export_fails_cleanly(self, tmp_path):
        ok, message = MobitabBuilder().export_to_csv(tmp_path / "empty.csv")
        assert ok is False
        assert "No timeline data" in message
