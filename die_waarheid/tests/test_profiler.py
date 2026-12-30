"""Unit tests for the psychological profiler."""

from datetime import datetime

import pandas as pd
from src.profiler import PsychologicalProfiler

BASE = datetime(2026, 1, 1, 10, 0, 0)
MESSAGES = [
    {'sender': 'Alice', 'text': 'Hello, how are you?', 'timestamp': BASE},
    {'sender': 'Bob', 'text': 'You are stupid and useless', 'timestamp': BASE},
    {'sender': 'Alice', 'text': "You're crazy, I never said that", 'timestamp': BASE},
    {'sender': 'Bob', 'text': "I'm the victim here", 'timestamp': BASE},
    {'sender': 'Alice', 'text': 'WHY WOULD YOU DO THIS?!', 'timestamp': BASE},
]


class TestSenderProfiles:
    def test_unknown_sender_returns_minimal_profile(self):
        profiler = PsychologicalProfiler()
        assert profiler.analyze_sender("Nobody") == {'sender': 'Nobody', 'message_count': 0}

    def test_profile_counts_and_text_stats(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages(MESSAGES)
        profile = profiler.analyze_sender('Alice')

        assert profile['message_count'] == 3
        assert profile['total_characters'] == sum(len(m['text']) for m in MESSAGES if m['sender'] == 'Alice')
        assert 0 < profile['average_message_length'] <= profile['longest_message']
        assert profile['shortest_message'] <= profile['average_message_length']

    def test_vocabulary_diversity_is_bounded(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages(MESSAGES)
        diversity = profiler.analyze_sender('Alice')['vocabulary_diversity']
        assert 0.0 <= diversity <= 1.0

    def test_indicator_counts_detect_configured_phrases(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages(MESSAGES)

        bob = profiler.analyze_sender('Bob')
        alice = profiler.analyze_sender('Alice')

        assert bob['toxicity_indicators'] >= 1
        assert bob['narcissistic_indicators'] >= 1
        assert alice['gaslighting_indicators'] >= 1

    def test_caps_and_exclamation_are_detected(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages(MESSAGES)
        alice = profiler.analyze_sender('Alice')
        assert alice['caps_usage'] > 0
        assert alice['exclamation_frequency'] > 0

    def test_profile_is_cached_and_retrievable(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages(MESSAGES)
        assert profiler.get_profile('Alice')['sender'] == 'Alice'
        assert profiler.get_all_profiles()['Alice']['message_count'] == 3

    def test_profile_summary_is_human_readable(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages(MESSAGES)
        summary = profiler.generate_profile_summary('Alice')
        assert '## Profile: Alice' in summary
        assert 'Communication Style' in summary

    def test_summary_for_missing_sender(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages(MESSAGES)
        assert profiler.generate_profile_summary('Nobody') == 'No profile data for Nobody'


class TestRelationshipDynamics:
    def test_empty_messages_returns_empty(self):
        assert PsychologicalProfiler().analyze_relationship_dynamics() == {}

    def test_two_participant_dynamics(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages(MESSAGES)
        dynamics = profiler.analyze_relationship_dynamics()

        assert set(dynamics['participants']) == {'Alice', 'Bob'}
        assert dynamics['message_distribution'] == {'Alice': 3, 'Bob': 2}
        patterns = dynamics['interaction_patterns']
        assert {patterns['sender1'], patterns['sender2']} == {'Alice', 'Bob'}
        # Sender order comes from a set, so the ratio may be either direction.
        assert patterns['message_ratio'] in (1.5, 2 / 3)
        assert 0.0 <= dynamics['conflict_indicators']['overall_conflict_level'] <= 1.0
        toxicity = dynamics['conflict_indicators']
        assert toxicity['sender1_toxicity_messages'] + toxicity['sender2_toxicity_messages'] >= 1

    def test_single_participant_has_no_pairwise_patterns(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages([{'sender': 'Solo', 'text': 'alone'}])
        dynamics = profiler.analyze_relationship_dynamics()
        assert dynamics['participants'] == ['Solo']
        assert dynamics['interaction_patterns'] == {}


class TestDataFrameExport:
    def test_empty_profiles_returns_empty_frame(self):
        assert PsychologicalProfiler().export_profiles_to_dataframe().empty

    def test_exports_one_row_per_analyzed_sender(self):
        profiler = PsychologicalProfiler()
        profiler.add_messages(MESSAGES)
        profiler.analyze_sender('Alice')
        profiler.analyze_sender('Bob')

        frame = profiler.export_profiles_to_dataframe()
        assert isinstance(frame, pd.DataFrame)
        assert len(frame) == 2
        assert set(frame['sender']) == {'Alice', 'Bob'}
