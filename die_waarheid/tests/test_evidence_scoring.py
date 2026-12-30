"""Unit tests for the evidence strength scoring system."""

from src.evidence_scoring import EvidenceImportance, EvidenceReliability, EvidenceScoringSystem


class TestComponentScores:
    def test_voice_note_uses_afrikaans_confidence(self):
        score = EvidenceScoringSystem().score_evidence("e1", "voice_note", afrikaans_confidence=0.95)
        assert score.authenticity_score == 95.0
        assert any("Excellent Afrikaans" in item for item in score.strengths)

    def test_low_afrikaans_confidence_is_a_weakness(self):
        score = EvidenceScoringSystem().score_evidence("e1", "transcription", afrikaans_confidence=0.3)
        assert score.authenticity_score == 30.0
        assert any("Low Afrikaans authenticity" in item for item in score.weaknesses)

    def test_text_evidence_has_lower_authenticity(self):
        score = EvidenceScoringSystem().score_evidence("e1", "chat_export")
        assert score.authenticity_score == 60.0
        assert any("Text-based evidence" in item for item in score.weaknesses)

    def test_timeline_consistency_scales_to_100(self):
        scorer = EvidenceScoringSystem()
        assert scorer.score_evidence("e1", "chat_export", timeline_consistency=0.95).timeline_consistency_score == 95.0
        assert scorer.score_evidence("e2", "chat_export", timeline_consistency=0.2).timeline_consistency_score == 20.0

    def test_stress_ratio_bands(self):
        scorer = EvidenceScoringSystem()
        consistent = scorer.score_evidence("e1", "voice_note", stress_level=100, baseline_stress=100)
        elevated = scorer.score_evidence("e2", "voice_note", stress_level=160, baseline_stress=100)
        extreme = scorer.score_evidence("e3", "voice_note", stress_level=250, baseline_stress=100)

        assert consistent.psychological_indicator_score == 80.0
        assert elevated.psychological_indicator_score == 50.0
        assert extreme.psychological_indicator_score == 30.0

    def test_zero_baseline_uses_default(self):
        score = EvidenceScoringSystem().score_evidence("e1", "voice_note", stress_level=50, baseline_stress=0)
        assert score.psychological_indicator_score == 60.0

    def test_cross_reference_bands(self):
        scorer = EvidenceScoringSystem()
        assert scorer.score_evidence("e1", "chat_export", cross_references=5).cross_reference_score == 95.0
        assert scorer.score_evidence("e2", "chat_export", cross_references=3).cross_reference_score == 80.0
        assert scorer.score_evidence("e3", "chat_export", cross_references=1).cross_reference_score == 65.0
        assert scorer.score_evidence("e4", "chat_export", cross_references=0).cross_reference_score == 40.0

    def test_forensic_flag_bands(self):
        scorer = EvidenceScoringSystem()
        assert scorer.score_evidence("e0", "voice_note", forensic_flags=[]).source_reliability_score == 90.0
        assert scorer.score_evidence("e1", "voice_note", forensic_flags=["dup"]).source_reliability_score == 70.0
        assert scorer.score_evidence("e2", "voice_note", forensic_flags=["a", "b"]).source_reliability_score == 50.0
        assert scorer.score_evidence("e3", "voice_note", forensic_flags=["a", "b", "c", "d"]).source_reliability_score == 30.0

    def test_importance_from_expert_findings(self):
        scorer = EvidenceScoringSystem()
        assert scorer.score_evidence("e1", "voice_note", expert_findings=5).importance_score == 95.0
        assert scorer.score_evidence("e2", "voice_note", expert_findings=3).importance_score == 80.0
        assert scorer.score_evidence("e3", "voice_note", expert_findings=1).importance_score == 65.0
        assert scorer.score_evidence("e4", "voice_note", expert_findings=0).importance_score == 40.0

    def test_contradictions_raise_importance_with_cap(self):
        scorer = EvidenceScoringSystem()
        raised = scorer.score_evidence("e1", "chat_export", expert_findings=5, contradictions=1)
        capped = scorer.score_evidence("e2", "chat_export", expert_findings=5, contradictions=5)
        assert raised.importance_score == 100.0
        assert capped.importance_score == 100.0


class TestRatingsAndAggregation:
    def _score(self, scorer, evidence_id, **kwargs):
        return scorer.score_evidence(evidence_id, "voice_note", **kwargs)

    def test_high_quality_evidence_is_highly_reliable_and_critical(self):
        scorer = EvidenceScoringSystem()
        score = self._score(
            scorer,
            "strong",
            afrikaans_confidence=1.0,
            timeline_consistency=1.0,
            stress_level=90,
            baseline_stress=100,
            cross_references=10,
            forensic_flags=[],
            expert_findings=5,
        )
        assert score.reliability_rating == EvidenceReliability.HIGHLY_RELIABLE
        assert score.importance_rating == EvidenceImportance.CRITICAL

    def test_poor_quality_evidence_is_unreliable(self):
        scorer = EvidenceScoringSystem()
        score = self._score(
            scorer,
            "weak",
            afrikaans_confidence=0.0,
            timeline_consistency=0.0,
            stress_level=500,
            baseline_stress=100,
            cross_references=0,
            forensic_flags=["a", "b", "c", "d"],
            expert_findings=0,
        )
        assert score.reliability_rating == EvidenceReliability.UNRELIABLE

    def test_overall_strength_is_weighted_combination(self):
        score = EvidenceScoringSystem().score_evidence("e1", "voice_note")
        expected = score.reliability_score * 0.6 + score.importance_score * 0.4
        assert score.overall_strength == expected

    def test_scores_are_retained_and_ranked(self):
        scorer = EvidenceScoringSystem()
        scorer.score_evidence("low", "chat_export")
        scorer.score_evidence("high", "voice_note", afrikaans_confidence=1.0, expert_findings=5)

        top = scorer.get_top_evidence(limit=1)
        assert len(top) == 1
        assert top[0].evidence_id == "high"
        assert [s.evidence_id for s in scorer.get_critical_evidence()] == ["high"]

    def test_summary_and_serialization(self):
        scorer = EvidenceScoringSystem()
        assert scorer.get_scoring_summary() == {"total_evidence": 0}

        score = scorer.score_evidence("e1", "voice_note", afrikaans_confidence=0.9)
        summary = scorer.get_scoring_summary()
        assert summary["total_evidence"] == 1
        assert summary["average_reliability"] > 0

        data = score.to_dict()
        assert data["evidence_id"] == "e1"
        assert data["reliability_rating"] == score.reliability_rating.value

    def test_recommendations_reflect_reliability(self):
        scorer = EvidenceScoringSystem()
        strong = scorer.score_evidence(
            "strong",
            "voice_note",
            afrikaans_confidence=1.0,
            timeline_consistency=1.0,
            cross_references=10,
            forensic_flags=[],
        )
        weak = scorer.score_evidence("weak", "chat_export", forensic_flags=["a", "b", "c", "d"], timeline_consistency=0.0)

        assert "Use as primary evidence in investigation" in strong.recommendations
        assert any("Verify authenticity" in item for item in weak.recommendations)
