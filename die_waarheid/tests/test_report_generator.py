"""Unit tests for report generation with partial data."""

from datetime import datetime, timedelta

from src.report_generator import ReportGenerator


class TestReportGeneratorDefaults:
    def test_minimal_report_renders_without_missing_keys(self):
        generator = ReportGenerator()
        report = generator.generate_markdown_report()
        assert "DIE WAARHEID FORENSIC ANALYSIS REPORT" in report
        assert "UNKNOWN" in report

    def test_set_case_info_fills_template_fields(self):
        generator = ReportGenerator()
        now = datetime.now()
        generator.set_case_info(
            case_id="CASE_42",
            date_range=(now - timedelta(days=2), now),
            participants=["Alice", "Bob"],
            total_messages=10,
            total_audio=2,
        )
        report = generator.generate_markdown_report()
        assert "CASE_42" in report
        assert "Alice, Bob" in report
        assert "10" in report
        assert "CASE_42-" in generator.report_data["report_id"]

    def test_empty_contradictions_are_explicit(self):
        generator = ReportGenerator()
        generator.add_contradictions([])
        assert generator.report_data["contradictions"] == "No contradictions detected."

    def test_contradictions_are_rendered(self):
        generator = ReportGenerator()
        generator.add_contradictions(
            [{"statement1": "I was home", "statement2": "I was out", "explanation": "Mutually exclusive"}]
        )
        assert "I was home" in generator.report_data["contradictions"]
        assert "Mutually exclusive" in generator.report_data["contradictions"]

    def test_export_to_markdown_writes_file(self, tmp_path):
        generator = ReportGenerator()
        output = tmp_path / "report.md"
        success, message = generator.export_to_markdown(output)
        assert success, message
        assert output.exists()
        assert "DIE WAARHEID" in output.read_text(encoding="utf-8")

    def test_json_report_is_valid_json(self):
        import json

        generator = ReportGenerator()
        data = json.loads(generator.generate_json_report())
        assert data["case_info"]["case_id"] == "UNKNOWN"
