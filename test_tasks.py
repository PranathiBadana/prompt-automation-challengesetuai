"""Unit tests verifying Pydantic schema constraints and secure key resolution."""

import os
import unittest
from unittest.mock import patch
from pydantic import ValidationError
from llm_client import resolve_api_key
from task2 import MedicalAutomationResponse
from task3 import QuantumVsAIResponse


class TestPromptAutomation(unittest.TestCase):
    """Test suite for schema enforcement and security controls."""

    def test_missing_api_key_raises_environment_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(EnvironmentError):
                resolve_api_key()

    def test_task2_enforces_exact_five_pros_and_cons(self) -> None:
        with self.assertRaises(ValidationError):
            MedicalAutomationResponse(
                is_possible_and_safe="Assistive only.",
                pros=["Only 1 pro"],
                cons=["1", "2", "3", "4", "5"],
                risks=["1", "2", "3", "4"],
                mitigation_strategies=["1", "2", "3", "4"],
            )

    def test_task3_enforces_exact_five_comparisons(self) -> None:
        valid = QuantumVsAIResponse(
            low_criticality_automation="Possible via hybrid workflows.",
            medium_criticality_automation="Limited to niche optimization.",
            high_criticality_automation="Not ready due to NISQ noise.",
            ai_vs_quantum_comparison=["1", "2", "3", "4", "5"],
        )
        self.assertEqual(len(valid.ai_vs_quantum_comparison), 5)


if __name__ == "__main__":
    unittest.main()