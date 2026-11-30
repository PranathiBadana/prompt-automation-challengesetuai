"""Task 3: Quantum Computing Automation & AI vs. Quantum Comparison with Gemini & LangChain."""

import sys
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError
from llm_client import get_gemini_llm, logger


class QuantumVsAIResponse(BaseModel):
    """Structured schema strictly enforcing 5 comparison points for Task 3."""

    low_criticality_automation: str = Field(
        description="Feasibility of automating low-criticality tasks using Quantum Computing."
    )
    medium_criticality_automation: str = Field(
        description="Feasibility of automating medium-criticality tasks using Quantum Computing."
    )
    high_criticality_automation: str = Field(
        description="Feasibility and current NISQ hardware limits for automating high-criticality tasks using Quantum Computing."
    )
    ai_vs_quantum_comparison: list[str] = Field(
        min_length=5,
        max_length=5,
        description="Exactly 5 bullet points comparing AI technology with Quantum Computing across architecture, hardware readiness, error handling, problem suitability, and automation maturity.",
    )


def execute_task_3() -> QuantumVsAIResponse:
    """Build and invoke the LangChain pipeline for Task 3."""
    llm = get_gemini_llm(temperature=0.2)
    structured_llm = llm.with_structured_output(
        QuantumVsAIResponse, method="json_schema"
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Principal Emerging Technologies Researcher specializing in AI and Quantum Computing. "
            "Be technically rigorous and strictly obey the exact 5-bullet comparison constraint.",
        ),
        (
            "human",
            "Answer all parts of Task 3:\n"
            "1. Is it possible to automate low, medium, and high criticality tasks using Quantum Computing technology? "
            "Address each criticality tier clearly.\n"
            "2. Provide 5 bullet points each comparing AI technology with Quantum Computing.",
        ),
    ])

    chain = prompt | structured_llm
    return chain.invoke({}, config={"run_name": "Task3_Quantum_vs_AI"})


def display_result(data: QuantumVsAIResponse) -> None:
    """Format and print the structured response cleanly."""
    print("=== TASK 3: QUANTUM COMPUTING AUTOMATION & AI COMPARISON ===\n")
    print(f"1. Low-Criticality Tasks:\n{data.low_criticality_automation}\n")
    print(f"2. Medium-Criticality Tasks:\n{data.medium_criticality_automation}\n")
    print(f"3. High-Criticality Tasks:\n{data.high_criticality_automation}\n")
    print("4. AI Technology vs. Quantum Computing (5 Comparison Points):")
    for item in data.ai_vs_quantum_comparison:
        print(f"   - {item}")


if __name__ == "__main__":
    try:
        output = execute_task_3()
        display_result(output)
    except EnvironmentError as env_err:
        logger.error("Configuration Error: %s", env_err)
        sys.exit(1)
    except (ValidationError, OutputParserException) as parse_err:
        logger.error("Output Schema Validation Error: %s", parse_err)
        sys.exit(2)
    except Exception as exc:
        logger.error("Unexpected Error executing Task 3: %s", exc)
        sys.exit(3)