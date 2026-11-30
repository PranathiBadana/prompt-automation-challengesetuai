"""Task 2: Automating High-Criticality Medical Tasks with Gemini & LangChain."""

import sys
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError
from llm_client import get_gemini_llm, logger


class MedicalAutomationResponse(BaseModel):
    """Structured schema strictly enforcing 5 pros and 5 cons for Task 2."""

    is_possible_and_safe: str = Field(
        description="Nuanced clinical and technical assessment of whether automating high-criticality medical tasks is possible and safe."
    )
    pros: list[str] = Field(
        min_length=5,
        max_length=5,
        description="Exactly 5 bullet points detailing the pros of AI in high-criticality medical tasks.",
    )
    cons: list[str] = Field(
        min_length=5,
        max_length=5,
        description="Exactly 5 bullet points detailing the cons of AI in high-criticality medical tasks.",
    )
    risks: list[str] = Field(
        min_length=4,
        description="Primary clinical, legal, ethical, and privacy risks.",
    )
    mitigation_strategies: list[str] = Field(
        min_length=4,
        description="Actionable technical, clinical, and regulatory safeguards to mitigate these risks.",
    )


def execute_task_2() -> MedicalAutomationResponse:
    """Build and invoke the LangChain pipeline for Task 2."""
    llm = get_gemini_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(
        MedicalAutomationResponse, method="json_schema"
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Healthcare AI Safety & Clinical Governance Specialist. "
            "Strictly adhere to all numerical list constraints in the schema.",
        ),
        (
            "human",
            "Answer all parts of Task 2:\n"
            "1. Is it possible and safe to automate high-criticality tasks like those in the medical domain "
            "(e.g., diagnostic imaging triage, clinical decision support, medication dosing)?\n"
            "2. Provide 5 bullet points each for Pros and Cons.\n"
            "3. Is there any risk? Detail the core risks.\n"
            "4. Is it possible to mitigate the risk? Provide concrete mitigation controls.",
        ),
    ])

    chain = prompt | structured_llm
    return chain.invoke({}, config={"run_name": "Task2_Medical_Automation"})


def display_result(data: MedicalAutomationResponse) -> None:
    """Format and print the structured response cleanly."""
    print("=== TASK 2: HIGH-CRITICALITY MEDICAL DOMAIN AUTOMATION ===\n")
    print(f"1. Feasibility & Safety:\n{data.is_possible_and_safe}\n")
    print("2. Pros (5 Bullet Points):")
    for item in data.pros:
        print(f"   - {item}")
    print("\n3. Cons (5 Bullet Points):")
    for item in data.cons:
        print(f"   - {item}")
    print("\n4. Identified Risks:")
    for item in data.risks:
        print(f"   - {item}")
    print("\n5. Risk Mitigation Strategies:")
    for item in data.mitigation_strategies:
        print(f"   - {item}")


if __name__ == "__main__":
    try:
        output = execute_task_2()
        display_result(output)
    except EnvironmentError as env_err:
        logger.error("Configuration Error: %s", env_err)
        sys.exit(1)
    except (ValidationError, OutputParserException) as parse_err:
        logger.error("Output Schema Validation Error: %s", parse_err)
        sys.exit(2)
    except Exception as exc:
        logger.error("Unexpected Error executing Task 2: %s", exc)
        sys.exit(3)