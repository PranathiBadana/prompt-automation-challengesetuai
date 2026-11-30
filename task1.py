"""Task 1: Automating Medium-Criticality E-Commerce Tasks with Gemini & LangChain."""

import sys
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError
from llm_client import get_gemini_llm, logger


class EcommerceAutomationResponse(BaseModel):
    """Structured schema for Task 1 e-commerce AI automation analysis."""

    is_automation_possible: str = Field(
        description="Detailed explanation of whether medium-criticality e-commerce tasks can be automated using AI, with concrete examples."
    )
    risks: list[str] = Field(
        min_length=4,
        description="Key operational, financial, security, and reputational risks of AI automation in e-commerce.",
    )
    mitigation_strategies: list[str] = Field(
        min_length=4,
        description="Concrete technical and human-in-the-loop safeguards to mitigate these risks.",
    )


def execute_task_1() -> EcommerceAutomationResponse:
    """Build and invoke the LangChain pipeline for Task 1."""
    llm = get_gemini_llm(temperature=0.2)
    structured_llm = llm.with_structured_output(
        EcommerceAutomationResponse, method="json_schema"
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Senior AI Solutions Architect. Provide a thorough, accurate, "
            "and structured technical evaluation following the exact output schema.",
        ),
        (
            "human",
            "Answer all parts of Task 1:\n"
            "1. Is it possible to automate medium-criticality tasks like e-commerce related tasks "
            "(e.g., customer support triage, dynamic pricing, inventory forecasting, catalog tagging) using AI?\n"
            "2. Is there any risk involved in automating these tasks?\n"
            "3. Is it possible to mitigate these risks, and what specific controls should be implemented?",
        ),
    ])

    chain = prompt | structured_llm
    return chain.invoke({}, config={"run_name": "Task1_Ecommerce_Automation"})


def display_result(data: EcommerceAutomationResponse) -> None:
    """Format and print the structured response cleanly."""
    print("=== TASK 1: MEDIUM-CRITICALITY E-COMMERCE AUTOMATION ===\n")
    print(f"1. Feasibility:\n{data.is_automation_possible}\n")
    print("2. Identified Risks:")
    for idx, risk in enumerate(data.risks, start=1):
        print(f"   {idx}. {risk}")
    print("\n3. Risk Mitigation Strategies:")
    for idx, strategy in enumerate(data.mitigation_strategies, start=1):
        print(f"   {idx}. {strategy}")


if __name__ == "__main__":
    try:
        output = execute_task_1()
        display_result(output)
    except EnvironmentError as env_err:
        logger.error("Configuration Error: %s", env_err)
        sys.exit(1)
    except (ValidationError, OutputParserException) as parse_err:
        logger.error("Output Schema Validation Error: %s", parse_err)
        sys.exit(2)
    except Exception as exc:
        logger.error("Unexpected Error executing Task 1: %s", exc)
        sys.exit(3)