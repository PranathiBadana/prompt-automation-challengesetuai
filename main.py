"""Unified runner executing Task 1, Task 2, and Task 3 sequentially with full error isolation."""

import sys
from llm_client import logger
from task1 import display_result as show_t1, execute_task_1
from task2 import display_result as show_t2, execute_task_2
from task3 import display_result as show_t3, execute_task_3


def run_all_tasks() -> int:
    """Execute all three prompt automation tasks and return an appropriate exit code."""
    tasks = [
        ("Task 1 (E-Commerce)", execute_task_1, show_t1),
        ("Task 2 (Medical Domain)", execute_task_2, show_t2),
        ("Task 3 (Quantum vs AI)", execute_task_3, show_t3),
    ]

    failures = 0
    for name, executor, presenter in tasks:
        try:
            logger.info("Starting %s...", name)
            result = executor()
            presenter(result)
            print("\n" + "=" * 65 + "\n")
        except EnvironmentError as env_err:
            logger.error("Configuration Error in %s: %s", name, env_err)
            return 1
        except Exception as exc:
            logger.error("Execution Error in %s: %s", name, exc)
            failures += 1

    return 2 if failures > 0 else 0


if __name__ == "__main__":
    sys.exit(run_all_tasks())