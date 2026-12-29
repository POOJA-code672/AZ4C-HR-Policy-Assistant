
import json
import sys
import re
from pathlib import Path

# Add the main project directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from assistant.qa import answer


def normalize_text(text):
    """Normalize text for fair comparison."""
    text = str(text).lower()
    text = text.replace(",", "")
    text = text.replace("₹", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def section_matches(actual, expected):
    """Compare section numbers instead of full section titles."""
    if expected is None:
        return actual is None

    actual_text = str(actual).strip()
    expected_text = str(expected).strip()

    return actual_text.startswith(expected_text)


def evaluate():

    file_path = Path(__file__).parent / "evaluation_qa.json"

    with open(file_path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    total = len(questions)
    passed = 0

    print("\n========== HR ASSISTANT EVALUATION ==========\n")

    for index, item in enumerate(questions, start=1):

        question = item["question"]

        # Get assistant answer
        result = answer(question)

        actual_answer = result.get("answer", "")
        actual_section = result.get("section")

        # Normalize answers
        expected_answer = normalize_text(item["expected_answer"])
        normalized_answer = normalize_text(actual_answer)

        # Check section
        section_correct = section_matches(
            actual_section,
            item["expected_section"]
        )

        # Check answer
        answer_correct = expected_answer in normalized_answer

        # Check refusal
        refusal_correct = True

        if item["should_refuse"]:
            refusal_correct = (
                actual_section is None
                and "please ask hr" in normalized_answer
            )

        # Final result
        is_correct = (
            section_correct
            and answer_correct
            and refusal_correct
        )

        if is_correct:
            passed += 1

        print(f"Question {index}: {question}")
        print(f"Assistant answer: {actual_answer}")
        print(f"Expected section: {item['expected_section']}")
        print(f"Actual section: {actual_section}")
        print(f"Section check: {'PASS' if section_correct else 'FAIL'}")
        print(f"Answer check: {'PASS' if answer_correct else 'FAIL'}")
        print(f"Overall result: {'PASS' if is_correct else 'FAIL'}")
        print("-" * 50)

    accuracy = (passed / total) * 100 if total else 0

    print("\n========== FINAL RESULTS ==========")
    print(f"Total questions: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    evaluate()
