import json
import os
from pathlib import Path

ROOT = Path(__file__).parent
policy = (ROOT / "data/company_leave_policy.txt").read_text(encoding="utf-8")
questions = json.loads((ROOT / "data/questions.json").read_text(encoding="utf-8"))


simulated_baseline = [
    ("15 casual leave days.", "wrong"),
    ("12 sick leave days.", "wrong"),
    ("The document does not say.", "invented"),
    ("Yes, unused casual leave can be carried forward.", "wrong"),
    ("12 paid public holidays.", "wrong"),
]

def ask_openai(prompt):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content.strip()

def main():
    use_real_llm = bool(os.getenv("OPENAI_API_KEY"))
    print("TASK 1: WHY RAG - BEFORE AND AFTER CONTEXT")
    print("Baseline mode:", "REAL LLM" if use_real_llm else "SIMULATED EXAMPLE (no API key)")
    print("-" * 72)
    print(f"{'Question':55} | {'Before':22} | After context")
    print("-" * 110)
    for i, item in enumerate(questions):
        q = item["question"]
        if use_real_llm:
            before = ask_openai("Answer briefly. Do not assume access to any private company policy. " + q)
            before_label = "review manually"
        else:
            before, before_label = simulated_baseline[i]
        after_prompt = (
            "Answer ONLY using the company policy paragraph below. "
            "If the answer is not present, say you do not have that information.\n\n"
            f"Context:\n{policy}\n\nQuestion: {q}"
        )
        after = ask_openai(after_prompt) if use_real_llm else item["answer"]
        print(f"{q}\n  BEFORE ({before_label}): {before}\n  AFTER (grounded): {after}\n")
    print("Diagram: open diagram.mmd in a Mermaid-compatible Markdown viewer.")
    print("\nWhy RAG is preferred over fine-tuning for changing company knowledge:")
    reasons = [
        "Company policies change often; RAG can use the newest document without retraining.",
        "The source documents remain the source of truth and can be updated independently.",
        "Retrieved passages make answers easier to verify and cite.",
        "RAG reduces the risk of memorizing outdated facts in model weights.",
        "Updating an index is usually cheaper and faster than fine-tuning a model."
    ]
    for line in reasons:
        print("-", line)

if __name__ == "__main__":
    main()
