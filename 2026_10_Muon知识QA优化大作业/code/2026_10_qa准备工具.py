"""Knowledge-QA preparation utilities, draft 2026-10-31.
No network calls, model imports, training or writes occur on import.
These tools do not constitute the complete experiment code.
"""
import json
from collections import Counter
from pathlib import Path

LABELS = ("A", "B", "C", "D")

def normalize_openbookqa(row):
    """Accept official JSONL or HF main-style rows; drop fact/explanation fields."""
    ident = row.get("id")
    if not isinstance(ident, str) or not ident.strip():
        raise ValueError("Missing non-empty official string id")
    question = row.get("question")
    if isinstance(question, dict):
        stem = question.get("stem")
        choices = question.get("choices")
    else:
        stem = row.get("question_stem", question)
        choices = row.get("choices")
    if not isinstance(stem, str) or not stem.strip():
        raise ValueError("Missing question stem: " + ident)
    if isinstance(choices, dict):
        labels, texts = choices.get("label", []), choices.get("text", [])
        if len(labels) != len(texts):
            raise ValueError("Choice labels and texts differ in length: " + ident)
        pairs = list(zip(labels, texts))
    elif isinstance(choices, list):
        pairs = [(x.get("label"), x.get("text")) for x in choices]
    else:
        raise ValueError("Unsupported choices schema: " + ident)
    if len(pairs) != 4 or len(set(k for k, _ in pairs)) != 4:
        raise ValueError("Expected four distinct options: " + ident)
    by_label = dict(pairs)
    if set(by_label) != set(LABELS):
        raise ValueError("Options must have A/B/C/D labels: " + ident)
    if any(not isinstance(v, str) or not v.strip() for v in by_label.values()):
        raise ValueError("Empty option: " + ident)
    answer = row.get("answerKey", row.get("answer_label"))
    if answer not in LABELS:
        raise ValueError("Missing or invalid answer label: " + ident)
    return {"id": ident, "question": stem.strip(),
            "choices": {key: by_label[key].strip() for key in LABELS},
            "answer_label": answer}

def render_prompt(row):
    """Use a normalized row; never insert answer/fact fields into the prompt."""
    choices = row["choices"]
    lines = ["Question: " + row["question"]]
    lines.extend(key + ". " + choices[key] for key in LABELS)
    return "\n".join(lines) + "\nAnswer:"

def encode_answer_candidates(tokenizer, row):
    """One explicit concatenation protocol for training and candidate scoring.
    Caller must inspect decoding, lengths, truncation and model special tokens.
    No assumption is made that a label is one token.
    """
    prefix = tokenizer.encode(render_prompt(row), add_special_tokens=False)
    candidates = {}
    for label in LABELS:
        suffix = tokenizer.encode(" " + label, add_special_tokens=False)
        if not prefix or not suffix:
            raise ValueError("Empty prefix/suffix encoding")
        candidates[label] = {"input_ids": prefix + suffix,
                             "labels": [-100] * len(prefix) + suffix,
                             "answer_start": len(prefix),
                             "answer_token_count": len(suffix)}
    return candidates

def audit_normalized_splits(splits):
    """Return findings; never delete, reshuffle, or silently repair records."""
    seen_ids, seen_questions = {}, {}
    report = {"splits": {}, "duplicate_ids": [], "duplicate_question_text": []}
    for split, rows in splits.items():
        counts = Counter()
        for row in rows:
            ident = row["id"]
            if ident in seen_ids:
                report["duplicate_ids"].append({"id": ident,
                   "first_split": seen_ids[ident], "second_split": split})
            else:
                seen_ids[ident] = split
            # Conservative exact-text audit; normalization is only for comparison.
            question_key = " ".join(row["question"].casefold().split())
            if question_key in seen_questions:
                report["duplicate_question_text"].append({"id": ident,
                    "first": seen_questions[question_key], "second_split": split})
            else:
                seen_questions[question_key] = {"split": split, "id": ident}
            counts[row["answer_label"]] += 1
        report["splits"][split] = {"count": sum(counts.values()),
                                  "label_counts": dict(counts)}
    return report

def parameter_group_plan(named_parameters, protected_parameter_ids):
    """Plan groups only; caller must explicitly pass embedding/output ids.
    Call named_parameters(remove_duplicate=False) when supported to retain aliases.
    Parameter objects need shape, requires_grad and numel; torch is not imported.
    """
    protected = set(protected_parameter_ids)
    by_id = {}
    for name, param in named_parameters:
        if not getattr(param, "requires_grad", False):
            continue
        ident = id(param)
        if ident not in by_id:
            by_id[ident] = {"param": param, "names": []}
        by_id[ident]["names"].append(name)
    records = []
    for ident, entry in by_id.items():
        param = entry["param"]
        shape = tuple(int(x) for x in param.shape)
        if ident in protected:
            group = "aux_adamw_decay" if len(shape) >= 2 else "aux_adamw_no_decay"
        elif len(shape) == 2:
            group = "hidden_matrix"
        elif len(shape) <= 1:
            group = "aux_adamw_no_decay"
        else:
            raise ValueError("Unexpected tensor rank; inspect manually: " + str(entry["names"]))
        records.append({"names": entry["names"], "shape": list(shape),
                        "numel": int(param.numel()), "group": group})
    return records

def accuracy_from_predictions(rows):
    """No judge model: four-way exact labels; missing/duplicate ids are errors."""
    seen, correct, total = set(), 0, 0
    for row in rows:
        ident = row["id"]
        if ident in seen:
            raise ValueError("Duplicate prediction id: " + str(ident))
        seen.add(ident)
        pred, gold = row["predicted_label"], row["answer_label"]
        if pred not in LABELS or gold not in LABELS:
            raise ValueError("Invalid label in prediction record")
        total += 1
        correct += int(pred == gold)
    if total == 0:
        raise ValueError("No evaluated questions")
    return {"correct": correct, "total": total, "accuracy": correct / total}

if __name__ == "__main__":
    print("Draft utility module only. No data downloaded and no experiment run.")
