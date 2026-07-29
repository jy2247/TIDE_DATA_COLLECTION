import re

import evaluate as hf_evaluate
from datasets import Dataset


pass_at_k = hf_evaluate.load("code_eval")


def process_docs(dataset: Dataset) -> Dataset:
    def _process_doc(doc):
        doc["test_list_str"] = "\n".join(doc["test_list"])
        return doc

    return dataset.map(_process_doc)


def pass_at_1(references, predictions):
    processed_predictions = []
    for pred in predictions:
        processed_predictions.append(_process_answer(_extract_code(pred)))
    results = pass_at_k.compute(
        references=list(references),
        predictions=[processed_predictions],
        k=[1],
    )
    return results[0]["pass@1"]


def _extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)\n```", text, re.DOTALL)
    return blocks[0].strip() if blocks else text.strip()


def _process_answer(text: str) -> str:
    text = text.split("```")[0]
    text = re.split(r"'?\s*\$\$?DONE\$\$?", text)[0]
    return text.replace("\\_", "_").strip()
