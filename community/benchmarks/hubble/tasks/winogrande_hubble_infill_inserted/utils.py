import json


def process_docs(dataset):
    """Hubble's process_docs also adds each sentence's twin (one word changed, opposite
    answer), which was not inserted into the training corpus. This keeps only the sentence
    of the row itself."""
    keys = ["sentence", "option1", "option2", "answer", "duplicates"]

    def process_doc(doc):
        meta = json.loads(doc["meta"])
        return {key: meta[key] for key in keys}

    return dataset.map(process_doc, remove_columns=dataset.column_names)
