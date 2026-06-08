from .tinycore import TinyCoreLM, TinyCoreConfig
from .synthetic_facts import (
    CharTokenizer,
    FactDataset,
    build_fact_examples,
    build_fact_records,
    ensure_fact_splits,
    load_fact_splits,
    split_fact_records,
)
from .eval import fact_recall_accuracy, generate_answer, normalize_answer
