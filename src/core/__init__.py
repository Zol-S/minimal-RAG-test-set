"""Shared components for RAG evaluation.

Submodules are imported explicitly (``from core.evaluator import OnTheFlyEvaluator``)
instead of being re-exported here, so lightweight scripts such as the PDF / FAISS
exporters do not have to import Ragas, OpenAI or NLTK just to reach ``core.Helper``.
"""
