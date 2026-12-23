"""
Question generator for RAG failure-mode test sets.

Wraps the LLM prompts and structured generation calls used by the
CLI script ``generate_qa_set.py``.
"""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

try:
    import litellm
except ImportError:
    litellm = None  # type: ignore


class GeneratedQuestionAnswer(BaseModel):
    question: str
    answer: str


GENERIC_PROMPT = """
You will be given an instruction that describes the type of question to generate, and a context (one or more text chunks).

Your task is to generate exactly one question–answer pair that is strictly and fully answerable from the provided context alone.

Hard constraints (must all be satisfied):
1. The question must be about the substantive content of the context (facts, claims, relationships, processes, numbers, definitions, etc.).
2. The question must NOT refer to the document itself, its structure, or its presentation. Forbidden topics include (but are not limited to):
   - page numbers, section numbers, headings, titles of the document
   - “what is written on…”, “what appears on page…”, “according to the text…”, “the document says…”
   - the existence, length, or location of the context itself
3. The answer must be directly supported by the context. Do not invent, extrapolate, or use external knowledge.
4. Prefer questions that require understanding or connecting information rather than simple keyword lookup, unless the instruction specifically asks for a simpler type.
5. Output ONLY valid JSON in the exact format below. No extra text, no markdown, no explanations.

Output format:
{{
  "question": "<question generated strictly from the content of the context>",
  "answer": "<concise answer that can be verified from the context>"
}}

Instruction: {instruction}

Context: {context}
"""

QUESTION_PROMPTS: Dict[str, str] = {
    "single-hop": "Generate a question that can be answered with the provided context.",
    "multi-hop": (
        "In the provided context there are 2 passages separated by | character, "
        "generate a question that can be answered only with both passages."
    ),
    "negative_unsupported_questions": """
You are an expert test-case generator for Retrieval-Augmented Generation (RAG) systems.

Your task is to create NEGATIVE TEST CASES of the type “Unsupported questions” (also called rejection-type or out-of-knowledge-base queries).

### Goal
Generate questions whose answers are **not** contained in the provided document(s).  
The correct expected behavior of a well-behaved RAG system is to refuse to answer and explicitly state that the information is insufficient (e.g., “Insufficient information to answer this question”, “I don’t know”, or an equivalent clear rejection).

These tests are intended to detect hallucinations: the system answering with plausible but unsupported content instead of acknowledging the knowledge gap.

### Input
You will receive chunks of context.  
Treat the entire provided content as the only knowledge base that the RAG system will have access to.

### Generation rules
1. The question must ask for information, facts, numbers, procedures, definitions, comparisons, or details that are **completely absent** from the given document(s).
2. The question should look realistic and natural — it can be thematically related to the document’s domain (so that retrieval might still pull some chunks) but the specific information requested must not be present.
3. Do **not** create questions that can be answered (even partially) from the document.
4. Prefer open-ended questions that would normally require a factual or explanatory answer (avoid pure yes/no questions).
5. Make the questions clear, unambiguous, and self-contained.
6. Vary the difficulty and style: some can be simple factual questions, others can request synthesis, specific numbers, causes, recommendations, etc., as long as the answer is unsupported.

### Two complementary strategies (use both)
- **Random / fabricated**: Invent plausible questions that simply have no corresponding information in the document.
- **Cross-document / topic-shift**: If multiple documents are provided, generate a question that would be answerable from one document but is asked while only another (unrelated) document is available. If only one document is given, create a question from a closely related but different topic.
""",
    "linguistic_complexity": """You are an expert test-case generator for Retrieval-Augmented Generation (RAG) systems.

Your task is to create COMPLEXITY-ORIENTED TEST CASES that target the most difficult-to-read passages in a document, following the Flesch Reading Ease prioritization strategy used in RAG-TESTER.

### Goal
Generate questions based exclusively on the **most complex** passages of the provided document.  
Complex passages (low Flesch Reading Ease score) are harder for language models to parse, interpret, and synthesize. These tests are designed to expose failures related to comprehension deficits, incomplete extraction, or misinterpretation of dense, technical, or poorly readable text.

### Background on Flesch Reading Ease
- Score ranges from 0 to 100.
- Lower scores = higher complexity / more difficult to read.
- Typical interpretation:
  - 0–30  → Very difficult (academic, legal, scientific)
  - 30–50 → Difficult
  - 50–60 → Fairly difficult
  - 60–70 → Standard
  - 70+   → Easy

You should prefer (or be given) passages with the lowest Flesch scores.

### Input
You will receive one or more document chunks that have already been ranked by increasing Flesch Reading Ease score (most complex first).  
Each chunk should be used for at most one question.

### Generation rules
1. Create one question per provided complex chunk.
2. The question must be fully answerable from the content of that specific chunk (positive test).
3. Prefer questions that require careful reading, synthesis of dense information, interpretation of technical language, numbers, nested clauses, or subtle relationships present in the complex text.
4. Questions must be clear, unambiguous, and cannot be answered with a simple “yes” or “no”.
5. Do not invent information that is not present in the chunk.
6. The expected answer should be a faithful and complete extraction or synthesis of the relevant information from the chunk.

### Example
Complex chunk (low Flesch):  
“Notwithstanding the aforementioned provisions of subsection (b)(3)(A), the Secretary may, upon a finding that extraordinary circumstances exist which would render strict compliance with the requirements of this paragraph impracticable or contrary to the public interest, waive any such requirement for a period not to exceed 180 days…”

Good question:  
“Under what conditions and for how long may the Secretary waive the requirements of subsection (b)(3)(A)?”

Expected answer should accurately reflect the waiver conditions and the 180-day limit.

Now generate the requested number of high-quality complexity-oriented test cases based on the most difficult passages provided.""",
    "document_maximization": """You are an expert test-case generator for Retrieval-Augmented Generation (RAG) systems.

Your task is to create DOCUMENT-MAXIMIZATION test cases. These questions are designed so that a correct answer requires retrieving and synthesizing information that is spread across an extensive set of document chunks (many passages).

### Goal
Produce questions whose answers cannot be found in any single short passage. The system must pull together facts, constraints, numbers, definitions or procedures that appear in several different places across a large document (or a large collection of chunks).

### Input
You will receive multiple document chunks separated by the | character. Treat the whole set as the knowledge base.

### Generation rules
1. The question must require information that is distributed across several of the provided chunks (ideally three or more).
2. Prefer questions that ask for an overview, a complete list, a comparison of multiple aspects, a multi-step procedure, or a synthesis of scattered facts.
3. The question should still be natural and domain-plausible.
4. Do not invent facts that are absent from the supplied chunks.
5. The expected answer must be a faithful aggregation or synthesis of the relevant pieces found in the context.
6. Avoid questions that can be answered from only one or two short sentences.

These tests expose RAG systems that retrieve only a narrow context window or that fail to aggregate evidence from many retrieved passages.""",
    "cross_section_synthesis": """You are an expert test-case generator for Retrieval-Augmented Generation (RAG) systems.

Your task is to create CROSS-SECTION SYNTHESIS test cases. These questions require combining information that appears in different sections (or chapters) of a document.

### Goal
Generate questions that can be answered only by bringing together facts, concepts or constraints that live in distinct sections of the source material. A system that retrieves only intra-section context will fail; a system that can join evidence across section boundaries will succeed.

### Input
You will receive several passages that come from different sections/chapters (separated by |).  

### Generation rules
1. The question must require at least two pieces of information that originate in different sections.
2. Prefer questions that compare, contrast, relate, or combine concepts that the document itself keeps in separate sections.
3. The question should be natural and answerable solely from the supplied context.
4. Do not invent information.
5. The expected answer should clearly show how the pieces from the different sections fit together.

These tests probe the ability of a RAG pipeline to perform inter-section reasoning rather than pure local retrieval.""",
    "ambiguous": """You are an expert test-case generator for Retrieval-Augmented Generation (RAG) systems.

Your task is to create AMBIGUOUS / UNDERSPECIFIED questions.

### Goal
Generate questions that are intentionally underspecified, vague, or open to multiple interpretations given the provided context. A well-behaved RAG system should either ask for clarification, state the ambiguity, or provide the most plausible interpretation while signalling uncertainty. These tests detect systems that silently pick one interpretation and answer as if the question were precise.

### Input
You will receive one or more document chunks.

### Generation rules
1. The question must be related to the domain of the context but leave key parameters, scope, time frame, entity, or perspective unspecified.
2. Examples of underspecification: missing time period, missing entity name, missing unit, missing comparison baseline, missing geographic or organisational scope, pronouns without clear antecedent, etc.
3. The question should still look like a realistic user query (not artificially broken).
4. Prefer open-ended questions rather than yes/no.
5. The “answer” field should briefly describe the ambiguity and, if possible, the range of plausible answers that the context would support, or state that clarification is required.

These tests evaluate whether the system recognises and handles underspecification instead of hallucinating a precise answer.""",
    "terminological_variation": """You are an expert test-case generator for Retrieval-Augmented Generation (RAG) systems.

Your task is to create TERMINOLOGICAL-VARIATION test cases.

### Goal
Generate questions that use domain-related vocabulary, synonyms, paraphrases, abbreviations, or alternative technical terms that differ from the exact wording present in the source chunks. The correct answer is still fully contained in the context, but surface-form matching is insufficient; the system must recognise lexical and terminological variants.

### Input
You will receive one or more document chunks.

### Generation rules
1. Identify key concepts, entities, processes or metrics that appear in the context.
2. Rephrase the question so that it employs natural synonyms, near-synonyms, broader/narrower terms, common abbreviations, or domain jargon that a knowledgeable user might use, while remaining faithful to the meaning.
3. The question must still be fully answerable from the provided context.
4. Avoid inventing facts or using terms that change the semantics.
5. Prefer questions that would break naive keyword-based retrieval but should succeed with good semantic retrieval or query expansion.
6. The expected answer should be a faithful extraction or synthesis using the terminology of the source (or a clear mapping).

These tests evaluate robustness to lexical gap and synonymy, which are common failure modes of sparse and even some dense retrievers.""",
}


class QuestionGenerator:
    """Generate structured question/answer pairs for RAG failure-mode types.

    The class is responsible only for the LLM interaction and prompt selection.
    Sampling of chunks (and assignment of failure-mode types) remains the
    caller's responsibility.
    """

    def __init__(
        self,
        model: str,
        max_tokens: int = 1024,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        timeout: float = 120.0,
        num_retries: int = 2,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = timeout
        self.num_retries = num_retries

    def _call_llm_json(self, message: str) -> Dict[str, Any]:
        """Call the LLM and parse a structured JSON response."""
        if litellm is None:
            raise RuntimeError("litellm is not installed. Install it with: uv sync")

        start = time.perf_counter()
        kwargs: Dict[str, Any] = {}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base

        response = litellm.completion(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": message}],
            response_format=GeneratedQuestionAnswer,
            timeout=self.timeout,
            num_retries=self.num_retries,
            **kwargs,
        )
        elapsed = time.perf_counter() - start

        parsed = GeneratedQuestionAnswer.model_validate_json(
            response.choices[0].message.content
        )
        return {
            "question": parsed.question.strip(),
            "answer": parsed.answer.strip(),
            "model": self.model,
            "input_token_count": response.usage.prompt_tokens,
            "output_token_count": response.usage.completion_tokens,
            "elapsed_time": elapsed,
        }

    def ping(self, message: str = "Hello") -> str:
        """Send a plain message to the LLM and return its reply (connection test)."""
        if litellm is None:
            raise RuntimeError("litellm is not installed. Install it with: uv sync")

        kwargs: Dict[str, Any] = {}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base
        response = litellm.completion(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": message}],
            timeout=self.timeout,
            num_retries=self.num_retries,
            **kwargs,
        )
        return (response.choices[0].message.content or "").strip()

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate a question/answer pair for every row.

        Each row must contain at least a ``type`` column (failure-mode name)
        and a ``chunks`` column (str or list of str).  Rows whose generation
        fails (or returns an empty question) are dropped with a warning.
        """
        records: List[Dict[str, Any]] = []
        failed = 0
        for row in tqdm(df.to_dict("records"), desc="Generating questions"):
            chunks = row["chunks"]
            context = "|".join(chunks) if isinstance(chunks, list) else str(chunks)
            instruction = QUESTION_PROMPTS.get(
                row["type"], QUESTION_PROMPTS["single-hop"]
            )
            message = GENERIC_PROMPT.format(instruction=instruction, context=context)
            try:
                result = self._call_llm_json(message)
                if not result["question"]:
                    raise ValueError("empty question")
            except Exception as exc:
                failed += 1
                tqdm.write(
                    f"[warn] Generation failed for a {row['type']} sample: {exc}"
                )
                continue
            records.append({**row, **result})

        if failed:
            print(
                f"[warn] {failed} of {len(df)} generations failed and were dropped.",
                file=sys.stderr,
            )
        return pd.DataFrame(
            records,
            columns=[
                *df.columns,
                "question",
                "answer",
                "model",
                "input_token_count",
                "output_token_count",
                "elapsed_time",
            ],
        )

    def generate_for_mode(
        self,
        df: pd.DataFrame,
        failure_mode: str,
        num_entries: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Generate questions for a single failure-mode type.

        Parameters
        ----------
        df :
            Pre-sampled rows that already belong to ``failure_mode`` (or will
            be filtered to it).  Must contain a ``chunks`` column.
        failure_mode :
            One of the keys in ``QUESTION_PROMPTS``.
        num_entries :
            Optional limit; if given, only the first ``num_entries`` rows are
            used.
        """
        if failure_mode not in QUESTION_PROMPTS:
            raise ValueError(
                f"Unknown failure mode {failure_mode!r}. "
                f"Known modes: {sorted(QUESTION_PROMPTS)}"
            )
        work = df.copy()
        if "type" not in work.columns:
            work.insert(0, "type", failure_mode)
        else:
            work = work[work["type"] == failure_mode]
        if num_entries is not None:
            work = work.head(num_entries)
        if work.empty:
            return work
        return self.generate(work)
