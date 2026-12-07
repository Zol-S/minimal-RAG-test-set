#!/usr/bin/env python3
"""
CLI Question Generator for RAG Failure Modes

Samples chunks from a pre-chunked CSV for several failure-mode types and, unless
--skip-generation is given, asks an LLM (via LiteLLM) for one question/answer pair
per sample.

Usage (from the project root):
  python src/generate_qa_set.py --input chunks.csv --output-dir ./output
  python src/generate_qa_set.py -i chunks.csv -o ./output --skip-generation --seed 1
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

# Make `core` importable when run as `python src/generate_qa_set.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import load_llm_config  # noqa: E402
from core.Helper import Log  # noqa: E402

try:  # only required when actually generating questions
    import litellm
except ImportError:
    litellm = None  # type: ignore


# ===========================================================================
# Sampling helpers
# ===========================================================================

def sample_random(df: pd.DataFrame, num_entries: int) -> pd.DataFrame:
    """Uniform random sample of up to ``num_entries`` rows."""
    if num_entries < 1:
        raise ValueError("num_entries must be a positive integer")
    return df.sample(n=min(num_entries, len(df))).reset_index(drop=True)


def sample_stratified(
    df: pd.DataFrame,
    num_entries: int,
    stratification_base: Union[str, Sequence[str]],
) -> pd.DataFrame:
    """
    Stratified sample of ``num_entries`` rows, proportional to the strata sizes.

    ``stratification_base`` is a column name or a list of column names. When
    ``num_entries`` >= len(df) the whole frame is returned.
    """
    if isinstance(stratification_base, str):
        by: Union[str, List[str]] = stratification_base
        columns = [stratification_base]
    elif isinstance(stratification_base, (list, tuple)):
        columns = list(stratification_base)
        by = columns if len(columns) > 1 else columns[0]
    else:
        raise TypeError(
            "stratification_base must be a column name (str) or a list of column names"
        )

    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Column(s) not found in DataFrame: {missing}")
    if num_entries < 1:
        raise ValueError("num_entries must be a positive integer")
    if num_entries >= len(df):
        return df.copy()

    counts = df.groupby(by).size()
    exact = counts / len(df) * num_entries
    sizes = np.floor(exact).astype(int)
    remainder = num_entries - int(sizes.sum())
    if remainder > 0:
        sizes.loc[(exact - sizes).nlargest(remainder).index] += 1

    samples = [
        group.sample(n=min(int(sizes.loc[key]), len(group)))
        for key, group in df.groupby(by)
        if sizes.loc[key] > 0
    ]
    if not samples:
        return df.iloc[0:0].copy()
    return pd.concat(samples).sample(frac=1).reset_index(drop=True)


def _group_row(sampled: pd.DataFrame, column: str) -> Dict[str, List[str]]:
    return {
        "source": sampled["source"].astype(str).tolist(),
        "chunks": sampled[column].astype(str).tolist(),
        "chapter": sampled["chapter"].astype(str).tolist(),
    }


def sample_multiple(
    df: pd.DataFrame,
    num_chunks: int,
    num_entries: int,
    column: str = "chunks",
) -> pd.DataFrame:
    """
    Draw ``num_entries`` groups of ``num_chunks`` distinct rows. Each output row holds
    the ``source``, ``chunks`` and ``chapter`` values of its group as lists.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame")
    if num_chunks < 1 or num_entries < 1:
        raise ValueError("num_chunks and num_entries must be positive integers")
    if num_chunks > len(df):
        raise ValueError(
            f"num_chunks ({num_chunks}) cannot exceed the number of rows ({len(df)})"
        )
    return pd.DataFrame(
        [_group_row(df.sample(n=num_chunks), column) for _ in range(num_entries)]
    )


def sample_cross_section(
    df: pd.DataFrame,
    num_chunks: int,
    num_entries: int,
    column: str = "chunks",
) -> pd.DataFrame:
    """
    Like :func:`sample_multiple`, but each group takes one chunk from each of
    ``num_chunks`` different chapters when enough chapters exist.
    """
    chapters = df["chapter"].unique().tolist()
    if len(chapters) < num_chunks:
        return sample_multiple(df, num_chunks, num_entries, column)

    rows = []
    for _ in range(num_entries):
        chosen = np.random.choice(chapters, size=num_chunks, replace=False)
        sampled = pd.concat(
            [df[df["chapter"] == ch].sample(n=1) for ch in chosen], ignore_index=True
        )
        rows.append(_group_row(sampled, column))
    return pd.DataFrame(rows)


# ===========================================================================
# Content sampling
# ===========================================================================

def perform_content_sampling(
    chunks_df: pd.DataFrame,
    num_entries: int = 10,
) -> pd.DataFrame:
    """Run the sampling strategy of every failure-mode type and merge the results."""
    df = chunks_df.copy()
    df["chunks"] = df["chunks"].fillna("").astype(str)
    df = df[df["chunks"].str.strip() != ""]
    df["chapter"] = df["chapter"].fillna("unknown")
    df["source"] = df["source"].fillna("unknown")
    if df.empty:
        raise ValueError("Input has no non-empty chunks to sample from.")

    # type -> sampler. Order is the output order.
    # linguistic_complexity is sampled at random: the Flesch-ranking its prompt
    # describes is not implemented.
    samplers = {
        "single-hop": lambda: sample_stratified(df, num_entries, "chapter"),
        "multi-hop": lambda: sample_multiple(df, 2, num_entries),
        "negative_unsupported_questions": lambda: sample_random(df, num_entries),
        "linguistic_complexity": lambda: sample_random(df, num_entries),
        "document_maximization": lambda: sample_multiple(df, 5, num_entries),
        "cross_section_synthesis": lambda: sample_cross_section(df, 3, num_entries),
        "ambiguous": lambda: sample_stratified(df, num_entries, "chapter"),
        "terminological_variation": lambda: sample_stratified(df, num_entries, "chapter"),
    }
    frames = []
    for qtype, sampler in samplers.items():
        frame = sampler()[["source", "chapter", "chunks"]].copy()
        frame.insert(0, "type", qtype)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# ===========================================================================
# Question generation
# ===========================================================================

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


class GeneratedQuestionAnswer(BaseModel):
    question: str
    answer: str


def call_llm_json(
    message: str,
    model: str,
    max_tokens: int = 1024,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    timeout: float = 120.0,
    num_retries: int = 2,
) -> Dict[str, Any]:
    """Call the LLM and parse a structured JSON response."""
    if litellm is None:
        raise RuntimeError("litellm is not installed. Install it with: uv sync")

    start = time.perf_counter()
    kwargs: Dict[str, Any] = {}
    if api_key:
        kwargs["api_key"] = api_key
    if api_base:
        kwargs["api_base"] = api_base

    response = litellm.completion(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": message}],
        response_format=GeneratedQuestionAnswer,
        timeout=timeout,
        num_retries=num_retries,
        **kwargs,
    )
    elapsed = time.perf_counter() - start

    parsed = GeneratedQuestionAnswer.model_validate_json(
        response.choices[0].message.content
    )
    return {
        "question": parsed.question.strip(),
        "answer": parsed.answer.strip(),
        "model": model,
        "input_token_count": response.usage.prompt_tokens,
        "output_token_count": response.usage.completion_tokens,
        "elapsed_time": elapsed,
    }


def generate_questions(
    df: pd.DataFrame,
    model: str,
    max_tokens: int = 1024,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate a question/answer pair for every row.

    Rows whose generation fails (or returns an empty question) are dropped with a
    warning instead of being kept as fake questions.
    """
    records: List[Dict[str, Any]] = []
    failed = 0
    for row in tqdm(df.to_dict("records"), desc="Generating questions"):
        chunks = row["chunks"]
        context = "|".join(chunks) if isinstance(chunks, list) else str(chunks)
        instruction = QUESTION_PROMPTS.get(row["type"], QUESTION_PROMPTS["single-hop"])
        message = GENERIC_PROMPT.format(instruction=instruction, context=context)
        try:
            result = call_llm_json(
                message,
                model=model,
                max_tokens=max_tokens,
                api_key=api_key,
                api_base=api_base,
            )
            if not result["question"]:
                raise ValueError("empty question")
        except Exception as exc:
            failed += 1
            tqdm.write(f"[warn] Generation failed for a {row['type']} sample: {exc}")
            continue
        records.append({**row, **result})

    if failed:
        print(f"[warn] {failed} of {len(df)} generations failed and were dropped.", file=sys.stderr)
    return pd.DataFrame(records, columns=[*df.columns, "question", "answer", "model",
                                          "input_token_count", "output_token_count",
                                          "elapsed_time"])


# ===========================================================================
# CLI
# ===========================================================================

def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a RAG failure-mode question set from pre-chunked text. "
            "Samples chunks for single-hop, multi-hop, negative-unsupported, "
            "linguistic-complexity, document-maximization, cross-section-synthesis, "
            "ambiguous and terminological-variation questions and optionally calls "
            "an LLM to produce the question/answer pairs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to the input CSV (must contain columns 'source', 'chunks' and 'chapter').",
    )
    parser.add_argument(
        "--output-dir", "-o", required=True,
        help="Directory where the resulting QA CSV will be written.",
    )
    parser.add_argument(
        "--num-entries", "-n", type=_positive_int, default=10,
        help="Number of samples to draw for each failure-mode type.",
    )
    parser.add_argument(
        "--llm-config", default=None,
        help="Path to llm.yaml (optional). If omitted, uses the LLM_MODEL env var.",
    )
    parser.add_argument(
        "--llm-entry", default="claude_5_5",
        help="Key inside the YAML config that selects the model / API key.",
    )
    parser.add_argument(
        "--model", default=None,
        help="Override the model name (litellm format). Takes precedence over config.",
    )
    parser.add_argument(
        "--max-tokens", type=_positive_int, default=1024,
        help="Maximum tokens for each LLM completion.",
    )
    parser.add_argument(
        "--skip-generation", action="store_true",
        help="Only perform sampling + merge; do not call the LLM.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility of sampling.",
    )
    return parser.parse_args(argv)


def _resolve_llm(args: argparse.Namespace) -> Dict[str, Optional[str]]:
    """Model name plus optional credentials from --model / --llm-config / LLM_MODEL."""
    import os

    cfg: Dict[str, Any] = {}
    if args.llm_config:
        cfg = load_llm_config(args.llm_config, args.llm_entry)
    model = args.model or cfg.get("provider") or os.environ.get("LLM_MODEL")
    if not model:
        raise ValueError(
            "No model: pass --model or --llm-config, or set the LLM_MODEL environment variable."
        )
    return {
        "model": model,
        "api_key": cfg.get("api_key") or None,
        "api_base": cfg.get("base_url") or None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.seed is not None:
        np.random.seed(args.seed)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        return 1

    print(f"Loading CSV: {input_path}")
    chunks_df = pd.read_csv(input_path)
    missing = {"source", "chunks", "chapter"} - set(chunks_df.columns)
    if missing:
        print(
            f"ERROR: Input CSV is missing required column(s): {sorted(missing)}",
            file=sys.stderr,
        )
        return 1
    print(f"  -> {len(chunks_df)} rows, columns: {list(chunks_df.columns)}")

    print(f"\nPerforming content sampling (n={args.num_entries} per type)...")
    try:
        pdf_all = perform_content_sampling(chunks_df, num_entries=args.num_entries)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("  Type distribution:")
    print(pdf_all["type"].value_counts().to_string())

    if args.skip_generation:
        print("\n--skip-generation set -> skipping LLM calls.")
    else:
        try:
            llm = _resolve_llm(args)
        except (OSError, KeyError, ValueError) as exc:
            print(f"ERROR resolving LLM model: {exc}", file=sys.stderr)
            return 1
        print(f"\nGenerating questions with model: {llm['model']}")
        pdf_all = generate_questions(
            pdf_all,
            model=llm["model"],
            max_tokens=args.max_tokens,
            api_key=llm["api_key"],
            api_base=llm["api_base"],
        )
        if pdf_all.empty:
            print("ERROR: no question could be generated.", file=sys.stderr)
            return 1

    # Output filename from the first source, restricted to safe characters
    source = pdf_all.loc[0, "source"]
    if isinstance(source, list):
        source = source[0] if source else "unknown"
    safe_source = re.sub(r"[^\w.\- ]", "_", Path(str(source)).name) or "unknown"
    out_file = Path(args.output_dir) / f"qa_set_{safe_source}.csv"

    cols = [
        "type", "source", "chapter", "question", "chunks", "answer",
        "model", "input_token_count", "output_token_count", "elapsed_time",
    ]
    cols = [c for c in cols if c in pdf_all.columns]
    with Log.save_file(out_file) as filename:
        pdf_all[cols].to_csv(filename, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
