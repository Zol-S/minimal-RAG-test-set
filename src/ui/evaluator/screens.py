"""The three Streamlit screens: setup, metric selection, live evaluation."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from core.agent_runner import AgentResponse, AgentRunner
from core.config import AgentConfig, EvaluationConfig, load_llm_config
from core.data_prep import cell_text
from core.evaluator import _TELEMETRY_KEYS, OnTheFlyEvaluator, RowEvaluation
from core.question_generator import QuestionGenerator
from core.results_io import resolve_output_path, write_csv_atomic
from core.sampling_plan import JOINT, PILOT_SIZE, STRATEGIES, PlanTracker
from ui.evaluator.charts import (
    render_failure_mode_counts,
    render_latency_charts,
    render_moe_cards,
    render_plan_preview,
    render_type_progress,
)
from ui.evaluator.constants import (
    CHART_INTERVAL,
    CHARTS_EVERY_QUESTION,
    FAILURE_MODES,
    METRIC_CATALOG,
    PER_QUESTION_RANKING,
    SCOPE_PER_TYPE,
    SCOPE_POOLED,
    STRATEGY_LABELS,
)
from ui.evaluator.helpers import (
    all_metrics_meet_moe,
    first_relevant_rank,
    format_eta,
    gold_chunk_texts,
    probe_llm,
    render_stage_pipe,
    sample_one_for_mode,
    sampling_plan,
    score_per_question_ranking,
    validate_chunks_csv,
)
from ui.evaluator.live_panels import (
    METRIC_LABELS,
    NEGATIVE_MODE,
    DashboardSettings,
    RunHealth,
    compute_metric_summary,
    render_attribution,
    render_convergence,
    render_cost_panel,
    render_pass_rate,
    render_run_health,
    render_score_by_mode,
    score_metrics,
)
from ui.evaluator.paths import PROJECT_ROOT
from ui.evaluator.post_run import RunContext, render_post_run_tabs


def _truncate(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _merge_agent_extra(row_extra: Dict[str, Any], agent_extra: Dict[str, Any]) -> Dict[str, Any]:
    """Same column order as ``OnTheFlyEvaluator.evaluate_row_async``:
    input columns, known telemetry, then the remaining agent fields."""
    merged = dict(row_extra)
    agent_extra = dict(agent_extra or {})
    for key in _TELEMETRY_KEYS:
        if key in agent_extra:
            merged.setdefault(key, agent_extra[key])
    for k, v in agent_extra.items():
        merged.setdefault(k, v)
    return merged


def _with_config_prices(
    settings: DashboardSettings, agent_cfg: AgentConfig, eval_cfg: EvaluationConfig
) -> DashboardSettings:
    """Token prices come from the YAML configs: the agent's from agent.yaml, the
    judge's (also used for the question generator) from the llm.yaml entry."""
    return dataclasses.replace(
        settings,
        agent_price_in=float(agent_cfg.input_token_price_per_million_tokens),
        agent_price_out=float(agent_cfg.output_token_price_per_million_tokens),
        judge_price_in=float(eval_cfg.llm_input_price),
        judge_price_out=float(eval_cfg.llm_output_price),
    )


# ---------------------------------------------------------------------------
# Screen 1 — validate CSV + test agent
# ---------------------------------------------------------------------------
def screen_1(cli: argparse.Namespace) -> None:
    st.markdown('<div class="main-header">minimal RAG tester v1.0</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Validate input CSV and probe the agent</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "minimal RAG tester evaluates a retrieval-augmented generation (RAG) agent "
        "on the fly, straight from a CSV of document chunks. For every test case it "
        "picks a failure mode (single-hop, multi-hop, unsupported, ambiguous and "
        "more), samples matching chunks and has an LLM write a question with a "
        "reference answer. It then sends the question to your agent and scores the "
        "reply with the metrics you choose: retrieval quality, answer faithfulness "
        "and correctness, lexical similarity and per-question ranking (MRR, MAP, "
        "nDCG) against the gold chunk. Progress, latency and the margin of error are "
        "shown live while every result is written to an output CSV. Start by "
        "pointing to your chunks CSV and configs below and testing the agent."
    )

    chunks_path = st.text_input(
        "Input CSV",
        value=cli.input_csv,
        help="CSV must contain columns: source, chunks, chapter",
    )
    agent_cfg_path = st.text_input("Agent config", value=cli.agent_config)
    eval_cfg_path = st.text_input("Evaluation config", value=cli.eval_config)
    out_dir = st.text_input(
        "Output directory",
        value=cli.output_dir or st.session_state.get("out_dir", str(PROJECT_ROOT / "output")),
    )

    st.session_state["chunks_path"] = chunks_path
    st.session_state["agent_cfg_path"] = agent_cfg_path
    st.session_state["eval_cfg_path"] = eval_cfg_path
    st.session_state["out_dir"] = out_dir
    st.session_state["question_col"] = cli.question_col
    st.session_state["answer_col"] = cli.answer_col

    if not chunks_path:
        st.info("Enter a path to a chunks CSV to continue.")
        return

    path = Path(chunks_path)
    if not path.exists():
        st.error(f"File not found: {path}")
        return

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return

    ok, msg = validate_chunks_csv(df)
    st.caption(f"File: **{path.name}** · rows: **{len(df)}** · columns: {list(df.columns)}")
    if ok:
        st.success(msg)
    else:
        st.warning(msg)
        return

    st.session_state["chunks_df"] = df

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Test agent", type="secondary"):
            try:
                agent_cfg = AgentConfig.from_yaml(agent_cfg_path)
                runner = AgentRunner(agent_cfg)
                resp = runner.invoke("Hello")
                if resp.success:
                    st.success(f"Agent OK · latency {resp.latency_ms:.0f} ms · answer: {resp.answer[:120]}…")
                    st.session_state["agent_ok"] = True
                else:
                    st.error(f"Agent call failed: {resp.error}")
                    st.session_state["agent_ok"] = False
            except Exception as exc:
                st.error(f"Agent probe error: {exc}")
                st.session_state["agent_ok"] = False

        if st.button("Test LLM", type="secondary"):
            try:
                with st.spinner("Calling the LLM…"):
                    model, reply, latency_ms = probe_llm(eval_cfg_path)
                st.success(f"LLM OK · {model} · latency {latency_ms:.0f} ms · answer: {_truncate(reply, 120)}")
            except Exception as exc:
                st.error(f"LLM probe error: {exc}")

    if st.button("Next → Configure evaluation", type="primary"):
        st.session_state["screen"] = 2
        st.rerun()


# ---------------------------------------------------------------------------
# Screen 2 — metrics + stop criteria
# ---------------------------------------------------------------------------
def _per_type_target(selected: List[str], question_types: List[str], confidence: float) -> bool:
    """Settings and preview of the sampling plan; False when it cannot be run."""
    strategy = st.radio(
        "The target must hold for",
        options=list(STRATEGIES),
        format_func=STRATEGY_LABELS.get,
        captions=[
            "Within a question type, all metrics meet the target at the same time. The "
            "metric with the largest σ sets the sample size, with a Bonferroni correction.",
            "Each metric meets the target when looked at alone. Needs fewer questions; "
            "choose this when you care about one specific metric.",
        ],
        key="sampling_strategy",
    )
    target = st.number_input(
        "Target margin of error (±)",
        min_value=0.001,
        max_value=0.5,
        value=0.10,
        step=0.005,
        format="%.3f",
        key="target_moe_per_type",
        help="Margin of error of the mean score within every question type.",
    )
    factor = st.number_input(
        "Attempt limit per question type (× questions needed)",
        min_value=1.0,
        max_value=5.0,
        value=1.5,
        step=0.5,
        help="Questions without a valid score do not count towards the target. A question "
        "type is stopped at this limit even if its target is not reached.",
    )
    st.session_state["target_moe"] = float(target)
    st.session_state["sampling_strategy_run"] = strategy
    st.session_state["attempt_factor"] = float(factor)
    st.session_state["use_moe_stop"] = False
    st.session_state["use_plan_stop"] = True
    if not selected or not question_types:
        return False

    try:
        plan = sampling_plan(question_types, selected, confidence, float(target), strategy)
    except (OSError, ValueError) as exc:
        st.error(f"Could not read the σ estimates: {exc}")
        return False
    if not plan:
        st.warning("The selected metrics give no score for the selected question types.")
        return False
    st.markdown("**Sampling plan**")
    tracker = PlanTracker(plan, confidence, float(target), strategy, float(factor))
    c1, c2 = st.columns(2)
    c1.metric("Questions needed", f"{tracker.planned:,}")
    c2.metric("At most", f"{sum(tracker.max_attempts(p.type) for p in plan):,}")
    render_plan_preview(plan)
    if any(p.pilot_pending for p in plan):
        st.caption(
            f"Pilot: σ differed between domains for these metrics, so it is estimated again from "
            f"the first {PILOT_SIZE} scores of this run. The number of questions can change then."
        )
    controlled = {m for p in plan for m in p.sigma}
    report_only = [METRIC_LABELS[m] for m in selected if m not in controlled]
    if report_only:
        st.caption("Reported, but without influence on the sample size (no σ estimate): " + ", ".join(report_only) + ".")
    left_out = [t for t in question_types if t not in tracker.plan]
    if left_out:
        st.caption("Not evaluated, because the selected metrics give no score for them: " + ", ".join(left_out) + ".")
    return True


def screen_2() -> None:
    st.markdown('<div class="main-header">minimal RAG tester v1.0</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Metrics and stop criteria</div>',
        unsafe_allow_html=True,
    )

    eval_cfg_path = st.session_state.get("eval_cfg_path", str(PROJECT_ROOT / "configs" / "evaluation.yaml"))
    try:
        eval_cfg = EvaluationConfig.from_yaml(eval_cfg_path, base_dir=PROJECT_ROOT)
        defaults = dict(eval_cfg.metrics)
    except Exception:
        defaults = {}

    st.subheader("Metrics")
    selected: List[str] = []
    cols = st.columns(3)
    for i, (key, label, hint, default_on) in enumerate(METRIC_CATALOG):
        init = defaults.get(key, default_on)
        with cols[i % 3]:
            if st.checkbox(label, value=bool(init), key=f"metric_{key}", help=hint):
                selected.append(key)
    st.session_state["selected_metrics"] = selected

    st.subheader("Question types")
    st.session_state.setdefault("question_types_setup", st.session_state.get("question_types", FAILURE_MODES))
    question_types = st.multiselect(
        "Question types",
        options=FAILURE_MODES,
        label_visibility="collapsed",
        key="question_types_setup",
    )
    question_types = [m for m in FAILURE_MODES if m in question_types]
    st.session_state["question_types"] = question_types
    if not question_types:
        st.warning("Select at least one question type.")

    st.subheader("Stop criteria")
    mode = st.radio(
        "Stop rule",
        options=["Number of test cases", "Until reach confidence"],
        captions=[
            "Runs a fixed number of test cases, then stops. The question types are used "
            "in turn, so the questions are spread evenly across them. Choose this "
            "when you want a predictable run time and cost, for example a quick "
            "smoke test or a run you will compare with an earlier one of the same size.",
            "Keeps generating and scoring questions until the margin of error is at or "
            "below the target at the chosen confidence level, so the scores are "
            "statistically reliable without guessing a sample size up front. A tighter "
            "target or higher confidence needs more questions; a safety limit stops "
            "the run even if the target is never reached.",
        ],
        label_visibility="collapsed",
        key="stop_mode",
    )
    can_run = bool(selected and question_types)
    st.session_state["use_plan_stop"] = False
    if mode == "Number of test cases":
        n_cases = st.number_input("Number of test cases", min_value=1, value=20, step=1)
        st.session_state["n_cases"] = int(n_cases)
        st.session_state["use_moe_stop"] = False
    else:
        conf = st.select_slider(
            "Confidence level",
            options=[0.80, 0.90, 0.95, 0.98, 0.99],
            value=0.95,
            format_func=lambda x: f"{x * 100:.0f}%",
            key="moe_conf_setup",
        )
        scope = st.radio(
            "The target applies to",
            options=[SCOPE_PER_TYPE, SCOPE_POOLED],
            captions=[
                "Every question type gets its own sample size, based on the standard "
                "deviations (σ) measured in other domains.",
                "Quick check: one sample for all question types, using σ = 0.5 for every "
                "metric. Results per type are less precise than the target.",
            ],
            key="stop_scope",
        )
        st.session_state["moe_confidence"] = float(conf)
        if scope == SCOPE_POOLED:
            target = st.number_input(
                "Target margin of error (±)",
                min_value=0.001,
                max_value=0.5,
                value=0.05,
                step=0.005,
                format="%.3f",
                key="target_moe_pooled",
                help="Stop when worst-case MoE (σ=0.5) ≤ this value for every selected metric.",
            )
            max_cases = st.number_input(
                "Safety max test cases",
                min_value=1,
                value=200,
                step=10,
                help="Hard upper bound so a run cannot loop forever.",
            )
            st.session_state["target_moe"] = float(target)
            st.session_state["n_cases"] = int(max_cases)
            st.session_state["use_moe_stop"] = True
        else:
            can_run = _per_type_target(selected, question_types, float(conf)) and can_run

    with st.expander("Dashboard settings", expanded=False):
        prev: DashboardSettings = st.session_state.get("dashboard_settings") or DashboardSettings()
        t1, t2 = st.columns(2)
        pass_threshold = t1.slider(
            "Pass threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(prev.pass_threshold),
            step=0.05,
            help="A question passes when its main correctness metric is at or above this value.",
        )
        signal_threshold = t2.slider(
            "Attribution threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(prev.signal_threshold),
            step=0.05,
            help="Scores below this count as low when sorting answers into retrieval miss, "
            "generation miss or hallucination.",
        )
        settings = DashboardSettings(
            pass_threshold=float(pass_threshold),
            signal_threshold=float(signal_threshold),
        )
        try:
            agent_cfg = AgentConfig.from_yaml(
                st.session_state.get("agent_cfg_path", str(PROJECT_ROOT / "configs" / "agent.yaml"))
            )
            price_cfg = EvaluationConfig.from_yaml(eval_cfg_path, base_dir=PROJECT_ROOT)
            settings = _with_config_prices(settings, agent_cfg, price_cfg)
            st.caption(
                "Token prices (USD per 1M tokens, read from the YAML configs): "
                f"agent {settings.agent_price_in:g} in / {settings.agent_price_out:g} out "
                f"(agent.yaml) · judge and question generator {settings.judge_price_in:g} in / "
                f"{settings.judge_price_out:g} out (llm.yaml entry '{price_cfg.llm_entry}')."
                + ("" if settings.has_prices else " All prices are 0, so only token counts are shown.")
            )
        except Exception as exc:
            st.warning(f"Could not read token prices from the configs: {exc}")
        st.session_state["dashboard_settings"] = settings

    c1, c2 = st.columns(2)
    with c1:
        if st.button("← Back"):
            st.session_state["screen"] = 1
            st.rerun()
    with c2:
        if st.button("Run evaluation →", type="primary", disabled=not can_run):
            st.session_state["screen"] = 3
            st.rerun()

# ---------------------------------------------------------------------------
# Screen 3 — live evaluation
# ---------------------------------------------------------------------------
def screen_3() -> None:
    st.markdown('<div class="main-header">minimal RAG tester v1.0</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Live evaluation</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.get("is_running"):
        st.warning("Evaluation already in progress.")
        return

    chunks_df: pd.DataFrame = st.session_state.get("chunks_df")
    if chunks_df is None or chunks_df.empty:
        st.error("No chunks loaded. Go back to Screen 1.")
        return

    selected = st.session_state.get("selected_metrics") or []
    n_target = int(st.session_state.get("n_cases", 20))
    use_moe_stop = bool(st.session_state.get("use_moe_stop", False))
    use_plan_stop = bool(st.session_state.get("use_plan_stop", False))
    question_types = st.session_state.get("question_types") or list(FAILURE_MODES)
    confidence = float(st.session_state.get("moe_confidence", 0.95))
    target_moe = float(st.session_state.get("target_moe", 0.05))
    agent_cfg_path = st.session_state["agent_cfg_path"]
    eval_cfg_path = st.session_state["eval_cfg_path"]
    out_dir = st.session_state.get("out_dir") or str(PROJECT_ROOT / "output")
    chunks_path = Path(st.session_state["chunks_path"])

    try:
        agent_cfg = AgentConfig.from_yaml(agent_cfg_path)
        eval_cfg = EvaluationConfig.from_yaml(eval_cfg_path, base_dir=PROJECT_ROOT)
    except Exception as exc:
        st.error(f"Config error: {exc}")
        return

    tracker: Optional[PlanTracker] = None
    if use_plan_stop:
        strategy = st.session_state.get("sampling_strategy_run", JOINT)
        try:
            plan = sampling_plan(question_types, selected, confidence, target_moe, strategy)
        except (OSError, ValueError) as exc:
            st.error(f"Could not read the σ estimates: {exc}")
            return
        tracker = PlanTracker(
            plan, confidence, target_moe, strategy, float(st.session_state.get("attempt_factor", 1.5))
        )
        question_types = list(tracker.plan)

    metric_selection = {k: (k in selected) for k, *_ in METRIC_CATALOG}
    eval_selection = {
        k: v for k, v in metric_selection.items() if k not in PER_QUESTION_RANKING
    }
    eval_cfg.apply_metric_selection(eval_selection)
    per_q_ranking_enabled = [k for k in PER_QUESTION_RANKING if metric_selection.get(k)]

    llm_model = eval_cfg.llm_provider or eval_cfg.llm_model or "gpt-4o"
    llm_api_key = eval_cfg.llm_api_key
    llm_base = eval_cfg.llm_base_url
    if eval_cfg.llm_config_path and not llm_api_key:
        try:
            resolved = load_llm_config(eval_cfg.llm_config_path, eval_cfg.llm_entry)
            llm_api_key = resolved.get("api_key") or llm_api_key
            llm_base = resolved.get("base_url") or llm_base
            llm_model = resolved.get("provider") or resolved.get("model") or llm_model
        except Exception:
            pass

    generator = QuestionGenerator(
        model=llm_model,
        api_key=llm_api_key,
        api_base=llm_base,
    )
    agent = AgentRunner(agent_cfg)
    evaluator = OnTheFlyEvaluator(agent=agent, eval_config=eval_cfg)

    try:
        out_path = resolve_output_path(chunks_path, Path(out_dir), as_dir=True)
        out_path = out_path.with_name(chunks_path.stem + "_on_the_fly_evaluated.csv")
    except ValueError as exc:
        st.error(str(exc))
        return

    if tracker is not None:
        stop_label = f"MoE ≤ {target_moe:g} in every question type"
    elif use_moe_stop:
        stop_label = f"MoE ≤ {target_moe}"
    else:
        stop_label = f"{n_target} cases"
    st.caption(f"Output → `{out_path}` · stop: {stop_label}")
    st.caption("The output file is updated during the evaluation: it is rewritten after every evaluated question.")
    if tracker is not None and tracker.planned > CHARTS_EVERY_QUESTION:
        st.caption(
            f"After {CHARTS_EVERY_QUESTION} questions the charts are redrawn every {CHART_INTERVAL} questions."
        )

    # Previous run in the same output file (read before it is overwritten) → Δ on score cards.
    baseline_df = None
    if out_path.exists():
        try:
            baseline_df = pd.read_csv(out_path)
        except Exception:
            baseline_df = None
    dash: DashboardSettings = _with_config_prices(
        st.session_state.get("dashboard_settings") or DashboardSettings(), agent_cfg, eval_cfg
    )

    progress_bar = st.progress(0.0, text="Starting…")
    stage_ph = st.empty()
    status = st.empty()
    moe_ph = st.empty()
    latency_ph = st.empty()
    type_ph = st.empty()
    mode_scores_ph = st.empty()
    convergence_ph = st.empty()
    attribution_ph = st.empty()
    pass_ph = st.empty()
    health_ph = st.empty()
    cost_ph = st.empty()

    results: List[Dict[str, Any]] = []
    timings: List[Dict[str, float]] = []
    generated_per_mode: Dict[str, int] = {m: 0 for m in question_types}
    health = RunHealth()
    gen_usage: List[Dict[str, float]] = []  # question-generator tokens, aligned with ``results``
    skip_log: List[Dict[str, Any]] = []  # one entry per skipped iteration

    def _render_health(key: str) -> None:
        with health_ph.container():
            render_run_health(
                pd.DataFrame(results) if results else None, health, selected, key_prefix=key
            )

    def _skip(reason: str, mode_name: str) -> None:
        health.skip(reason, mode_name)
        skip_log.append({"attempt": health.attempted, "type": mode_name, "reason": reason})
        _render_health(f"live_health_skip_{health.attempted}")

    def _next_mode() -> Optional[str]:
        """Question type of the next attempt; None when the run is over."""
        if tracker is not None:
            return tracker.next_type()
        if health.attempted >= n_target:
            return None
        return question_types[health.attempted % len(question_types)]

    t_start = time.perf_counter()
    st.session_state["is_running"] = True

    try:
        while (mode := _next_mode()) is not None:
            health.attempted += 1

            render_stage_pipe(stage_ph, 0)
            status.info(f"**Current:** {mode}\n\nGenerating question…")
            t_gen = time.perf_counter()
            sample = sample_one_for_mode(chunks_df, mode)
            if sample is None:
                status.warning(f"Could not sample for mode {mode}; skipping.")
                _skip("sampling failed", mode)
                continue
            sample_df = pd.DataFrame([sample])
            try:
                qa_df = generator.generate(sample_df)
            except Exception as exc:
                status.warning(f"Question generation failed ({mode}): {exc}")
                _skip("question generation failed", mode)
                continue
            if qa_df.empty:
                status.warning(f"Empty generation for mode {mode}; skipping.")
                _skip("question generation empty", mode)
                continue
            q_row = qa_df.iloc[0]
            question = cell_text(q_row.get("question"))
            answer = cell_text(q_row.get("answer"))
            question_gen_s = time.perf_counter() - t_gen
            row_gen_usage = {
                "input": pd.to_numeric(q_row.get("input_token_count"), errors="coerce"),
                "output": pd.to_numeric(q_row.get("output_token_count"), errors="coerce"),
            }
            row_gen_usage = {k: (0.0 if pd.isna(v) else float(v)) for k, v in row_gen_usage.items()}
            generated_per_mode[mode] = generated_per_mode.get(mode, 0) + 1
            status.info(
                f"**Current:** {mode}\n\n"
                f"**Question:** {_truncate(question, 160)}\n\n"
                "Waiting for the agent…"
            )
            gold_chunks = q_row.get("chunks")
            if isinstance(gold_chunks, list):
                gold_context = " | ".join(str(c) for c in gold_chunks)
            else:
                gold_context = cell_text(gold_chunks)

            render_stage_pipe(stage_ph, 1)
            row_extra = {
                "type": mode,
                "source": sample.get("source"),
                "chapter": sample.get("chapter"),
            }
            try:
                resp: AgentResponse = agent.invoke(question)
            except Exception as exc:
                status.error(f"Evaluation failed: {exc}")
                _skip("agent call raised", mode)
                continue
            agent_reply = (
                _truncate(resp.answer, 240) if resp.success
                else f"Agent call failed: {resp.error}"
            )
            status.info(
                f"**Current:** {mode}\n\n"
                f"**Question:** {_truncate(question, 160)}\n\n"
                f"**Answer:** {agent_reply}"
            )

            render_stage_pipe(stage_ph, 2)
            t_eval = time.perf_counter()
            merged_extra = _merge_agent_extra(row_extra, resp.extra)
            if resp.success:
                try:
                    ev: RowEvaluation = asyncio.run(
                        evaluator.evaluate_row_async(
                            question=question,
                            reference=answer,
                            precomputed_answer=resp.answer,
                            precomputed_contexts=resp.contexts,
                            precomputed_chunks=resp.chunks,
                            extra=merged_extra,
                            gold_context=gold_context,
                        )
                    )
                except Exception as exc:
                    status.error(f"Evaluation failed: {exc}")
                    _skip("evaluation raised", mode)
                    continue
                ev.agent_latency_ms = resp.latency_ms
            else:
                # A failed agent call has no answer to judge: no metrics.
                ev = RowEvaluation(
                    question=question,
                    reference=answer,
                    generation_answer=resp.answer,
                    contexts=list(resp.contexts),
                    agent_latency_ms=resp.latency_ms,
                    agent_success=False,
                    agent_error=resp.error,
                    extra=merged_extra,
                    gold_context=gold_context,
                    chunks=list(resp.chunks or []),
                )

            # Unsupported questions have no answer in the corpus, so there is
            # no relevant chunk to rank: ranking metrics stay empty for them.
            rank_chunks = None
            if ev.agent_success and mode != NEGATIVE_MODE:
                rank_chunks = ev.chunks or [
                    {"text": c, "score": 1.0, "chunk_id": str(i)} for i, c in enumerate(ev.contexts)
                ]
            if per_q_ranking_enabled and rank_chunks is not None:
                ranking = score_per_question_ranking(
                    gold_context=gold_context,
                    gold_answer=answer,
                    retrieved_chunks=rank_chunks,
                    k_values=eval_cfg.k_values,
                    relevance_threshold=eval_cfg.relevance_threshold,
                    gold_chunks=gold_chunks,
                )
                for name in per_q_ranking_enabled:
                    if name in ranking:
                        ev.metrics[name] = ranking[name]

            flat = ev.to_flat_dict()
            flat["type"] = mode
            flat["gold_chunks"] = gold_chunk_texts(gold_context, gold_chunks)
            flat["first_relevant_rank"] = (
                first_relevant_rank(
                    gold_context,
                    answer,
                    rank_chunks,
                    relevance_threshold=eval_cfg.relevance_threshold,
                    gold_chunks=gold_chunks,
                )
                if rank_chunks is not None
                else None
            )
            results.append(flat)
            if tracker is not None:
                tracker.record(mode, flat)
            gen_usage.append(row_gen_usage)
            timings.append(
                {
                    "row": len(results),
                    "question_gen_s": question_gen_s,
                    "agent_s": resp.latency_ms / 1000.0,
                    "evaluation_s": time.perf_counter() - t_eval,
                }
            )

            done = len(results)
            elapsed = time.perf_counter() - t_start
            rate = done / elapsed if elapsed > 0 else 0
            if tracker is not None:
                expected = done + tracker.remaining
                remaining = tracker.remaining / rate if rate > 0 else 0
            else:
                expected = n_target
                remaining = (n_target - done) / rate if rate > 0 and not use_moe_stop else 0
            pct = min(1.0, done / expected) if expected else 0.0
            progress_bar.progress(
                pct,
                text=(
                    f"{done}/{expected} ({pct * 100:.1f}%) · "
                    f"elapsed {format_eta(elapsed)} · ETA {format_eta(remaining)}"
                ),
            )
            live_df = pd.DataFrame(results)
            st.session_state["live_results"] = live_df
            with moe_ph.container():
                if tracker is not None:
                    render_type_progress(tracker.type_status(), confidence, target_moe)
                else:
                    render_moe_cards(done, confidence, target_moe)
            # Redrawing every chart gets slower with each question, so long runs with a
            # target per question type update them less often.
            if (
                tracker is None
                or done <= CHARTS_EVERY_QUESTION
                or done % CHART_INTERVAL == 0
                or tracker.remaining == 0
            ):
                with latency_ph.container():
                    render_latency_charts(pd.DataFrame(timings), key_prefix=f"live_{done}")
                with type_ph.container():
                    render_failure_mode_counts(
                        generated_per_mode, question_types, key_prefix=f"live_type_{done}"
                    )

                # Additional live panels (the original charts above are unchanged).
                summary = compute_metric_summary(
                    live_df,
                    score_metrics(live_df, selected),
                    confidence,
                    target_moe if use_moe_stop else None,
                )
                if tracker is not None:
                    questions_remaining = tracker.remaining
                elif use_moe_stop:
                    needed = [int(v) for v in summary.get("n_needed", pd.Series(dtype=float)).dropna()]
                    questions_remaining = (
                        min(max(needed) - done, n_target - done) if needed else n_target - done
                    )
                else:
                    questions_remaining = n_target - done
                with mode_scores_ph.container():
                    render_score_by_mode(live_df, selected, question_types, key_prefix=f"live_ms_{done}")
                with convergence_ph.container():
                    render_convergence(live_df, selected, confidence, key_prefix=f"live_conv_{done}")
                with attribution_ph.container():
                    render_attribution(
                        live_df, question_types, dash.signal_threshold, key_prefix=f"live_attr_{done}"
                    )
                with pass_ph.container():
                    render_pass_rate(
                        live_df, selected, question_types, dash.pass_threshold, key_prefix=f"live_pass_{done}"
                    )
                _render_health(f"live_health_{done}")
                with cost_ph.container():
                    render_cost_panel(
                        live_df,
                        selected,
                        dash,
                        gen_usage,
                        max(questions_remaining, 0),
                        key_prefix=f"live_cost_{done}",
                    )

            write_csv_atomic(live_df, out_path)

            if use_moe_stop and all_metrics_meet_moe(
                results, selected, confidence, target_moe
            ):
                status.success(
                    f"Target MoE {target_moe} reached after {done} questions "
                    f"(confidence {confidence * 100:.0f}%)."
                )
                break

        if tracker is not None:
            if tracker.all_reached:
                status.success(
                    f"Target MoE {target_moe:g} reached in every question type after "
                    f"{len(results)} questions (confidence {confidence * 100:.0f}%)."
                )
            else:
                missed = [t for t in tracker.plan if not tracker.reached(t)]
                status.warning("Attempt limit reached before the target for: " + ", ".join(missed) + ".")
            with moe_ph.container():
                render_type_progress(tracker.type_status(), confidence, target_moe)

        progress_bar.progress(1.0, text=f"Done — {len(results)} question(s)")
        render_stage_pipe(stage_ph, 3)
    finally:
        st.session_state["is_running"] = False

    skips_path = out_path.with_name(out_path.stem + "_skipped.csv")
    if skip_log or skips_path.exists():
        # Always rewritten (header only when nothing was skipped) so a file left
        # by an earlier run never describes this one.
        write_csv_atomic(pd.DataFrame(skip_log, columns=["attempt", "type", "reason"]), skips_path)
    if skip_log:
        st.caption(f"Skipped iterations ({len(skip_log)}) → `{skips_path}`")

    if results:
        final_df = pd.DataFrame(results)
        st.session_state["live_results"] = final_df
        write_csv_atomic(final_df, out_path)
        st.success(f"Wrote {len(final_df)} rows → `{out_path}`")
        render_post_run_tabs(
            final_df,
            RunContext(
                selected=list(selected),
                confidence=confidence,
                settings=dash,
                modes=list(question_types),
                attempted=health.attempted,
                skip_log=list(skip_log),
                timings=pd.DataFrame(timings),
                gen_usage=list(gen_usage),
                baseline=baseline_df,
                relevance_threshold=float(eval_cfg.relevance_threshold),
                target_status=tracker.metric_status() if tracker is not None else None,
            ),
        )

    if st.button("← Back to configuration"):
        st.session_state["screen"] = 2
        st.rerun()
