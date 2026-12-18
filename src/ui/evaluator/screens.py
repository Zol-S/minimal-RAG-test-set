"""The three Streamlit screens: setup, metric selection, live evaluation."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from core.agent_runner import AgentRunner
from core.config import AgentConfig, EvaluationConfig, load_llm_config
from core.data_prep import cell_text
from core.evaluator import OnTheFlyEvaluator, RowEvaluation
from core.question_generator import QuestionGenerator
from core.results_io import resolve_output_path, write_csv_atomic
from ui.chunk_evaluator.charts import (
    render_latency_charts,
    render_moe_cards,
    render_type_metric_chart,
)
from ui.chunk_evaluator.constants import (
    FAILURE_MODES,
    METRIC_CATALOG,
    PER_QUESTION_RANKING,
)
from ui.chunk_evaluator.helpers import (
    all_metrics_meet_moe,
    format_eta,
    render_stage_pipe,
    sample_one_for_mode,
    score_per_question_ranking,
    validate_chunks_csv,
)
from ui.chunk_evaluator.paths import PROJECT_ROOT
from ui.chunk_evaluator.post_run import render_post_run_tabs


# ---------------------------------------------------------------------------
# Screen 1 — validate CSV + test agent
# ---------------------------------------------------------------------------
def screen_1(cli: argparse.Namespace) -> None:
    st.markdown('<div class="main-header">🧪 On-the-Fly Chunk Evaluator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Screen 1 · Validate input CSV and probe the agent</div>',
        unsafe_allow_html=True,
    )

    chunks_path = st.text_input(
        "Input chunks CSV",
        value=cli.input_csv or st.session_state.get("chunks_path", ""),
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

    with col2:
        if st.session_state.get("agent_ok"):
            st.success("Agent previously verified ✅")

    if st.button("Next → Configure evaluation", type="primary"):
        st.session_state["screen"] = 2
        st.rerun()


# ---------------------------------------------------------------------------
# Screen 2 — metrics + stop criteria
# ---------------------------------------------------------------------------
def screen_2() -> None:
    st.markdown('<div class="main-header">🧪 On-the-Fly Chunk Evaluator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Screen 2 · Metrics and stop criteria</div>',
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

    st.subheader("Stop criteria")
    mode = st.radio(
        "Stop rule",
        options=["Number of test cases", "Until reach confidence"],
        horizontal=True,
        key="stop_mode",
    )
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
        target = st.number_input(
            "Target margin of error (±)",
            min_value=0.001,
            max_value=0.5,
            value=0.05,
            step=0.005,
            format="%.3f",
            help="Stop when worst-case MoE (σ=0.5) ≤ this value for every selected metric.",
        )
        max_cases = st.number_input(
            "Safety max test cases",
            min_value=1,
            value=200,
            step=10,
            help="Hard upper bound so a run cannot loop forever.",
        )
        st.session_state["moe_confidence"] = float(conf)
        st.session_state["target_moe"] = float(target)
        st.session_state["n_cases"] = int(max_cases)
        st.session_state["use_moe_stop"] = True

    c1, c2 = st.columns(2)
    with c1:
        if st.button("← Back"):
            st.session_state["screen"] = 1
            st.rerun()
    with c2:
        if st.button("Run evaluation →", type="primary", disabled=not selected):
            st.session_state["screen"] = 3
            st.rerun()

# ---------------------------------------------------------------------------
# Screen 3 — live evaluation
# ---------------------------------------------------------------------------
def screen_3() -> None:
    st.markdown('<div class="main-header">🧪 On-the-Fly Chunk Evaluator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Screen 3 · Live evaluation</div>',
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

    st.caption(f"Output → `{out_path}` · stop: {'MoE ≤ ' + str(target_moe) if use_moe_stop else str(n_target) + ' cases'}")

    progress_bar = st.progress(0.0, text="Starting…")
    stage_ph = st.empty()
    status = st.empty()
    moe_ph = st.empty()
    latency_ph = st.empty()
    type_ph = st.empty()

    results: List[Dict[str, Any]] = []
    mode_cycle = list(FAILURE_MODES)
    mode_idx = 0
    t_start = time.perf_counter()
    st.session_state["is_running"] = True

    try:
        for i in range(n_target):
            mode = mode_cycle[mode_idx % len(mode_cycle)]
            mode_idx += 1

            render_stage_pipe(stage_ph, 0)
            sample = sample_one_for_mode(chunks_df, mode)
            if sample is None:
                status.warning(f"Could not sample for mode {mode}; skipping.")
                continue
            sample_df = pd.DataFrame([sample])
            try:
                qa_df = generator.generate(sample_df)
            except Exception as exc:
                status.warning(f"Question generation failed ({mode}): {exc}")
                continue
            if qa_df.empty:
                status.warning(f"Empty generation for mode {mode}; skipping.")
                continue
            q_row = qa_df.iloc[0]
            question = cell_text(q_row.get("question"))
            answer = cell_text(q_row.get("answer"))
            gold_chunks = q_row.get("chunks")
            if isinstance(gold_chunks, list):
                gold_context = " | ".join(str(c) for c in gold_chunks)
            else:
                gold_context = cell_text(gold_chunks)

            render_stage_pipe(stage_ph, 1)
            try:
                ev: RowEvaluation = asyncio.run(
                    evaluator.evaluate_row_async(
                        question=question,
                        reference=answer,
                        extra={
                            "type": mode,
                            "source": sample.get("source"),
                            "chapter": sample.get("chapter"),
                        },
                        gold_context=gold_context,
                    )
                )
            except Exception as exc:
                status.error(f"Evaluation failed: {exc}")
                continue

            render_stage_pipe(stage_ph, 2)
            if per_q_ranking_enabled and ev.agent_success:
                ranking = score_per_question_ranking(
                    gold_context=gold_context,
                    gold_answer=answer,
                    retrieved_chunks=ev.chunks
                    or [{"text": c, "score": 1.0, "chunk_id": str(i)} for i, c in enumerate(ev.contexts)],
                    k_values=eval_cfg.k_values,
                    relevance_threshold=eval_cfg.relevance_threshold,
                )
                for name in per_q_ranking_enabled:
                    if name in ranking:
                        ev.metrics[name] = ranking[name]

            flat = ev.to_flat_dict()
            flat["type"] = mode
            results.append(flat)

            done = len(results)
            elapsed = time.perf_counter() - t_start
            rate = done / elapsed if elapsed > 0 else 0
            remaining = (n_target - done) / rate if rate > 0 and not use_moe_stop else 0
            pct = min(1.0, done / n_target) if n_target else 0.0
            progress_bar.progress(
                pct,
                text=(
                    f"{done}/{n_target} ({pct * 100:.1f}%) · "
                    f"elapsed {format_eta(elapsed)} · ETA {format_eta(remaining)}"
                ),
            )
            status.info(
                f"**Last ({mode}):** {question[:100]}{'…' if len(question) > 100 else ''}\n\n"
                f"Agent: {'✅' if ev.agent_success else '❌'} · "
                f"Latency: {ev.agent_latency_ms:.0f} ms · Contexts: {len(ev.contexts)}"
            )

            live_df = pd.DataFrame(results)
            st.session_state["live_results"] = live_df
            with moe_ph.container():
                render_moe_cards(done, confidence, target_moe)
            with latency_ph.container():
                render_latency_charts(live_df, key_prefix=f"live_{done}")
            with type_ph.container():
                render_type_metric_chart(live_df, key_prefix=f"live_type_{done}")

            write_csv_atomic(live_df, out_path)

            if use_moe_stop and all_metrics_meet_moe(
                results, selected, confidence, target_moe
            ):
                status.success(
                    f"Target MoE {target_moe} reached after {done} questions "
                    f"(confidence {confidence * 100:.0f}%)."
                )
                break

        progress_bar.progress(1.0, text=f"Done — {len(results)} question(s)")
        render_stage_pipe(stage_ph, 3)
    finally:
        st.session_state["is_running"] = False

    if results:
        final_df = pd.DataFrame(results)
        st.session_state["live_results"] = final_df
        write_csv_atomic(final_df, out_path)
        st.success(f"Wrote {len(final_df)} rows → `{out_path}`")
        render_post_run_tabs(final_df)

    if st.button("← Back to configuration"):
        st.session_state["screen"] = 2
        st.rerun()
