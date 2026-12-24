# Description of On-the-Fly Evaluator
---

The following text describes a Streamlit app that evaluates an agent with generated questions. It receives an input CSV file that contains the input chunks. Please create a new file, do not overwrite anything. Path to "Agent config" and "Evaluation config" (default to `configs/agent.yaml` and `configs/evaluation.yaml`). **Output directory** where the output will be saved to. **Question / Answer column** names

## 1. Streamlit UI of an interactive dashboard for on-the-fly agent evaluation.

Screen 1
When the page is loaded, it should check if the input CSV file (passed as input parameter looks healthy). Check if it contains the following columns: source,chunks,chapter. Check if all the columns are filled. If it looks healthy, then show a message about it, if not, then show a warning message. Show the input CSV filename and the number of rows. Create button with the label: "Test agent". Call the agent with a simple "Hello" message and if the response is successful, then show a green sign that it is okay. When the user clicks the next button, then the next screen appears:

Screen 2
Show the following form elements:
- **Metrics section** — individual checkboxes for every supported metric, initialized from `evaluation.yaml` when possible. 
- **Question types** - which failure modes to generate questions for (all by default)
- Show the following options:
	- **Number of test cases** if this option is selected, the a number of test cases are evaluated
	- **Until reach confidence** if this option is selected, then a confidence with the usual confidence scores and a margin of error becomes available. The target applies to
		- **Each question type** (default): the number of questions per type comes from `configs/sd_priors.csv`, either for all metrics together (Bonferroni correction) or for each metric on its own. The sampling plan is shown before the run.
		- **All question types pooled**: quick check with worst-case σ = 0.5
- **Run evaluation** button, if clicked then proceed to Screen 3

Screen 3
#### Live evaluation behaviour
The evaluation starts running in the following way:
- Read the input CSV
- Cycle through the available failure modes and generate a question for the actual failure mode
- Send the question to the agent
- Evaluate the answer for all the metrics checked on Screen 2 (Check evaluate_rag_metrics.py for metrics evaluation)
	- the MRR, MAP, nDCG should also be calculated for the current question and answer (not for the corpus)
- Show a progress bar with % completed, elapsed time, and ETA
- Use the following nice visualization to show the state of the evaluation
'''
import streamlit as st

STAGES = ["Generating question", "Querying agent", "Evaluating answer"]
ICONS  = ["❓", "🤖", "⚖️"]

CSS = """<style>
.pipe{display:flex;align-items:center;gap:8px;margin:12px 0}
.node{flex:1;padding:10px;border-radius:10px;text-align:center;
      border:2px solid #ddd;color:#999;font-size:0.9rem}
.node.done{border-color:#2e7d32;color:#2e7d32}
.node.active{border-color:#1976d2;color:#1976d2;font-weight:600;
      animation:pulse 1.2s ease-in-out infinite}
.arrow{color:#bbb}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(25,118,210,.5)}
                 50%{box-shadow:0 0 0 8px rgba(25,118,210,0)}}
</style>"""

def render(ph, active):
    parts = []
    for i, (s, ic) in enumerate(zip(STAGES, ICONS)):
        cls = "done" if i < active else "active" if i == active else ""
        mark = "✅" if i < active else ic
        parts.append(f'<div class="node {cls}">{mark}<br>{s}</div>')
    ph.markdown(CSS + '<div class="pipe">' +
                '<span class="arrow">→</span>'.join(parts) + '</div>',
                unsafe_allow_html=True)

bar, stage_ph = st.progress(0.0), st.empty()
for i in range(n_iter):
    render(stage_ph, 0); q = generate_question()
    render(stage_ph, 1); a = agent.ask(q)
    render(stage_ph, 2); score = evaluate(q, a)
    bar.progress((i + 1) / n_iter, text=f"Row {i+1}/{n_iter}")
'''

- Status line for the last question (truncated), agent success/failure
- **Latency over questions** line chart:
  - Agent call latency
  - Mean retrieval-metric latency
  - Mean generation-metric latency
  - Mean end-to-end metric latency
- **Mean scores by question type** scatter (score vs sample size `n`, coloured by type, symbol by group: retrieval / generation / end-to-end)
- Live **Margin of Error** cards (worst-case σ = 0.5): processed rows, confidence level, ± MoE; with a target per question type, the progress of every type instead

The UI prevents starting a second evaluation while one is running (`is_running` session flag). Results are appended to the output file (same name as the input CSV), into the output folder.

#### Post-run analysis tabs
The following tabs appear after a run:

1. **🤖 Agent metrics**
   - Overall mean / median for agent telemetry columns (latency, LLM calls, tokens, etc.)
   - Breakdown by failure mode
   - Histograms and bar charts per agent metric

2. **📏 Evaluation metrics**
   - Metric / evaluation latency statistics
   - Retrieved-chunk statistics (`chunk_length` / `n_contexts`)
   - Overall and by-type tables for all score metrics (lexical + Ragas + ranking)