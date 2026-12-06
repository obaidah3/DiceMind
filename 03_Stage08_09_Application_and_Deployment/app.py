from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dicemind_app.engine import (
    GameEngine, MODES, ALGORITHMS, SEEDS, action_count,
    choose_greedy_action, choose_random_action, choose_bfs_action, run_episode,
)
from dicemind_app.agents import load_trained_model, predict_action, model_filename
from dicemind_app.visuals import board_figure

MODE_LABELS = {
    "deterministic": "Deterministic Core",
    "stochastic": "Stochastic Dice",
    "shield": "Shield Mode",
    "dynamic": "Dynamic Board",
    "competitive": "Competitive vs Greedy Opponent",
}

st.set_page_config(
    page_title="DiceMind | Reinforcement Learning Lab",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.35rem; padding-bottom: 2rem; max-width: 1500px;}
[data-testid="stSidebar"] {background: #101A2A;}
[data-testid="stSidebar"] * {color: #E7EEF8 !important;}
.dm-hero {background: linear-gradient(120deg,#10243A,#173C56); padding: 1.4rem 1.6rem; border-radius: 16px; color: #F8FAFC; margin-bottom: 1rem;}
.dm-hero h1 {color:#FFFFFF; margin:0; font-size:2.1rem;}
.dm-hero p {color:#D7E5F3; margin:.35rem 0 0 0;}
.dm-muted {color:#64748B; font-size:.88rem;}
.dm-chip {display:inline-block; padding:.18rem .55rem; border:1px solid #CBD5E1; border-radius:20px; font-size:.78rem; color:#334155; margin-right:.25rem;}
div[data-testid="stMetric"] {background:#F8FAFC; border:1px solid #E2E8F0; padding:.65rem .8rem; border-radius:12px;}
</style>
""", unsafe_allow_html=True)

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"


def read_csv(name: str):
    path = DATA_DIR / name
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def get_registry():
    path = MODELS_DIR / "model_registry.json"
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading trained policy on CPU...")
def cached_model(mode: str, board: int, algorithm: str, seed: int):
    return load_trained_model(MODELS_DIR, mode, board, algorithm, seed)


def agent_action(controller: str, observation, engine, model=None):
    if controller == "Trained model":
        return predict_action(model, observation)
    if controller == "Heuristic baseline":
        return choose_greedy_action(engine)
    if controller == "Random baseline":
        return choose_random_action(engine)
    if controller == "BFS shortest-move planner":
        return choose_bfs_action(engine)
    raise ValueError("Manual control requires a selected action.")


def create_engine(mode, board, seed, dynamic_seed):
    return GameEngine(
        size=int(board), mode=mode, seed=int(seed),
        dynamic_board_seed=int(dynamic_seed) if mode == "dynamic" else None,
    )


def run_model_episode(mode, board, algorithm, seed, episode_seed, dynamic_seed):
    model = cached_model(mode, int(board), algorithm, int(seed))
    engine = create_engine(mode, board, episode_seed, dynamic_seed)
    summary, history = run_episode(
        engine,
        lambda obs, env: predict_action(model, obs),
    )
    return summary, history, engine


def header():
    st.markdown(
        "<div class='dm-hero'><h1>DiceMind</h1><p>Smart Dice Board Game · Reinforcement Learning Simulator & Benchmark Explorer</p></div>",
        unsafe_allow_html=True,
    )


def simulator_page():
    header()
    st.subheader("Interactive Game Simulator")
    with st.sidebar:
        st.markdown("### Episode setup")
        mode = st.selectbox("Environment", list(MODE_LABELS), format_func=lambda x: MODE_LABELS[x], key="sim_mode")
        board = st.selectbox("Board size", [30, 50, 100], key="sim_board")
        episode_seed = st.number_input("Episode seed", min_value=0, max_value=2_147_483_647, value=42, step=1, key="sim_seed")
        dynamic_seed = st.number_input("Dynamic board seed", min_value=0, max_value=2_147_483_647, value=2026, step=1, key="sim_dynamic_seed")
        controller_options = ["Manual", "Trained model", "Heuristic baseline", "Random baseline"]
        if mode in ("deterministic", "dynamic"):
            controller_options.append("BFS shortest-move planner")
        controller = st.selectbox("Controller", controller_options, key="sim_controller")
        algorithm = "DQN"
        model_seed = 42
        if controller == "Trained model":
            if mode == "deterministic":
                st.warning("Stage 07 model package contains advanced-mode agents. Use a baseline or choose an advanced mode.")
                controller = "Heuristic baseline"
            else:
                algorithm = st.selectbox("Algorithm", list(ALGORITHMS), key="sim_algorithm")
                model_seed = st.selectbox("Training seed", list(SEEDS), key="sim_model_seed")

    # A new engine is created only when the user presses the start button or changes the explicit reset key.
    reset_key = (mode, int(board), int(episode_seed), int(dynamic_seed))
    if "sim_reset_key" not in st.session_state:
        st.session_state.sim_reset_key = None
    if "sim_engine" not in st.session_state:
        st.session_state.sim_engine = None
    if st.button("Start / Reset Episode", type="primary") or st.session_state.sim_reset_key != reset_key:
        st.session_state.sim_engine = create_engine(mode, board, episode_seed, dynamic_seed)
        st.session_state.sim_reset_key = reset_key
        st.session_state.sim_history = []
        st.session_state.sim_last_action = None
        st.rerun()

    engine = st.session_state.sim_engine
    if engine is None:
        st.info("Start an episode to initialize the board.")
        return

    model = None
    if controller == "Trained model":
        try:
            model = cached_model(mode, int(board), algorithm, int(model_seed))
            st.sidebar.success(f"Loaded {model_filename(mode, board, algorithm, model_seed)}")
        except Exception as exc:
            st.error(f"Could not load trained policy: {exc}")
            st.info("Install the pinned application requirements, then restart the app.")
            return

    left, right = st.columns([1.35, 1])
    with left:
        st.plotly_chart(board_figure(engine), use_container_width=True, config={"displayModeBar": False})
    with right:
        st.markdown("#### Live state")
        c1, c2 = st.columns(2)
        c1.metric("Player position", f"{engine.position} / {engine.size}")
        c2.metric("Move", f"{engine.moves} / {engine.horizon}")
        c3, c4 = st.columns(2)
        c3.metric("Cumulative reward", f"{engine.reward_total:.1f}")
        c4.metric("Outcome", engine.outcome.replace("_", " ").title())
        if mode == "stochastic":
            st.info(f"Observed die: **{engine.visible_die}** · Reroll token: **{'available' if engine.reroll_available else 'used'}**")
        elif mode == "shield":
            st.info(f"Shield token: **{'available' if engine.shield_available else 'used'}**")
        elif mode == "competitive":
            st.info(f"Opponent position: **{engine.opponent_position}**")
        elif mode == "dynamic":
            st.warning(
                f"Demo board ID: {engine.board.board_id}. This board is generated by the Stage 08 adapter, "
                "not drawn from the official Stage 05 board pool. Dynamic policy observation semantics "
                "are shape-checked, but this demo is not an official held-out benchmark replay."
            )

        manual_action = None
        if controller == "Manual" and not engine.done:
            labels = engine.action_labels()
            selected = st.selectbox("Choose your action", labels, key=f"manual_{engine.moves}_{engine.mode}_{engine.size}")
            manual_action = labels.index(selected)

        b1, b2 = st.columns(2)
        step_clicked = b1.button("Step", disabled=engine.done, use_container_width=True)
        run_clicked = b2.button("Run to finish", disabled=engine.done or controller == "Manual", use_container_width=True)

        if step_clicked:
            try:
                if controller == "Manual":
                    action = int(manual_action)
                else:
                    action = agent_action(controller, engine.observation(), engine, model)
                record = engine.step(action)
                st.session_state.sim_history = list(engine.history)
                st.session_state.sim_last_action = record
                st.rerun()
            except Exception as exc:
                st.error(f"Step failed: {exc}")

        if run_clicked:
            try:
                while not engine.done:
                    action = agent_action(controller, engine.observation(), engine, model)
                    engine.step(action)
                st.session_state.sim_history = list(engine.history)
                st.rerun()
            except Exception as exc:
                st.error(f"Episode failed: {exc}")

    if engine.history:
        last = engine.history[-1]
        st.markdown("#### Last transition")
        detail = (
            f"Move {last['move']}: action {last['action']} · die {last['die_used']} · "
            f"{last['event']} · {last['position_before']} → {last['position_after']} · "
            f"reward {last['reward']:.1f}"
        )
        st.write(detail)
        st.dataframe(pd.DataFrame(engine.history).tail(12), use_container_width=True, hide_index=True)
    if engine.done:
        st.success(f"Episode finished: {engine.outcome.upper()} in {engine.moves} moves. Total reward = {engine.reward_total:.1f}.")


def comparison_page():
    header()
    st.subheader("Trained Agent Comparison")
    st.caption("Two policies are evaluated on the same board size, environment mode, episode seed, and dynamic-board seed.")
    with st.form("compare_form"):
        c1, c2, c3 = st.columns(3)
        mode = c1.selectbox("Environment", ["stochastic", "shield", "dynamic", "competitive"], format_func=lambda x: MODE_LABELS[x])
        board = c2.selectbox("Board size", [30, 50, 100])
        episode_seed = c3.number_input("Episode seed", min_value=0, max_value=2_147_483_647, value=4242, step=1)
        dynamic_seed = st.number_input("Dynamic board seed", min_value=0, max_value=2_147_483_647, value=2026, step=1)
        a1, a2 = st.columns(2)
        alg_a = a1.selectbox("Agent A", list(ALGORITHMS), index=0)
        seed_a = a1.selectbox("Agent A training seed", list(SEEDS), index=0)
        alg_b = a2.selectbox("Agent B", list(ALGORITHMS), index=1)
        seed_b = a2.selectbox("Agent B training seed", list(SEEDS), index=0)
        submitted = st.form_submit_button("Run matched comparison", type="primary")
    if submitted:
        with st.spinner("Loading both trained policies and running matched episodes..."):
            try:
                model_a = cached_model(mode, int(board), alg_a, int(seed_a))
                model_b = cached_model(mode, int(board), alg_b, int(seed_b))
                engine_a = create_engine(mode, board, episode_seed, dynamic_seed)
                engine_b = create_engine(mode, board, episode_seed, dynamic_seed)
                summary_a, history_a = run_episode(engine_a, lambda obs, env: predict_action(model_a, obs))
                summary_b, history_b = run_episode(engine_b, lambda obs, env: predict_action(model_b, obs))
                st.session_state.compare_results = {
                    "a": summary_a, "b": summary_b,
                    "history_a": history_a, "history_b": history_b,
                }
            except Exception as exc:
                st.error(f"Comparison could not be completed: {exc}")
                return
    results = st.session_state.get("compare_results")
    if results:
        summary = pd.DataFrame([
            {"Agent": "A", **results["a"]},
            {"Agent": "B", **results["b"]},
        ])
        st.dataframe(summary, use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Agent A trajectory**")
            st.dataframe(pd.DataFrame(results["history_a"]), use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Agent B trajectory**")
            st.dataframe(pd.DataFrame(results["history_b"]), use_container_width=True, hide_index=True)
        chart = pd.DataFrame({
            "Agent": ["A", "B"],
            "Moves": [results["a"]["moves"], results["b"]["moves"]],
            "Reward": [results["a"]["reward"], results["b"]["reward"]],
        })
        st.bar_chart(chart.set_index("Agent"))
        st.caption("A single matched episode is an illustrative replay, not an independent statistical comparison. Use Benchmark Explorer for the five-seed benchmark summaries.")


def benchmark_page():
    header()
    st.subheader("Benchmark Explorer")
    adv = read_csv("advanced_final_runs.csv")
    if adv.empty:
        st.error("Benchmark data not found in the release package.")
        return
    mode_options = sorted(adv["mode"].dropna().unique().tolist())
    c1, c2 = st.columns(2)
    mode = c1.selectbox("Environment", mode_options, format_func=lambda x: MODE_LABELS.get(x, x.title()))
    board = c2.selectbox("Board size", [30, 50, 100])
    selected = adv[(adv["mode"] == mode) & (adv["board"] == board)].copy()
    group = selected.groupby("algorithm", as_index=False).agg(
        models=("run_id", "count"),
        success_mean=("success_rate", "mean"),
        success_sd=("success_rate", "std"),
        timeout_mean=("timeout_rate", "mean"),
        reward_mean=("discounted_return_mean", "mean"),
        moves_mean=("moves_mean", "mean"),
        training_seconds_mean=("training_seconds", "mean"),
    )
    st.dataframe(group.round(4), use_container_width=True, hide_index=True)
    metric = st.selectbox("Metric", ["success_mean", "timeout_mean", "reward_mean", "moves_mean", "training_seconds_mean"],
                          format_func=lambda x: {
                              "success_mean": "Success rate", "timeout_mean": "Timeout rate",
                              "reward_mean": "Mean discounted return", "moves_mean": "Mean moves",
                              "training_seconds_mean": "Training time (seconds)",
                          }[x])
    fig = px.bar(group, x="algorithm", y=metric, color="algorithm", text_auto=".3f",
                 title=f"{MODE_LABELS.get(mode, mode)} · Board {board}")
    fig.update_layout(showlegend=False, margin=dict(t=60, b=20, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)

    if mode == "dynamic":
        st.markdown("#### Held-out dynamic-board performance")
        dyn = read_csv("dynamic_test_board_results.csv")
        dyn = dyn[(dyn["board"] == board)]
        dyn_summary = dyn.groupby("algorithm", as_index=False).agg(
            test_boards=("board_id", "nunique"),
            mean_board_success=("success_rate", "mean"),
            mean_board_moves=("moves_mean", "mean"),
        )
        st.dataframe(dyn_summary.round(4), use_container_width=True, hide_index=True)
        st.caption("The 100 held-out test boards per size are the Stage 07 benchmark split. The app's Dynamic Board simulator creates separate demo boards and does not replace these test records.")

    pairwise = read_csv("advanced_pairwise_comparisons.csv")
    pairwise = pairwise[(pairwise["mode"] == mode) & (pairwise["board"] == board)]
    if not pairwise.empty:
        st.markdown("#### Pairwise tests after Holm correction")
        st.dataframe(pairwise[["metric", "algorithm_a", "algorithm_b", "mean_difference_a_minus_b", "exact_permutation_p", "holm_adjusted_p"]].round(4), use_container_width=True, hide_index=True)
        st.caption("Statistical unit: independently trained model seed. Evaluation episodes and dynamic boards are nested observations.")


def model_library_page():
    header()
    st.subheader("Trained Model Library")
    registry = pd.DataFrame(get_registry())
    if registry.empty:
        st.error("Model registry not found.")
        return
    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Mode", sorted(registry["mode"].unique()))
    board = c2.selectbox("Board", [30, 50, 100])
    algorithm = c3.selectbox("Algorithm", list(ALGORITHMS))
    view = registry[(registry["mode"] == mode) & (registry["board"] == board) & (registry["algorithm"] == algorithm)]
    st.metric("Available policies", len(view))
    st.dataframe(view[["filename", "seed", "observation_dim", "action_count", "sb3_version", "sha256"]],
                 use_container_width=True, hide_index=True)
    st.caption("All 180 files are included in the release. The app validates observation and action dimensions against the selected saved policy before running inference.")


def project_page():
    header()
    st.subheader("Project & Reproducibility")
    st.markdown("### Nine-stage roadmap")
    roadmap = pd.DataFrame([
        ["01", "Research & Project Design", "Approved / preserved"],
        ["02", "Environment Engineering", "Approved / preserved"],
        ["03", "Classical RL & Baselines", "Approved / preserved"],
        ["04", "Deep Reinforcement Learning", "Approved / preserved"],
        ["05", "Advanced Environment Engineering", "Approved / preserved"],
        ["06", "Reward Engineering", "Approved / published"],
        ["07", "Experimental Benchmarking", "Candidate complete; source-provenance limitation documented"],
        ["08", "Interactive Application", "Standalone application adapter included in this release"],
        ["09", "Documentation & Deployment", "Documentation bundle included; deployment target still to be selected"],
    ], columns=["Stage", "Name", "Status"])
    st.dataframe(roadmap, use_container_width=True, hide_index=True)
    st.markdown("### Important implementation note")
    st.warning(
        "The Stage 07 review archive includes trained models, benchmark artifacts, protocols, and Stage 07 runners, "
        "but it does not include the original dicemind core/advanced environment source package. This Stage 08 release "
        "therefore contains a standalone simulator adapter reconstructed from the written environment contract and "
        "the saved policy signatures. It reproduces the saved observation dimensions and action spaces; a fresh "
        "Stable-Baselines3 inference replay is required in the deployment environment. Dynamic demo boards are "
        "generated separately and are not the official Stage 05 held-out boards."
    )
    st.markdown("### Run locally")
    st.code("python -m venv .venv\n# Activate the environment\npip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.markdown("### Reference specifications")
    st.write("Board sizes: 30, 50, 100 · Gamma: 0.97 · Maximum episode horizon: 2N decisions · 180 advanced trained policies · CPU inference.")
    report = ROOT / "docs" / "FINAL_PROJECT_REPORT.md"
    if report.exists():
        st.download_button("Download final project report", report.read_bytes(), file_name=report.name, mime="text/markdown")


with st.sidebar:
    st.markdown("# DiceMind")
    page = st.radio("Workspace", ["Simulator", "Agent Comparison", "Benchmark Explorer", "Model Library", "Project & Reproducibility"])
    st.markdown("---")
    st.caption("Stage 08 · Interactive Application")
    st.caption("CPU inference · Stable-Baselines3 2.9.2")

if page == "Simulator":
    simulator_page()
elif page == "Agent Comparison":
    comparison_page()
elif page == "Benchmark Explorer":
    benchmark_page()
elif page == "Model Library":
    model_library_page()
else:
    project_page()
