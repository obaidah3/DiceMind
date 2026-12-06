from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data"

# Prepare charts from the preserved Stage 07 result tables.
core = pd.read_csv(DATA / "core_reanalysis.csv")
fig, ax = plt.subplots(figsize=(8.6, 4.2))
for alg in ["Q-Learning", "SARSA", "DQN", "PPO", "A2C"]:
    sub = core[core.algorithm == alg].sort_values("board")
    ax.plot(sub.board, sub.discounted_return_mean, marker="o", linewidth=2, label=alg)
ax.set_title("Core benchmark — mean discounted return")
ax.set_xlabel("Board size")
ax.set_ylabel("Discounted return")
ax.set_xticks([30, 50, 100])
ax.grid(True, alpha=.25)
ax.legend(ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(ASSETS / "core_discounted_return.png", dpi=180, transparent=False)
plt.close(fig)

runs = pd.read_csv(DATA / "advanced_final_runs.csv")
dyn = pd.read_csv(DATA / "dynamic_test_board_results.csv")
dyn_summary = dyn.groupby(["board", "algorithm"]).success_rate.mean().reset_index()
fig, ax = plt.subplots(figsize=(8.6, 4.2))
for alg in ["DQN", "PPO", "A2C"]:
    sub = dyn_summary[dyn_summary.algorithm == alg].sort_values("board")
    ax.plot(sub.board, sub.success_rate * 100, marker="o", linewidth=2.5, label=alg)
ax.set_title("Dynamic mode — held-out test-board success")
ax.set_xlabel("Board size")
ax.set_ylabel("Mean success across 100 held-out boards (%)")
ax.set_xticks([30, 50, 100])
ax.set_ylim(0, 105)
ax.grid(True, alpha=.25)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(ASSETS / "dynamic_heldout_success.png", dpi=180, transparent=False)
plt.close(fig)

comp = runs[runs["mode"] == "competitive"].groupby(["board", "algorithm"]).success_rate.mean().reset_index()
fig, ax = plt.subplots(figsize=(8.6, 4.2))
for alg in ["DQN", "PPO", "A2C"]:
    sub = comp[comp.algorithm == alg].sort_values("board")
    ax.plot(sub.board, sub.success_rate * 100, marker="o", linewidth=2.5, label=alg)
ax.set_title("Competitive mode — win rate vs fixed greedy opponent")
ax.set_xlabel("Board size")
ax.set_ylabel("Mean win rate across five training seeds (%)")
ax.set_xticks([30, 50, 100])
ax.set_ylim(0, 105)
ax.grid(True, alpha=.25)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(ASSETS / "competitive_win_rate.png", dpi=180, transparent=False)
plt.close(fig)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
NAVY = RGBColor(16, 31, 50)
BLUE = RGBColor(39, 108, 150)
TEAL = RGBColor(40, 150, 146)
GOLD = RGBColor(229, 163, 58)
WHITE = RGBColor(255, 255, 255)
INK = RGBColor(35, 48, 64)
MUTED = RGBColor(103, 119, 139)
PALE = RGBColor(241, 246, 250)


def textbox(slide, x, y, w, h, text, size=18, color=INK, bold=False, font="Aptos", align=None):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    if align is not None:
        p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return shape


def add_bg(slide, color=WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def header(slide, title, kicker=None):
    if kicker:
        textbox(slide, .55, .32, 12, .3, kicker.upper(), 10, TEAL, True)
    textbox(slide, .55, .68, 12.2, .62, title, 27, NAVY, True)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.55), Inches(1.38), Inches(12.2), Inches(.035))
    line.fill.solid(); line.fill.fore_color.rgb = TEAL; line.line.fill.background()


def footer(slide, n):
    textbox(slide, .55, 7.18, 10, .18, "DiceMind · Stage 08–09 Release Candidate", 8, MUTED)
    textbox(slide, 12.1, 7.18, .65, .18, str(n), 8, MUTED, align=PP_ALIGN.RIGHT)


def bullet_list(slide, x, y, w, h, items, size=17, color=INK, gap=8):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame; tf.clear(); tf.word_wrap=True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.name = "Aptos"
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(gap)
        p.bullet = True
    return shape


def card(slide, x, y, w, h, title, value, note="", accent=TEAL):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = PALE
    sh.line.color.rgb = RGBColor(220, 229, 236)
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(.08), Inches(h))
    strip.fill.solid(); strip.fill.fore_color.rgb = accent; strip.line.fill.background()
    textbox(slide, x+.22, y+.18, w-.4, .28, title, 11, MUTED, True)
    textbox(slide, x+.22, y+.52, w-.4, .55, value, 25, NAVY, True)
    if note:
        textbox(slide, x+.22, y+1.08, w-.4, h-1.15, note, 10, MUTED)


def add_table(slide, x, y, w, h, headers, rows, widths=None, font_size=11):
    table_shape = slide.shapes.add_table(len(rows)+1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    table = table_shape.table
    if widths:
        for i, ww in enumerate(widths): table.columns[i].width = Inches(ww)
    for r in range(len(rows)+1):
        for c in range(len(headers)):
            cell = table.cell(r,c)
            cell.margin_left = Inches(.08); cell.margin_right = Inches(.08)
            cell.margin_top = Inches(.03); cell.margin_bottom = Inches(.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (PALE if r % 2 else WHITE)
            cell.text = headers[c] if r == 0 else str(rows[r-1][c])
            for p in cell.text_frame.paragraphs:
                p.font.name = "Aptos"
                p.font.size = Pt(font_size if r else font_size)
                p.font.bold = (r == 0)
                p.font.color.rgb = WHITE if r == 0 else INK
    return table_shape

# Slide 1 — title
s = prs.slides.add_slide(BLANK); add_bg(s, NAVY)
left = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(.18), Inches(7.5))
left.fill.solid(); left.fill.fore_color.rgb = TEAL; left.line.fill.background()
textbox(s, .85, 1.0, 11.7, .35, "REINFORCEMENT LEARNING · INTERACTIVE APPLICATION · EXPERIMENTAL STUDY", 11, TEAL, True)
textbox(s, .85, 1.8, 11.6, 1.0, "DiceMind", 46, WHITE, True)
textbox(s, .88, 2.85, 10.8, .85, "Smart Dice Board Game Using Reinforcement Learning", 25, RGBColor(214,229,239))
textbox(s, .88, 4.55, 10.8, .8, "Stages 08–09 · Interactive Application & Final Documentation", 17, WHITE)
textbox(s, .88, 6.55, 11, .3, "Release Candidate · CPU inference · 180 saved advanced-mode policies", 11, RGBColor(177,194,210))
footer(s,1)

# Slide 2 — overview
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Project at a glance","01 · overview")
card(s,.65,1.8,2.8,1.65,"ADVANCED TRAINING RUNS","180","3 algorithms × 4 modes × 3 boards × 5 seeds",TEAL)
card(s,3.75,1.8,2.8,1.65,"ENVIRONMENT INTERACTIONS","9.216M","51,200 interactions per trained model",BLUE)
card(s,6.85,1.8,2.8,1.65,"SAVED CHECKPOINTS","4,680","Checkpoint interval: 2,048 interactions",GOLD)
card(s,9.95,1.8,2.75,1.65,"EVALUATION EPISODES","13,590","Across advanced-mode evaluation",TEAL)
bullet_list(s,.85,4.1,11.6,2.2,[
    "One configurable board-game MDP with deterministic and advanced environment variants.",
    "Classical references, tabular learning, and DQN / PPO / A2C policies.",
    "Benchmark analysis, model library, interactive simulator, and release documentation."
],17)
footer(s,2)

# Slide 3 — MDP
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Game formulation as an MDP","02 · environment")
bullet_list(s,.75,1.75,5.6,4.8,[
    "State: player position; extended modes add die/resource, board-map, or opponent information.",
    "Core action: choose a die outcome from 1 through 6.",
    "Discount factor γ = 0.97; external horizon = 2N decisions.",
    "Goal N is terminal; horizon exhaustion is a timeout/truncation.",
    "One jump per move; ladders and snakes do not chain in a single transition."
],16)
rows=[("Normal landing","-1"),("Ladder","+20"),("Snake","-20"),("Overshoot","-10; stay"),("Goal","+100; terminal")]
add_table(s,6.8,1.9,5.5,3.55,["Event","Reward / effect"],rows,[2.3,3.2],14)
textbox(s,6.9,5.85,5.4,.55,"BFS minimizes move count; finite-horizon DP optimizes discounted return. They are different reference objectives.",13,BLUE,True)
footer(s,3)

# Slide 4 — boards
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Fixed reference boards and planning oracles","03 · board design")
rows=[
 ("30","3","[2, 4, 5]","133.4900"),
 ("50","4","[2, 5, 6, 4]","149.4853"),
 ("100","8","[3, 5, 5, 3, 5, 3, 6, 6]","150.610174"),
]
add_table(s,.75,1.85,11.8,2.3,["Board size N","BFS moves","BFS dice path","DP reference return"],rows,[1.8,1.8,4.5,3.7],14)
bullet_list(s,.85,4.55,11.5,1.7,[
    "Board sizes: 30, 50, and 100 squares.",
    "Fixed snake/ladder mappings are stored in the application adapter and covered by path tests.",
    "Stage 08 also includes reproducible dynamic demo boards; they are not the official Stage 05 split."
],15)
footer(s,4)

# Slide 5 — algorithms
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Algorithms and baselines","04 · learning methods")
card(s,.75,1.85,3.7,1.9,"CLASSICAL REFERENCES","Random / Heuristic","BFS, stationary VI, finite-horizon DP",TEAL)
card(s,4.8,1.85,3.7,1.9,"TABULAR RL","Q-Learning","SARSA · NumPy implementation",BLUE)
card(s,8.85,1.85,3.7,1.9,"DEEP RL","DQN / PPO / A2C","SB3 · MLP 2×64 · CPU training",GOLD)
bullet_list(s,.9,4.45,11.3,1.6,[
    "Stage 03: 2 tabular algorithms × 3 boards × 5 seeds = 30 runs.",
    "Stage 04: 3 deep algorithms × 3 boards × 5 seeds = 45 runs.",
    "Stage 07 advanced-policy library: 180 saved models, five independent seeds per comparison cell."
],15)
footer(s,5)

# Slide 6 — reward
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Reward engineering","05 · stage 06")
bullet_list(s,.8,1.75,6.0,4.5,[
    "Original reward: goal +100, ladder +20, normal -1, snake -20, overshoot -10.",
    "Minimum-moves reward: -1 per decision, including goal transition.",
    "Potential-based shaping: R′ = R + γΦ(s′) − Φ(s).",
    "Φ(s) = −20 (N−s)/(N−1), with goal potential equal to zero.",
    "Q-Learning and DQN were included in the reward ablation; final evaluation used the original reward scale."
],15)
card(s,7.25,2.0,2.25,1.65,"NEW RUNS","60","Two alternative reward schemes",TEAL)
card(s,9.75,2.0,2.25,1.65,"COMPARISON RECORDS","90","Including 30 reused original controls",BLUE)
textbox(s,7.25,4.25,4.75,1.3,"Finding: Minimum-moves reward accelerated DQN convergence on all tested boards, but slowed Q-Learning. PBRS effects were inconsistent; no Holm-adjusted comparison was significant.",15,INK)
footer(s,6)

# Slide 7 — Stage07 experiment design
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Stage 07 — experimental design","06 · benchmark protocol")
rows=[("Modes","4","Stochastic · Shield · Dynamic · Competitive"),("Algorithms","3","DQN · PPO · A2C"),("Board sizes","3","30 · 50 · 100"),("Training seeds","5","42 · 123 · 2026 · 31415 · 27182"),("Interactions / run","51,200","Fixed interaction budget")]
add_table(s,.8,1.8,11.7,3.2,["Factor","Count","Levels / setting"],rows,[2.7,1.4,7.6],13)
card(s,1.2,5.45,3.1,1.3,"TRAINING RUNS","180","4 × 3 × 3 × 5",TEAL)
card(s,5.1,5.45,3.1,1.3,"INTERACTIONS","9.216M","51,200 × 180",BLUE)
card(s,9.0,5.45,3.1,1.3,"CHECKPOINTS","4,680","Saved throughout training",GOLD)
footer(s,7)

# Slide 8 — core results
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Core benchmark — discounted return","07 · results")
s.shapes.add_picture(str(ASSETS / "core_discounted_return.png"), Inches(.75), Inches(1.65), width=Inches(7.6))
bullet_list(s,8.65,1.9,3.9,4.4,[
    "All 15 algorithm/board summaries report 100% final success mean.",
    "Q-Learning, SARSA, and DQN match BFS minimum moves on the fixed boards.",
    "DQN reaches the finite-horizon DP return on all three board sizes.",
    "PPO and A2C generally use more moves on the smaller and medium boards."
],14)
footer(s,8)

# Slide 9 — dynamic
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Dynamic-board generalization","08 · held-out test results")
s.shapes.add_picture(str(ASSETS / "dynamic_heldout_success.png"), Inches(.75), Inches(1.65), width=Inches(7.6))
bullet_list(s,8.65,1.9,3.9,4.4,[
    "Each size contains 100 held-out test boards.",
    "DQN has the strongest descriptive mean at N=50 and N=100.",
    "PPO is slightly ahead at N=30.",
    "Success declines as the board becomes larger and the held-out task becomes harder."
],14)
footer(s,9)

# Slide 10 — advanced outcomes
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Advanced modes — selected outcomes","09 · results")
rows=[
 ("Stochastic N=30","93.6%","100%","100%"),
 ("Stochastic N=50","98.4%","100%","100%"),
 ("Stochastic N=100","100%","100%","100%"),
 ("Shield (all sizes)","100%","100%","100%"),
 ("Competitive N=30","100%","80%","100%"),
 ("Competitive N=50","100%","80%","100%"),
 ("Competitive N=100","100%","60%","0%"),
]
add_table(s,.7,1.75,11.9,4.3,["Mode / board","DQN","PPO","A2C"],rows,[4.8,2.2,2.2,2.2],13)
textbox(s,.85,6.25,11.3,.42,"All values are means across five trained seeds. Dynamic held-out performance is shown separately on the previous slide.",12,MUTED)
footer(s,10)

# Slide 11 — competitive visual
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Competitive mode — fixed greedy opponent","10 · results")
s.shapes.add_picture(str(ASSETS / "competitive_win_rate.png"), Inches(.75), Inches(1.65), width=Inches(7.6))
bullet_list(s,8.65,2.0,3.8,4.0,[
    "The player acts first; the fixed greedy opponent responds.",
    "Player success has priority over the opponent's move.",
    "The results are from a single-agent policy against a fixed opponent, not MARL.",
    "A2C drops to 0% mean win rate on N=100 in this benchmark."
],14)
footer(s,11)

# Slide 12 — statistics
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Statistical interpretation","11 · inference")
card(s,.85,1.85,3.3,1.75,"ADVANCED PAIRWISE TESTS","324","Pairwise comparison records",TEAL)
card(s,4.95,1.85,3.3,1.75,"HOLM-SIGNIFICANT","0","No adjusted p-value < 0.05",GOLD)
card(s,9.05,1.85,3.3,1.75,"MINIMUM ADJUSTED P","0.2857","Smallest Stage 07 Holm-adjusted p",BLUE)
bullet_list(s,.95,4.2,11.3,2.1,[
    "Primary statistical unit: independently trained model seed (n=5 per cell).",
    "Episodes and dynamic boards are nested evaluation observations, not independent training replications.",
    "Results support descriptive comparisons; they do not prove universal statistical superiority of one algorithm."
],16)
footer(s,12)

# Slide 13 — app
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Stage 08 — Interactive Application","12 · user-facing system")
modules=[
    ("SIMULATOR","Manual play, trained-policy play, event trace, board visualization"),
    ("AGENT COMPARISON","Two policies, matched episode seed, trajectory comparison"),
    ("BENCHMARK EXPLORER","Five-seed summaries, held-out dynamic boards, Holm tests"),
    ("MODEL LIBRARY","180 policy files, seeds, shapes, version, SHA-256"),
    ("REPRODUCIBILITY","Nine-stage roadmap, runtime settings, source-boundary note"),
]
y=1.7
for i,(t,d) in enumerate(modules):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(.9), Inches(y), Inches(11.5), Inches(.82))
    sh.fill.solid(); sh.fill.fore_color.rgb = PALE; sh.line.color.rgb = RGBColor(220,229,236)
    strip = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.9), Inches(y), Inches(.08), Inches(.82))
    strip.fill.solid(); strip.fill.fore_color.rgb = TEAL if i%2==0 else BLUE; strip.line.fill.background()
    textbox(s, 1.18, y+.17, 2.5, .36, t, 12, NAVY, True)
    textbox(s, 3.55, y+.17, 8.4, .42, d, 13, INK)
    y += 1.02
footer(s,13)

# Slide 14 — architecture / limitation
s=prs.slides.add_slide(BLANK); add_bg(s); header(s,"Architecture and evidence boundary","13 · software & provenance")
boxes=[("Streamlit UI",.8,1.95,2.0), ("Game Engine\nAdapter",3.25,1.95,2.0), ("SB3 Model\nLoader",5.7,1.95,2.0), ("180 Saved\nPolicies",8.15,1.95,2.0), ("Stage 07 Data\n& Statistics",10.6,1.95,2.0)]
for t,x,y,w in boxes:
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(1.05))
    sh.fill.solid(); sh.fill.fore_color.rgb=PALE; sh.line.color.rgb=TEAL
    tf=sh.text_frame; tf.text=t; tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    for p in tf.paragraphs:
        p.alignment=PP_ALIGN.CENTER; p.font.name="Aptos"; p.font.size=Pt(15); p.font.bold=True; p.font.color.rgb=NAVY
for x in [2.85,5.3,7.75,10.2]:
    ar=s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(2.25), Inches(.35), Inches(.35))
    ar.fill.solid(); ar.fill.fore_color.rgb=TEAL; ar.line.fill.background()
bullet_list(s,.9,3.65,11.4,2.6,[
    "The supplied Stage 07 archive did not include the original canonical environment source package; Stage 08 uses a separately documented adapter.",
    "The historical Colab runtime history was unavailable. Stage 07 therefore remains Candidate Complete / Pending Independent Review.",
    "All 180 policy files passed hash/ZIP/shape and MLP-forward checks. Full Stable-Baselines3 deserialization and live Streamlit launch remain target-runtime acceptance tests."
],15)
footer(s,14)

# Slide 15 — close
s=prs.slides.add_slide(BLANK); add_bg(s,NAVY)
textbox(s,.8,.65,11.8,.4,"FINAL DELIVERY SUMMARY",11,TEAL,True)
textbox(s,.8,1.4,11.8,.85,"From RL experiments to an interactive project",30,WHITE,True)
bullet_list(s,1.0,2.75,10.9,2.9,[
    "Stage 01–06: preserved historical approved project work.",
    "Stage 07: 180-run advanced benchmark candidate with statistical analysis and model archive.",
    "Stage 08: interactive simulator, model library, comparison, and benchmark explorer.",
    "Stage 09: final report, user/deployment guide, quickstart notebook, QA record, and presentation."
],18,WHITE,12)
textbox(s,.9,6.55,11,.4,"Release status: Stage 08–09 Candidate · Stage 07 provenance limitation documented",12,RGBColor(183,203,219))
footer(s,15)

out = ROOT / "DiceMind_Final_Presentation.pptx"
prs.save(out)
print(out)
