# DiceMind Application Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit UI]
    UI --> SIM[Interactive Simulator]
    UI --> CMP[Matched Agent Comparison]
    UI --> BEN[Benchmark Explorer]
    UI --> LIB[Model Library]
    SIM --> ENG[Standalone Game Engine Adapter]
    CMP --> ENG
    SIM --> LOADER[SB3 Model Loader]
    CMP --> LOADER
    LOADER --> MODELS[180 Saved Policies]
    BEN --> RESULTS[Stage 07 CSV Results]
    LIB --> REGISTRY[Model Registry + SHA-256]
    ENG --> OBS[Observation and Action Contract]
    OBS --> LOADER
    RESULTS --> REPORT[Final Project Report]
```

## Runtime layers

- **Presentation:** Streamlit controls, Plotly board, metrics, comparison and tables.
- **Game adapter:** fixed board maps, game transitions, horizon, resource rules, stochastic die, shield, dynamic demo-board generation, and fixed greedy opponent.
- **Policy interface:** Stable-Baselines3 `DQN`, `PPO`, and `A2C` loaded on CPU; selected models are checked against expected observation dimensions and discrete action counts.
- **Evidence layer:** original Stage 07 run tables, held-out dynamic evaluation, pairwise statistics, QA/provenance, model registry, and hashes.

## Model interface dimensions

| Mode | Observation shape | Discrete actions |
|---|---:|---:|
| Stochastic | N + 8 | 2 |
| Shield | N + 2 | 12 |
| Dynamic | 2N + 1 | 6 |
| Competitive | 2N + 1 | 6 |

For N = 30, 50, 100, the respective shapes are validated against the 180-entry registry and the saved policy network input/output layers.

## Boundary between historical benchmark and new application

The application consumes the historical data and saved policies. It does not retrain or rewrite them. The environment adapter is a separate implementation based on the written rules because the Stage 07 review archive omitted the canonical environment source package. The original project and Stage 01–07 artifacts remain untouched.
