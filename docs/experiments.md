# Experiments

All Monte Carlo experiments use the synchronous coupling, in which two solutions share the Brownian increments and differ only in their initial states. Euler–Maruyama (EM) and the split scheme are driven by the same increments. The split scheme solves the multiplicative noise exactly, so each step multiplies every coordinate by a positive log-normal factor of mean one.

## Motivating examples (`motivating_examples.py`)

The script writes `out/motivating_examples.json`, which feeds Figure 1 and Tables 2–4. All three examples use m = 1 and have exact solutions.

| Example | Model | Settings | Paths | Seed |
|---|---|---|---|---|
| Distance to the zero solution (Figure 1a, Table 2) | dZ = −Z dt + σZ dW, Z₀ = 1 | σ² = 6, h = 0.25, T = 1.5 | 10⁶ | 7 |
| Additive noise (Table 4) | dZ = −Z dt + σ dW, started at 1 and 0 | σ = 0.5, 2; h = 0.5, 1.5, 2.5; T = 3 | 10⁶ per law | 8 |
| Positivity (Figure 1b, Table 3) | dZ = −Z dt + σZ dW, Z₀ = 1 | σ² = 2, T = 4, h from 0.01 to 2 | 10⁵ | 9 |

- For the distance to the zero solution, W₁(Law(Z_t), δ₀) = E|Z_t| = e^{−t}. The script compares it with the bound of Oh et al. (2024, Thm. 3.6(i); [arXiv:2402.14989](https://arxiv.org/abs/2402.14989)) with prefactor 2, and with EM and the split scheme (exact drift flow).
- With additive noise the noise cancels in the difference, so the W₁ distance is e^{−t} for the SDE and |1 − h|ⁿ for EM, for every σ. The script estimates it with the empirical W₁ of two independent samples (sorted coupling).
- The positivity example compares the share of EM paths with a negative state at some grid time with the exact value 1 − (1 − p)ⁿ, where p = Φ((h − 1)/(σ√h)). Split paths stay positive.

## Scalar linear model (`scalar_linear.py`)

The script writes `out/scalar_linear.json`, which feeds Figure 3a and Table 1.

dZ = −mZ dt + σZ dW with m = 1, σ² ∈ {0.5, 2, 6} and 35 step sizes in [0.05, 4]. For the pair started at 1 and 0, the script estimates the one-step W₁ factor of EM, of the split scheme with the exact drift flow and of the split scheme with an implicit Euler drift step, from 4·10⁵ draws each, and stores the closed forms next to them. Seed 0.

## Nonlinear model, geometric model, convergence test (`nonlinear_positivity_convergence.py`)

The script writes `out/nonlinear_positivity_convergence.json`, which feeds Figure 4 and the values quoted in Section 5. One generator with seed 1 drives the three blocks in this order.

| Block | Drift | Noise | Settings | Paths | Split drift step |
|---|---|---|---|---|---|
| Nonlinear | f(z) = −2z + sin z per coordinate, d = 3 | σ = (0.5, 0.8, 1) | T = 6; h = 0.05, 0.5, 1, 1.5; starts (1, 2, 0.5) and (0.2, 0.1, 3) | 4·10⁴ | implicit Euler |
| Geometric | f(z) = −3z + c(z), c(z) = 0.5 softplus(z − 1) + 0.3, d = 8 | σ = 1 | T = 20; h = 0.05, 0.1, 0.2, 0.5, 1; start 0.5 | 4000 | exponential Euler |
| Convergence | f(z) = −2z + sin z, d = 1 | σ = 0.8 | T = 1; h = 2⁻ᵏ, k = 2, …, 8; start 1 | 3000 | implicit Euler |

- The nonlinear block records the mean ℓ¹ and Euclidean distances of the coupled pair over time, and the bound (1 + mh)⁻ⁿ‖D₀‖₁ with m = 1.
- The geometric block records the share of paths with a negative coordinate and the per-path minima. The exponential-Euler step keeps the state positive because c ≥ 0.
- The convergence test records the mean absolute error at T = 1 against an explicit Milstein reference with step 2⁻¹² on the same Brownian path, and the fitted slopes.

## Coupled paths (`coupled_paths.py`)

The script writes `out/coupled_paths.json`, which feeds Figure 3b–c and Table 6.

- One coupled pair in coordinate 3 of the nonlinear model (σ = 1, starts 0.5 and 3, h = 1.5, T = 12) under EM and the split scheme. Seed 0.
- The per-path ratio ‖D_T‖₁/‖D₀‖₁ at T = 6 for the nonlinear model. The seed (1) and draw order are those of the nonlinear block, so the path means match `out/nonlinear_positivity_convergence.json` exactly.
- The closed-form EM factor on an (h, σ²) grid. It is not plotted; `make_figures.py` draws Figure 2 from the closed form.

## Intervals for Table 6 (`coupled_paths_intervals.py`)

The script writes `out/coupled_paths_intervals.json`, from which `make_tables.py` writes `out/table_nonlinear_ratio_ci.tex`, the version of Table 6 with intervals.

The script reruns the per-path ratios at T = 6 with the seed (1) and draw order of `coupled_paths.py` and checks that it reproduces the stored means, medians and shares. It then adds

- ±1.96 standard errors for the mean ratios;
- distribution-free 95% intervals for the medians from order statistics;
- Wilson 95% intervals for the share of paths with ratio above one.

## Intervals (`uncertainty.py`)

The script writes `out/uncertainty.json`, which holds the intervals in Figures 3a and 4.

The script reruns the scalar linear model (seed 0) and the three blocks above (seed 1) with the same draws and checks that it reproduces the stored values. It then adds

- standard errors of the Monte Carlo factors of the scalar linear model;
- Wilson 95% intervals for the negative-path share of the geometric model, and all its per-path minima at h = 0.1 for the empirical distribution in Figure 4b;
- per-path errors of the convergence test and the extra step h = 2⁻¹, which uses the same fine increments, so the values for h ≤ 2⁻² and the fitted slopes do not change;
- the per-seed share of training batches with a negative latent coordinate in the classification experiment.

Monte Carlo means carry ±1.96 standard errors, and shares carry Wilson 95% intervals. The minima of the geometric model (Figure 4b) carry a Dvoretzky–Kiefer–Wolfowitz band of half-width √(ln(2/0.05)/(2N)) with N = 4000. The empirical W₁ of the additive-noise example (Table 4) carries a t interval with 9 degrees of freedom from ten disjoint batches of 10⁵ samples, and the seed-paired accuracy differences of the classification experiment carry t intervals with 4 degrees of freedom.

## Classification experiment (`classification/train.py`, `classification_aggregate.py`)

Each run writes one JSON file to `classification/results*/`. The aggregates are in `out/classification_agg.json` and `out/classification_paired.json`. Figure 5 and Table 7.

The three model types follow LSDE, LNSDE and GSDE of Oh et al. (2024), whose full implementation is at [yongkyung-oh/Stable-Neural-SDEs](https://github.com/yongkyung-oh/Stable-Neural-SDEs). The models here are small versions written for this experiment.

- Each series has 24 observation times with gaps drawn from an exponential law with mean 2 and clipped to [0.5, 6]. The class c ∈ {0, 1} fixes a mean level (2c − 1)·0.3, and each observation is that level plus standard normal noise. There are 400 training, 100 validation and 200 test series. A threshold on the sample mean reaches 0.925 test accuracy.
- The model has latent dimension 16 and drift −a ⊙ Z + g(Z) with a learnable decay rate a = softplus(a_raw) + 10⁻³. The noise is σ ⊙ Z dW for the LNSDE- and GSDE-type models and σ ⊙ dW for the LSDE-type model. g is bounded for LSDE and LNSDE and nonnegative for GSDE, whose initial state and jumps pass through a softplus so the state starts nonnegative. The readout is linear on the mean latent state at the observation times.
- The solvers are EM and the split solver with the exact noise flow and the exponential-Euler drift step. For the LSDE-type model the split solver uses the explicit Euler drift step, so its update equals the EM update.
- The grid covers three models, two solvers, maximum step h ∈ {0.25, 0.5, 1, 2} and seeds 0–4, 120 runs in total. The integration step never crosses an observation time.
- Training uses Adam with learning rate 3·10⁻³, batch size 32, 50 epochs and gradient-norm clipping at 5. The model is selected by validation accuracy, and the test accuracy averages the softmax over three noise draws.

## Seeds

| Experiment | Generator | Seed |
|---|---|---|
| Scalar linear model | `numpy.random.default_rng` | 0 |
| Nonlinear, geometric, convergence (one generator, in this order) | `default_rng` | 1 |
| Coupled pair of Figure 3b | `default_rng` | 0 |
| Distance ratios of Figure 3c and Table 6, and their intervals | `default_rng`, same draws as the nonlinear block | 1 |
| Figure 1a, Table 2 | `default_rng` | 7 |
| Table 4 | `default_rng` | 8 |
| Figure 1b, Table 3 | `default_rng` | 9 |
| Classification data | `default_rng(20000 + s)`, s = 0, 1, 2 for training, validation, test | 20000–20002 |
| Classification training | `torch.manual_seed`, `numpy.random.seed` | 0–4 |
