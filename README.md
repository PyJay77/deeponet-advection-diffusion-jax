# DeepONet and Physics-Informed DeepONet for 1D Steady Advection-Diffusion

This repository learns the solution operator $f \mapsto u$ of a 1D steady advection-diffusion problem with two neural operators: a purely data-driven **DeepONet** (assignment Question 2) and a **Physics-Informed DeepONet** (PI-DeepONet, Question 3) that adds the PDE residual and the boundary conditions to the loss.
Everything is written in **JAX** with **Flax NNX** for the networks, **Optax** for optimization and **Orbax** for checkpointing.
The training data come from a finite-difference solver, and the evaluation compares the two models on accuracy, PDE residual and boundary conditions.

> The assignment text is in [docs/02-deeponet-assignment.pdf](docs/02-deeponet-assignment.pdf) and the lecture slides are in [docs/deeponet-slides.pdf](docs/deeponet-slides.pdf). This project covers **only Questions 2 and 3**; Question 1 (learning the derivative operator) is not part of it. Section 6 maps every sub-question to what is implemented and lists the items still open.

---

## 1. Problem statement

The steady advection-diffusion equation on the unit interval with homogeneous Dirichlet boundary conditions is

$$
\nu \frac{d^2 u}{dx^2} - c \frac{du}{dx} = f(x), \qquad x \in [0, 1], \qquad u(0) = u(1) = 0,
$$

with diffusion coefficient $\nu = 0.01$ and advection velocity $c = 1.0$.
The goal is to learn the operator $\mathcal{G}: f \mapsto u$ that maps any source term $f$ from a given family to the corresponding solution $u$.

Because $\nu / c = 0.01$ is small, every solution has a thin **boundary layer** near $x = 1$, of thickness about $\nu / c = 0.01$, where $u$ drops sharply to zero (see the [test samples](#test-samples) below).

## 2. Data generation

All data are generated in [training.ipynb](training.ipynb).

**Source functions.** Each source is a random Fourier sine series

$$
f(x) = \sum_{n=1}^{4} c_n \sin(n \pi x), \qquad c_n \sim \mathcal{N}\left(0, (1/n)^2\right),
$$

with $N = 1000$ independent sources. The decaying standard deviation $1/n$ makes the higher harmonics weaker on average. Every $f$ vanishes at $x = 0$ and $x = 1$.

**Finite-difference solver.** As the assignment prescribes, the equation is discretized on $n_x = 100$ uniformly spaced points ($\Delta x = 1/99$) with centered differences for diffusion and first-order **upwind** differences for advection:

$$
\nu \frac{u_{i-1} - 2u_i + u_{i+1}}{\Delta x^2} - c \frac{u_i - u_{i-1}}{\Delta x} = f_i, \qquad i = 1, \dots, n_x - 2,
$$

with $u_0 = u_{n_x - 1} = 0$. The resulting tridiagonal system of 98 interior unknowns is assembled with `scipy.sparse.diags` and solved with `scipy.sparse.linalg.spsolve`.

**Train/test split.** The first 800 sources are used for training and the last 200 for testing (no shuffling). The arrays are saved in `Models/Arrays/`.

**Normalization.** The targets are standardized with a single scalar mean and standard deviation computed over all entries of the training solutions:

$$
\tilde{u} = \frac{u - \mu_u}{\sigma_u}, \qquad \mu_u = 6.189 \times 10^{-3}, \quad \sigma_u = 0.3797.
$$

(Values recovered in [evaluate_models.ipynb](evaluate_models.ipynb) from the saved arrays.) Both networks predict $\tilde{u}$. Predictions are mapped back to physical units with $u = \sigma_u \tilde{u} + \mu_u$ before evaluation.

> **Note on reproducibility:** the Fourier coefficients are drawn with `scipy.stats.norm.rvs` **without a fixed seed**, so re-running the data-generation cells produces a different dataset than the one behind the results below.

## 3. Method

### 3.1 Operator learning and the DeepONet form

The universal approximation theorem for operators (Chen & Chen, 1995) states that a continuous nonlinear operator can be approximated to arbitrary accuracy by a network of the form "sum of products of two sub-networks": one acting on the input function sampled at a fixed set of sensors, the other acting on the query location. DeepONet (Lu et al., 2021) is a deep-learning implementation of this result:

$$
\mathcal{G}_\theta(f)(y) = \sum_{k=1}^{p} b_k(f) \, t_k(y) + b_0 .
$$

- The **branch net** takes the source sampled at the sensors, $[f(x_1), \dots, f(x_m)]$, and returns $p$ **coefficients** $b_1(f), \dots, b_p(f)$. They depend on the input function but not on the location.
- The **trunk net** takes the query coordinate $y$ and returns $p$ **basis functions** $t_1(y), \dots, t_p(y)$. They depend on the location but not on the input function.
- $b_0$ is a trainable scalar bias.

The prediction is therefore a linear combination of learned basis functions with input-dependent coefficients. Here the sensors are the $m = 100$ grid points and the query points $y$ are the same 100 grid points.

```mermaid
flowchart LR
    F["Source sampled at sensors<br/>f(x₁), f(x₂), …, f(xₘ)"] --> B["Branch net<br/>(MLP)"]
    B --> BK["Coefficients<br/>b₁(f), …, bₚ(f)"]
    Y["Query coordinate<br/>y"] --> T["Trunk net<br/>(MLP)"]
    T --> TK["Basis functions<br/>t₁(y), …, tₚ(y)"]
    BK --> DOT(("Σₖ bₖ tₖ"))
    TK --> DOT
    B0["Bias b₀"] --> SUM(("+"))
    DOT --> SUM
    SUM --> G["G(f)(y)"]
```

<p align="center">
  <img src="docs/figures/deeponet_architecture_slide14.png" alt="DeepONet architecture diagram from the lecture slides" width="800">
</p>

_Figure reproduced from K. Kumar, *DeepONet: Learning Operators with Neural Networks*, lecture slides ([docs/deeponet-slides.pdf](docs/deeponet-slides.pdf)), University of Texas at Austin, slide 14. All rights belong to the author. Reproduced unmodified._

### 3.2 DeepONet (Question 2)

| Component | Setting (from `training.ipynb`) |
|---|---|
| Branch net | MLP $100 \to 128 \to 128 \to 128 \to 100$ |
| Trunk net | MLP $1 \to 128 \to 128 \to 128 \to 100$ |
| Latent dimension $p$ | 100 |
| Activation | $\tanh$ on hidden layers, linear output layer |
| Initialization | Glorot normal weights, zero biases, $b_0 = 0$ |
| Output | $\tilde{u}$ (normalized solution) |

The loss is the mean squared error on the normalized targets, averaged over all (sample, grid point) pairs of the batch:

$$
\mathcal{L}_{\text{data}} = \frac{1}{N_b \, n_x} \sum_{j=1}^{N_b} \sum_{i=1}^{n_x} \left( \mathcal{G}_\theta(f^{(j)})(x_i) - \tilde{u}^{(j)}_i \right)^2 .
$$

The model is evaluated point by point and vectorized with nested `jax.vmap` calls (outer over grid points, inner over the sources in the batch).

### 3.3 Physics-Informed DeepONet (Question 3)

**Architecture.** The branch input is extended with the two PDE coefficients, so it has 102 entries: the 100 source values followed by $c$ and $\nu$ (in this order in the code: `[f, C, NU]`). Since $c$ and $\nu$ are the same for every sample in this dataset, these two extra inputs are constant during training.

| Component | Setting (from `training.ipynb`) |
|---|---|
| Branch net | MLP $102 \to 64 \to 64 \to 64 \to 50$ |
| Trunk net | MLP $1 \to 64 \to 64 \to 64 \to 50$ |
| Latent dimension $p$ | 50 |
| Activation, initialization | as for the DeepONet |

**Loss.** The total loss combines three terms:

$$
\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}} \, \mathcal{L}_{\text{physics}} + \lambda_{\text{BC}} \, \mathcal{L}_{\text{BC}}, \qquad \lambda_{\text{phys}} = 1, \quad \lambda_{\text{BC}} = 10 .
$$

- $\mathcal{L}_{\text{data}}$: MSE between prediction and normalized target, as in Q2.
- $\mathcal{L}_{\text{physics}}$: mean squared PDE residual over all 100 grid points of every source in the batch.
- $\mathcal{L}_{\text{BC}}$: mean squared boundary violation at $y = 0$ and $y = 1$.

**Derivatives by automatic differentiation.** The derivatives in the residual are exact derivatives of the network with respect to the trunk coordinate $y$, obtained with nested `jax.grad` (`u_x = jax.grad(u)`, `u_xx = jax.grad(u_x)`). No finite differences are used in the loss.

**Working with a normalized output.** The network predicts $\tilde{u}$, while the PDE and the boundary conditions are stated for the physical $u = \sigma_u \tilde{u} + \mu_u$. Since $\mu_u$ is a constant,

$$
\frac{du}{dx} = \sigma_u \frac{d\tilde{u}}{dx}, \qquad \frac{d^2u}{dx^2} = \sigma_u \frac{d^2\tilde{u}}{dx^2},
$$

so the residual is computed in physical units as

$$
r(x) = \nu \, \sigma_u \frac{d^2\tilde{u}}{dx^2} - c \, \sigma_u \frac{d\tilde{u}}{dx} - f(x),
\qquad
\mathcal{L}_{\text{physics}} = \text{mean}\left(r^2\right).
$$

The condition $u = 0$ at the boundaries becomes $\tilde{u} = -\mu_u / \sigma_u$. The code averages the squared violation over both boundary points and over the $N_b$ sources of the batch:

$$
\mathcal{L}_{\text{BC}} = \frac{1}{2 N_b} \sum_{j=1}^{N_b} \left[ \left( \tilde{u}^{(j)}(0) + \frac{\mu_u}{\sigma_u} \right)^2 + \left( \tilde{u}^{(j)}(1) + \frac{\mu_u}{\sigma_u} \right)^2 \right] .
$$

The assignment defines $\mathcal{L}_{\text{BCs}}$ with $1/N$ instead of $1/(2N)$, so the term used here is half of the assignment's. With $\lambda_{\text{BC}} = 10$ in the code, the effective weight relative to the assignment's definition is 5.

Note that $\mathcal{L}_{\text{data}}$ is measured in normalized units, while $\mathcal{L}_{\text{physics}}$ is measured in the physical units of $f$.

```mermaid
flowchart LR
    F["Branch input<br/>[f(x₁), …, f(xₘ), ν, c]"] --> B["Branch net"]
    B --> BK["b₁, …, bₚ"]
    Y["Trunk input y"] --> T["Trunk net"]
    T --> TK["t₁(y), …, tₚ(y)"]
    BK --> DOT(("Σₖ bₖ tₖ + b₀"))
    TK --> DOT
    DOT --> U["ũ(y) (normalized)"]
    U --> AD["Automatic differentiation<br/>w.r.t. y: dũ/dy, d²ũ/dy²"]
    U --> LD["L_data<br/>MSE(ũ, ũ_FD)"]
    AD --> LP["L_physics<br/>(νσ ũ'' − cσ ũ' − f)²"]
    U --> LB["L_BC<br/>(ũ + μ/σ)² at y = 0, 1"]
    LD --> L(("L = L_data + 1·L_physics + 10·L_BC"))
    LP --> L
    LB --> L
```

<p align="center">
  <img src="docs/figures/pi_deeponet_architecture_slide30.png" alt="Physics-Informed DeepONet architecture diagram from the lecture slides" width="800">
</p>

_Figure reproduced from K. Kumar, *DeepONet: Learning Operators with Neural Networks*, lecture slides ([docs/deeponet-slides.pdf](docs/deeponet-slides.pdf)), University of Texas at Austin, slide 30. All rights belong to the author. Reproduced unmodified. The slide illustrates the architecture on the 1D Poisson equation $u'' = -f$; in this project the PDE residual is the advection-diffusion one above._

### 3.4 Training settings

| Setting | DeepONet (Q2) | PI-DeepONet (Q3) |
|---|---|---|
| Training samples | 800 (80-20 split, as prescribed) | 720 (the last 80 of the 800 are held out for validation; the assignment does not prescribe a validation split for Q3) |
| Optimizer | AdamW, weight decay $10^{-5}$ (assignment: Adam with weight decay) | AdamW, weight decay $10^{-4}$ (assignment: Adam with weight decay) |
| Learning rate | $10^{-3}$, cosine decay to 0 over all 36 000 steps | $10^{-3}$, `optax.contrib.reduce_on_plateau` (factor 0.1, patience 100, accumulation size 22 steps); the assignment fixes only the patience |
| Batch size | 64 (12 steps per epoch) | 32 (22 steps per epoch) |
| Epochs | 3000 | at most 1000 |
| Early stopping | none | on the validation loss, patience 200 epochs; best weights restored |
| Seeds | `nnx.Rngs(1)`, `jax.random.PRNGKey(0)` for shuffling | same |
| Checkpoint | `Models/deepONet` (Orbax `StandardCheckpointer`) | `Models/deepONetPhysics` |

**Training outcome (from the notebook output):**

- **DeepONet:** the printed batch loss decreases from 0.133 at epoch 0 to $1.80 \times 10^{-5}$ at epoch 2900.
- **PI-DeepONet:** training stopped early at **epoch 232**. The best validation loss, $8.2363 \times 10^{-1}$, was reached at **epoch 32** and is equal, to the printed precision, to the validation loss after epoch 0. The training loss printed at epochs 100 and 200 ($1.11$ and $1.14$) is higher than at epoch 0 ($0.698$). **The physics-informed model essentially did not train**, and the restored weights are those of epoch 32. This should be kept in mind when reading the results below.

## 4. Results

All figures and metrics are produced by [evaluate_models.ipynb](evaluate_models.ipynb), which restores both checkpoints with Orbax. All errors are computed in physical units.

### Metrics

From [Figs/metrics.csv](Figs/metrics.csv). Relative $L^2$ error per sample: $\lVert u_{\text{pred}} - u_{\text{true}} \rVert_2 / \lVert u_{\text{true}} \rVert_2$, then mean, median and maximum over the samples. The PDE residual is the RMS of $\nu u'' - c u' - f$ (autodiff) at the 98 interior points of all test sources. The BC column is the mean of $\lvert u(0) \rvert$ and $\lvert u(1) \rvert$ over the test sources, i.e. half of the assignment's boundary error $\lvert u_{\text{pred}}(0) \rvert + \lvert u_{\text{pred}}(1) \rvert$ (reported separately below). The PDE and BC columns are computed on the test set only.

| Model | Split | Rel. $L^2$ mean | Rel. $L^2$ median | Rel. $L^2$ max | MSE | PDE RMS residual | BC mean abs. |
|---|---|---|---|---|---|---|---|
| DeepONet | train | 0.00514 | 0.00342 | 0.0357 | $1.85 \times 10^{-6}$ | — | — |
| DeepONet | test | **0.00551** | 0.00361 | 0.0225 | $2.71 \times 10^{-6}$ | 0.822 | $1.88 \times 10^{-3}$ |
| PI-DeepONet | train | 0.540 | 0.563 | 1.083 | $5.62 \times 10^{-2}$ | — | — |
| PI-DeepONet | test | **0.543** | 0.572 | 1.006 | $4.84 \times 10^{-2}$ | 0.636 | $2.04 \times 10^{-2}$ |

Additional numbers printed by the evaluation notebook (test set):

| | PDE RMS residual | RMS residual / RMS($f$) | mean $\lvert u(0) \rvert$ | mean $\lvert u(1) \rvert$ |
|---|---|---|---|---|
| DeepONet | 0.8222 | 1.0100 | $2.166 \times 10^{-3}$ | $1.584 \times 10^{-3}$ |
| PI-DeepONet | 0.6363 | 0.7817 | $4.140 \times 10^{-3}$ | $3.672 \times 10^{-2}$ |
| FD solver solution (central differences) | 0.8877 | 1.0904 | — | — |

**Metrics as defined in the assignment (Q3 g).** The average boundary error $\lvert u_{\text{pred}}(0) \rvert + \lvert u_{\text{pred}}(1) \rvert$ is the sum of the last two columns above (equivalently, twice `BC_mean_abs` in `metrics.csv`): $3.750 \times 10^{-3}$ for the DeepONet and $4.086 \times 10^{-2}$ for the PI-DeepONet. The assignment asks for the average **absolute** physics residual $\lvert \nu u'' - c u' - f \rvert$, while the notebook computes the RMS.

> **TODO:** add the mean absolute PDE residual to `evaluate_models.ipynb` and `metrics.csv`.

The DeepONet reaches about 0.55 % mean relative error on unseen sources, with train and test errors of the same size, so it generalizes well within the source family. The PI-DeepONet error is two orders of magnitude larger, which is consistent with the failed training described above.

### Test samples

![Test samples](Figs/test_samples.png)

The first five test sources (top) and the corresponding solutions (bottom). The DeepONet prediction (blue dashed) lies on top of the solver solution (black), including the steep boundary layer at $x = 1$. The PI-DeepONet (orange dotted) captures only the rough trend of each solution: it underestimates the amplitude (strongly for sources 2 and 3), places the extremum too early, and replaces the sharp drop at $x = 1$ with a smooth decay that does not reach zero.

### Pointwise error

![Pointwise error](Figs/test_pointwise_error.png)

Absolute error $\lvert u_{\text{pred}} - u_{\text{true}} \rvert$ on the same five samples (log scale). The DeepONet error stays mostly between $10^{-5}$ and $10^{-3}$, with its largest values (up to about $10^{-2}$) in the boundary layer near $x = 1$. The PI-DeepONet error grows steadily from about $10^{-3}$–$10^{-2}$ at $x = 0$ to $10^{-1}$–$1$ just before $x = 1$, i.e. it accumulates along the advection direction.

### Distribution of the relative error

![Relative L2 error histogram](Figs/relative_error_histogram.png)

Histogram of the per-sample relative $L^2$ error, train (gray) and test (color), on log axes. For the DeepONet the test distribution sits inside the train distribution (roughly $2 \times 10^{-3}$ to $3 \times 10^{-2}$), so there is no sign of overfitting. For the PI-DeepONet both distributions peak around 0.5–0.7: the model is uniformly inaccurate rather than failing on a few outliers.

### Parity plot

![Parity plot](Figs/parity_plot.png)

Predicted vs. reference value for every test grid point. The DeepONet points lie on the diagonal over the whole range of $u$. The PI-DeepONet cloud has a slope well below 1 and its predictions stay roughly within $[-0.8, 0.7]$ while the reference spans about $[-1.7, 1.9]$: the model systematically shrinks the solution towards zero. The loops correspond to individual solution curves.

### PDE residual along $x$

![PDE residual](Figs/pde_residual.png)

RMS over the test sources of the residual $\nu u'' - c u' - f$ at each interior point, for both models (autodiff) and for the solver solution itself (central finite differences, dashed).
- In the interior the **DeepONet residual follows the solver's own residual** (about $10^{-2}$ to $4 \times 10^{-2}$): it reproduces the discrete data, including their deviation from the continuous PDE (see the [Discussion](#5-discussion-q2-vs-q3)).
- Both curves rise to about 7–8 in the boundary layer at $x \to 1$, which dominates their overall RMS (0.822 and 0.888).
- The PI-DeepONet residual is larger in the interior (from about 0.13 at $x = 0$ to about 1 near $x = 0.9$) and is lower than the DeepONet residual only at the first points near $x = 0$ and in the last few points before $x = 1$, where its prediction has no boundary layer at all. Its lower overall RMS (0.636) therefore does **not** mean that it is more physical.

### Trunk basis functions

![Trunk basis functions](Figs/trunk_basis_t1_t5.png)

The first five trunk outputs $t_1, \dots, t_5$ of each model. **Only the span of the basis is determined by training**: any invertible linear mixing of the $t_k$ can be compensated by the branch coefficients $b_k$, so the individual functions are arbitrary combinations and their index/order has no meaning. What is meaningful is the kind of shapes they contain: the DeepONet basis functions have sharp features near $y \approx 0.9$–$1$, which are needed to build the boundary layer, while the PI-DeepONet basis functions are smooth everywhere, consistent with its prediction having no boundary layer.

### Effective dimension of the trunk basis

![Trunk singular values](Figs/trunk_singular_values.png)

Normalized singular values of the matrix of trunk outputs evaluated on 400 points. The singular values decay rapidly and reach a plateau around $10^{-7}$, which is the level of single-precision round-off. Read from the figure, this happens after about 20 values for the DeepONet ($p = 100$) and about 16 for the PI-DeepONet ($p = 50$). The effective dimension of the learned basis is therefore much smaller than $p$: most trunk outputs are linear combinations of the others, and a smaller latent dimension would likely represent the same space.

## 5. Discussion: Q2 vs Q3

### Numerical diffusion of the upwind scheme

The first-order upwind difference can be rewritten exactly as a centered difference plus a diffusion term:

$$
\frac{u_i - u_{i-1}}{\Delta x} = \frac{u_{i+1} - u_{i-1}}{2\Delta x} - \frac{\Delta x}{2} \, \frac{u_{i-1} - 2u_i + u_{i+1}}{\Delta x^2} .
$$

Substituting into the scheme of Section 2 shows that the upwind scheme with $\nu$ is **identical** to the fully centered scheme with an effective diffusion

$$
\nu_{\text{eff}} = \nu + \frac{c \, \Delta x}{2} = 0.01 + \frac{1}{2 \cdot 99} \approx 0.0151 .
$$

So the training data are (a discretization of) the solution of the PDE with $\nu_{\text{eff}} \approx 0.015$, not $\nu = 0.01$. The same identity explains the dashed curve in the [PDE residual figure](#pde-residual-along-x): the central-difference residual of the solver solution, computed with $\nu = 0.01$, is exactly $-\tfrac{c\,\Delta x}{2}$ times its discrete second derivative. It is small in the interior and large in the boundary layer, where $u''$ is large.

### Why the two losses conflict

- $\mathcal{L}_{\text{data}}$ pulls the PI-DeepONet towards the FD solutions, i.e. towards $\nu_{\text{eff}} \approx 0.015$.
- $\mathcal{L}_{\text{physics}}$ enforces the continuous PDE with $\nu = 0.01$ **exactly**, through automatic differentiation.

No function can make both terms vanish. The disagreement is largest in the boundary layer near $x = 1$: its physical thickness $\nu / c = 0.01$ is about one grid spacing ($\Delta x \approx 0.0101$), so the FD data cannot resolve it, while the exact PDE demands a layer of that thickness, inside which $u'' \sim (c/\nu)^2 \, u$.

### What the results show

- The **DeepONet (Q2)** sees only data, so it learns the discrete upwind operator very accurately (0.55 % mean relative test error). Its PDE residual with $\nu = 0.01$ is not small, but it matches the residual of the solver solution itself: the model is as "physical" as its training data, no more.
- The **PI-DeepONet (Q3)** did not converge in this run (best validation loss at epoch 32, early stop at epoch 232, mean relative test error 54 %). Its predictions are smooth, too small in amplitude and have no boundary layer. Its interior residual is about an order of magnitude larger than the DeepONet's, so the physics loss was not satisfied either.
- The data/physics conflict described above means the losses cannot all reach zero together. It is a plausible contributor to the stalled training, but it is not, on its own, a demonstrated explanation of an error this large.

> **TODO (not tested in this repository):** possible next steps to separate the causes are
> (1) generating the data with a centered or higher-resolution scheme (or using $\nu_{\text{eff}}$ in the physics loss) to remove the conflict;
> (2) rescaling $\mathcal{L}_{\text{physics}}$, which is in physical units, against $\mathcal{L}_{\text{data}}$, which is in normalized units, or tuning $\lambda_{\text{phys}}$ and $\lambda_{\text{BC}}$;
> (3) checking the learning-rate schedule (`reduce_on_plateau`) and running more epochs;
> (4) evaluating the PDE residual away from the boundary-layer points.

## 6. Assignment coverage

Status of each sub-question of [the assignment](docs/02-deeponet-assignment.pdf), checked against the notebooks.

### Question 2: DeepONet

| Item | Required | Status in this repository |
|---|---|---|
| 2a | $N = 1000$ Fourier sources, FD solver with $n_x = 100$, central diffusion + upwind advection | Done ([Section 2](#2-data-generation)) |
| 2b | Branch $100 \to 3 \times 128 \to 100$, trunk $1 \to 3 \times 128 \to 100$, Tanh | Done, same sizes |
| 2c | Normalize targets with training statistics | Done (scalar $\mu_u$, $\sigma_u$ over the training set) |
| 2d | 80-20 split, batch 64, Adam (lr $10^{-3}$, wd $10^{-5}$), cosine annealing, 3000 epochs | Done; AdamW (decoupled weight decay) is used for "Adam with weight decay" |
| 2e | Relative $L^2$ error; plot **6** test cases; visualize **8** basis functions | Relative $L^2$ error done. **Partial:** [test_samples.png](Figs/test_samples.png) shows 5 test cases and [trunk_basis_t1_t5.png](Figs/trunk_basis_t1_t5.png) shows 5 basis functions. **TODO:** set `N_SHOW = 6` and `N_BASIS = 8` in `evaluate_models.ipynb` and update the figures |
| 2f | Forward-pass time vs. FD solver time for a single evaluation | **TODO: not implemented** |

### Question 3: Physics-Informed DeepONet

| Item | Required | Status in this repository |
|---|---|---|
| 3a | Reuse the Q2 dataset ($N = 1000$) | Done |
| 3b | Branch input $[f, \nu, c]$, $3 \times 64$ hidden, $p = 50$; autodiff for $u'$, $u''$ | Done; the code concatenates $[f, c, \nu]$ (order differs, no effect since both are constant) |
| 3c | $\mathcal{L}_{\text{data}}$, $\mathcal{L}_{\text{physics}}$, $\mathcal{L}_{\text{BCs}}$ and their weighted sum | Done; $\mathcal{L}_{\text{BC}}$ is normalized by $2N$ instead of $N$ (see [Section 3.3](#33-physics-informed-deeponet-question-3)) |
| 3e | $\lambda_{\text{physics}} = 1$, $\lambda_{\text{BCs}} = 10$, batch 32, Adam (lr $10^{-3}$, wd $10^{-4}$), ReduceLROnPlateau (patience 100), early stopping (patience 200), 1000 epochs | Done; early stopping monitored on 80 validation samples taken from the training split |
| 3f | Track all loss components; plot total, data, physics, BC losses (log scale); bar chart of final losses | **TODO: not implemented.** The training loop stores only the total loss (`LOSS_LIST_Physics`, `VAL_LIST_Physics`); the three components must be returned separately by `loss_function_physics` |
| 3g | Test-set average relative $L^2$ error, average $\lvert$PDE residual$\rvert$, average $\lvert u(0) \rvert + \lvert u(1) \rvert$ | Relative $L^2$ and boundary error done ([Metrics](#metrics)). **Partial:** the PDE residual is reported as RMS, not as mean absolute value |
| 3h | Compare with Q2 | Done ([Section 5](#5-discussion-q2-vs-q3)) |

## 7. Repository structure

```
.
├── training.ipynb                  # data generation, DeepONet (Q2) and PI-DeepONet (Q3) training
├── evaluate_models.ipynb           # checkpoint restore, metrics and figures
├── Models/
│   ├── Arrays/                     # U_computed, U_normalized, U_train, U_test, F_train, F_test (.npy)
│   ├── deepONet/                   # Orbax checkpoint of the DeepONet
│   └── deepONetPhysics/            # Orbax checkpoint of the PI-DeepONet
├── Figs/                           # figures and metrics.csv written by evaluate_models.ipynb
└── docs/
    ├── 02-deeponet-assignment.pdf  # assignment text (this project: Questions 2 and 3)
    ├── deeponet-slides.pdf         # lecture slides (K. Kumar, UT Austin)
    └── figures/                    # architecture figures reproduced from the slides
```

## 8. How to run

1. **Run [training.ipynb](training.ipynb)** top to bottom. It generates the data, saves the arrays in `Models/Arrays/`, trains both models and writes the Orbax checkpoints to `Models/deepONet/` and `Models/deepONetPhysics/`.
   - Warning: this **overwrites** the saved arrays and checkpoints. Since the data are generated without a fixed seed, the new dataset and results will differ from those reported above.
2. **Run [evaluate_models.ipynb](evaluate_models.ipynb)**. It loads the arrays and checkpoints, recovers $\mu_u$ and $\sigma_u$, computes the metrics and saves all figures and `metrics.csv` in `Figs/`.
   - The model classes and the constants (`N_X`, `NU`, `C`, `LENGTH`) in this notebook must match those of the training notebook for the checkpoints to restore.

### Dependencies

The notebooks import `numpy`, `scipy`, `matplotlib`, `jax`, `flax` (NNX API), `optax` (including `optax.contrib`) and `orbax.checkpoint`. The versions below are those installed in the Python 3.12.13 environment that matches the notebooks' kernel metadata:

| Package | Version |
|---|---|
| jax / jaxlib | 0.12.1 |
| flax | 0.12.12 |
| optax | 0.2.9 |
| orbax-checkpoint | 0.12.13 |
| numpy | 2.5.1 |
| scipy | 1.17.1 |
| matplotlib | 3.10.9 |

> **TODO:** there is no `requirements.txt` yet. A proposed one, pinned to the versions above:
>
> ```
> jax==0.12.1
> jaxlib==0.12.1
> flax==0.12.12
> optax==0.2.9
> orbax-checkpoint==0.12.13
> numpy==2.5.1
> scipy==1.17.1
> matplotlib==3.10.9
> jupyter
> ```

## 9. References

- T. Chen, H. Chen, "Universal approximation to nonlinear operators by neural networks with arbitrary activation functions and its application to dynamical systems", *IEEE Trans. Neural Networks* 6(4), 911-917, 1995.
- L. Lu, P. Jin, G. Pang, Z. Zhang, G. E. Karniadakis, "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators", *Nature Machine Intelligence* 3, 218-229, 2021.
- S. Wang, H. Wang, P. Perdikaris, "Learning the solution operator of parametric partial differential equations with physics-informed DeepONets", *Science Advances* 7(40), eabi8605, 2021.
- K. Kumar, "DeepONet: Learning Operators with Neural Networks", lecture slides and assignment, Scientific Machine Learning course, University of Texas at Austin ([slides](docs/deeponet-slides.pdf), [assignment](docs/02-deeponet-assignment.pdf)).
