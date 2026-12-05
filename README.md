# Stable.jl

[![CI](https://github.com/haavardhvarnes/Stable.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/haavardhvarnes/Stable.jl/actions/workflows/CI.yml)

An extension of [Distributions.jl](https://github.com/JuliaStats/Distributions.jl)
for the [α-stable distribution](https://en.wikipedia.org/wiki/Stable_distribution) —
the heavy-tailed family advocated by Mandelbrot, Taleb and many others for
modeling financial returns and other extreme-event data.

```julia
using Stable

d = AlphaStable(0.0, 1.5, 0.3, 2.0)   # μ, α, β, σ

pdf(d, 0.5)
cdf(d, 0.5)
quantile(d, 0.99)
cf(d, 0.7)                # characteristic function
x = rand(d, 10_000)       # Chambers–Mallows–Stuck sampling

fit_mle(AlphaStable, x)   # maximum likelihood (McCulloch start + Nelder–Mead)
```

## Installation

Registered in the personal registry at
[`haavardhvarnes/JuliaRegistry`](https://github.com/haavardhvarnes/JuliaRegistry).
From a fresh Julia REPL:

```julia
using Pkg
Pkg.Registry.add(RegistrySpec(url = "https://github.com/haavardhvarnes/JuliaRegistry"))
Pkg.add("Stable")
```

## Status, support and reuse

This is a personal package, published in the open because it may be useful to
others. It is maintained on a when-needed basis: there is **no support
commitment**, and issues or pull requests may go unanswered.

That said, it is MIT-licensed precisely so the code can outgrow this
repository. If you find it useful, help yourself — fork it, vendor pieces of
it, or develop it into a properly maintained community package in the General
registry. No permission needed; a note back is appreciated but not required.
The numerical core is a Julia port of
[qastable](https://gitlab.com/s_ament/qastable) by Ament & O'Neil (MIT), whose
attribution should travel with the code (see [LICENSE](LICENSE) and
[NOTICE](NOTICE)).

## Parameterization

`AlphaStable(μ, α, β, σ)` uses **Zolotarev's (M) parameterization (= Nolan's S0)
consistently** across pdf, cdf, cf, sampling, moments and fitting. In this
parameterization:

- `α = 2` is `Normal(μ, √2 σ)`,
- `α = 1, β = 0` is `Cauchy(μ, σ)`,
- `mean(d) = μ + σζ` for `α > 1`, with `ζ = -β tan(πα/2)`.

Software using the classical S1 parameterization (e.g. scipy, R stabledist)
differs by the location shift `σζ`: `X_M = X_S1 + σζ`.

## Supported parameter ranges

The pdf/cdf use the quadrature + series methods of
[Ament & O'Neil (qastable)](https://gitlab.com/s_ament/qastable), which cover:

| case | pdf | cdf / quantile |
|---|---|---|
| `β = 0` | `α ∈ [0.5, 2]` | `α ∈ [0.5, 2]` |
| `β ≠ 0` | `α ∈ [0.5, 0.9] ∪ [1.1, 2]` | `α ∈ [1.1, 2]` |

Outside these ranges a `DomainError` is thrown. All numerics run in `Float64`.

## Fitting

- `fit_mle(AlphaStable, x)` / `fitstable(x)` — maximum likelihood: McCulloch's
  (1986) quantile estimator seeds a Nelder–Mead (Optim.jl) run maximizing the
  log-likelihood; falls back to the McCulloch estimate if the optimizer fails.
  Restricted to `α ∈ [1.11, 2)`. Short samples use the exact quadrature
  likelihood. Once a sample is long enough for the FFT pdf to be cheaper
  (from ~500 points at `α ≈ 1.8`, ~2000 at `α ≈ 1.2–1.5`), the fit uses the
  FFT likelihood instead: 1.2–5.7x faster on 750–10,000 points, with α and β
  within ~2e-4 of the quadrature fit.
- `fitcullstable(x)` — the McCulloch quantile estimator alone (fast, consistent).
- `fitmlestable(x; likelihood = :auto)` — the underlying routine, returning
  `(params, loglike, status, likelihood)`; `likelihood = :batch` or `:fft`
  forces the choice. `loglike` is always the exact quadrature value.
- `refitstable(d, x)` — warm-started refit.

## Batch evaluation

- `pdf_batch(d, xs)` / `logpdf_batch(d, xs)` / `cdf_batch(d, xs)` — hoisted,
  SIMD-batched quadrature kernel spliced with the tail series: identical
  accuracy to the scalar functions (~1e-13) at roughly 140 ns/point
  single-threaded (≈3x faster with Julia threads). This is the likelihood
  engine behind `fit_mle`.
- `pdf_fft(d, xs)` / `logpdf_fft(d, xs)` — FFT inversion of the
  characteristic function with series tails (~1e-6 absolute in the body and
  exact relative tails for `α ≥ 0.5`; degrades below that). Covers
  `α ∈ (0.9, 1.1)` with `β ≠ 0` where the quadrature tables have no rule.
- `quantile(d, ps)` switches to an interpolated inverse-cdf grid for 64+
  probabilities; scalar quantiles use a tail-series-seeded Newton solver with
  the pdf as exact derivative (~30 µs, exact for extreme `p` — no clamping).
- `ccdf(d, x)` evaluates upper-tail probabilities at full relative accuracy
  (no `1 - cdf` cancellation), and the deep lower `cdf` tail likewise.

## Testing

```julia
using Pkg; Pkg.test("Stable")
```

The suite (700+ assertions) checks the quadrature tables against an
independent adaptive-quadrature oracle built on Nolan's integral
representation, Kolmogorov–Smirnov tests of the sampler against the cdf, cf ↔
pdf Fourier consistency, moment formulas against numerical integrals, and
parameter recovery of the estimators.

## References

- Ament & O'Neil (2017), *Accurate and efficient numerical calculation of
  stable densities via optimized quadrature and asymptotics*,
  [arXiv:1607.04247](https://arxiv.org/pdf/1607.04247.pdf) —
  [qastable](https://gitlab.com/s_ament/qastable), origin of the core numerics.
- Nolan, *Numerical calculation of stable densities and distribution
  functions* — [pdf](http://fs2.american.edu/jpnolan/www/stable/density.pdf).
- Weron (2004), *Computationally intensive Value at Risk calculations* —
  [pdf](http://sfb649.wiwi.hu-berlin.de/papers/pdf/SFB649DP2005-008.pdf).
- Borak, Härdle & Weron (2005), *Stable distributions* —
  [pdf](http://prac.im.pwr.edu.pl/~hugo/publ/SFB2005-008_Borak_Haerdle_Weron.pdf).
- McCulloch (1986), *Simple consistent estimators of stable distribution
  parameters*.
