# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Julia package (`Stable`) extending Distributions.jl with the α-stable distribution:
`AlphaStable{T} <: ContinuousUnivariateDistribution` with parameters `(μ, α, β, σ)`.
**Zolotarev's (M) parameterization (= Nolan's S0) is used consistently throughout** — pdf, cdf,
cf, `rand`, `mean` and the fitted parameters all agree on it. Keep that invariant when touching
anything: in this parameterization `α = 2` is `Normal(μ, √2σ)` and `α = 1, β = 0` is
`Cauchy(μ, σ)`, and other software (scipy, R stabledist, Nolan's S1) may differ by the shift
`σζ` where `ζ = -β tan(πα/2)`.

The numerics are a Julia port of Ament & O'Neil's *qastable* MATLAB code
(https://gitlab.com/s_ament/qastable), following:

- Weron: http://sfb649.wiwi.hu-berlin.de/papers/pdf/SFB649DP2005-008.pdf
- Nolan: http://fs2.american.edu/jpnolan/www/stable/density.pdf
- Ament & O'Neil: https://arxiv.org/pdf/1607.04247.pdf
- Borak, Härdle & Weron: http://prac.im.pwr.edu.pl/~hugo/publ/SFB2005-008_Borak_Haerdle_Weron.pdf

## Commands

- Run tests: `julia --project=. -e 'using Pkg; Pkg.test()'` (or directly:
  `julia --project=. test/runtests.jl`; Test is a stdlib so both work)
- Instantiate deps after checkout: `julia --project=. -e 'using Pkg; Pkg.instantiate()'`
- Quick REPL session: `julia --project=.` then `using Stable`
- There is no separate build/lint step. Format with Runic.jl if installed (it currently is not).
- GitHub: `haavardhvarnes/Stable.jl` (public, MIT — numerics attribution to qastable in
  LICENSE; README declares personal-use intent, no support commitment). CI
  (`.github/workflows/CI.yml`) runs the test suite on Julia LTS + stable. The committed
  Manifest pins the maintainer's resolve; CI deletes it before instantiating.
- Registered in the personal registry `haavardhvarnes/JuliaRegistry` (clone at
  `~/.julia/registries/JuliaRegistry`). To release a new version: bump `version` in
  Project.toml, commit and push (a release is a Project.toml-only commit on main, no git tag),
  then from the repo root run
  `julia +1.12.6 -e 'using LocalRegistry; register(pwd(); registry = "JuliaRegistry", push = true)'`.
  Pass `pwd()`, not `"."`: LocalRegistry 0.5 reads a one-component string as a package name
  (`Unknown package .`). `+1.12.6` because LocalRegistry is only installed in that Julia's
  global environment; to release with another version, first run `Pkg.add("LocalRegistry")`
  in it.

## Supported parameter ranges (throw `DomainError` outside)

- `β = 0`: `α ∈ [0.5, 2]` for pdf and cdf
- `β ≠ 0`: pdf `α ∈ [0.5, 0.9] ∪ [1.1, 2]`, cdf (and hence quantile) `α ∈ [1.1, 2]`
- MLE fitting restricts to `α ∈ [1.11, 2)` for this reason.

All numerics run in `Float64` (the quadrature node tables are Float64); the struct itself is
generic in `T` and inputs are converted.

## Architecture

Three layers; the standard-law numerics (μ = 0, σ = 1) are separate from the
Distributions.jl interface:

1. **Standard-law numerics** — `stable_pdf.jl` / `stable_cdf.jl` are dispatchers picking per
   region: symmetric closed forms (α = 2, α = 1) → tail series above the
   `tail_series_threshold` bound (`*_series_infinity.jl`, `loggamma` ratios to stay in
   Float64; the **deep lower tail returns the reflected series sum directly** — never
   `1 - (1 - tiny)`, which would destroy relative accuracy) → otherwise a fixed-node
   Fourier-integral quadrature (`*_integral.jl`, hard-coded qastable nodes as `const GX_*`/
   `GW_*`). The quadrature integrand realizes the reflection identity analytically, so it is
   valid on both sides of ζ. `quadrature_kernel.jl` is the batch engine: per-(α, β)
   `StableQuadKernel` caches hoisted node vectors (`t`, phase offset `u`, weight `w`) so a
   point costs one cos/sin + two fma per node, batched with LoopVectorization `@tturbo`
   (threads when Julia has them; ~140 ns/pt single-threaded vs 1.4-3.4 µs scalar).
   `stable_pdf_series_zero.jl` and the `*_integrand.jl` files are reference implementations.
2. **Distributions.jl interface** — `alphastable.jl`: struct + validation, `pdf`/`cdf`/
   `logpdf`, `ccdf` (upper tail via the series sum, full relative accuracy), scalar `quantile`
   (bisection-safeguarded **Newton with the pdf as exact derivative, seeded by inverting the
   leading tail-series term** — ~30 µs, exact for extreme p, no clamping), batch `quantile` on
   ≥ 64 points via an interpolated inverse-cdf grid over `cdf_batch`, `cf`, `rand`
   (Chambers–Mallows–Stuck **plus the `+ζ` shift converting the S1 draw to S0**), and the
   batch API `pdf_batch`/`logpdf_batch`/`cdf_batch` (quadrature accuracy). `stable_pdf_fft.jl`
   holds `stablechar` (single source of truth for `cf`), the FFT batch pdf
   (`pdf_fft`/`logpdf_fft`: body window between the tail thresholds, cf-decay-sized grid,
   ~1e-6 body accuracy, series tails — the only path covering α ∈ (0.9, 1.1) with β ≠ 0; the
   cf is sampled on t ≥ 0 only, with the grid shift folded into its location term, and
   inverted by one complex-to-real FFTL `brfft`; tail points use the kernel's hoisted
   `tail_series_coefficients`; the spline is built over the body window only), and
   `stdstable_pdf_quad`, an independent QuadGK/Nolan-integral pdf used as the test oracle
   (itself fragile near α = 1 — the reliable oracle there is direct cf inversion with the
   stable phase rewrite `s·t + ζ·t·expm1((α-1)·log t)`, see the pdf_fft testset).
3. **Fitting** — `fit.jl`: `fitcullstable` (McCulloch quantile estimator; his ζ **is** the S0
   location, so it is returned as μ directly) seeds `fitmlestable` (Optim.jl **Nelder–Mead**
   maximizing the log-likelihood; the objective clamps parameters into the supported region so
   no explicit constraints are needed). The likelihood is chosen **once per fit, at the
   starting point** (`likelihood = :auto`; `:batch`/`:fft` force it): the exact `logpdf_batch`
   for short samples, `logpdf_fft` once `4·n ≥` the FFT grid size (`fft_likelihood_cheaper`,
   via `stable_pdf_fft_gridsize`), where the FFT's fixed grid cost is outweighed by its lower
   per-point cost. Switching per call would make the objective discontinuous mid-search. The
   reported `loglike` is always the exact `logpdf_batch` value. Falls back to the McCulloch
   estimate if the optimizer fails or worsens the likelihood. `fit_mle(AlphaStable, x)` /
   `fitstable` / `refitstable` wrap it.

`docs/acceleration-research.md` records the 2026 harmonic-analysis survey (verified idea
shortlist with citations) that motivated the kernel/quantile/FFT design; consult it before
attempting further speedups — it documents which approaches were refuted and why.

## Deliberate design decisions (do not "fix" these back)

- S0 consistency fixes applied during the 2026 modernization, all verified in tests against
  quadrature/sampling: pdf divides by σ; `rand` adds ζ and uses the `1/(2α)` CMS exponent;
  `mean = μ + σζ` for α > 1; the α = 2 branches use variance 2σ²; the symmetric cdf takes the
  complement in the deep left tail; McCulloch μ is not converted to S1.
- Unsupported (α, β) regions throw `DomainError` (the older sibling code printed and returned
  NaN); the fitting objective avoids them by clamping α into [1.1, 2] before evaluating the
  likelihood. `pdf_fft` has no range restriction.
- Vectorized `pdf(d, xs)`/`logpdf(d, xs)` methods were dropped — use broadcasting
  (`pdf.(d, xs)`) or `pdf_fft`/`logpdf_fft` for large batches. The batch `quantile` method was
  kept because it is a genuinely different (grid) algorithm.
- Dierckx was replaced by Interpolations (already a dep) for the FFT grid spline; the local SQP
  solver used by the sibling version was not ported. Fitting used JuMP + Ipopt through v0.3.1
  and was swapped to Optim.jl Nelder–Mead in v0.4.0: identical optima on all benchmark
  datasets, ~45 fewer dependencies, no binary solver artifacts (see the docstring of
  `fitmlestable`).
- FFTW was replaced by FFTL (pure-Julia, MIT, AbstractFFTs plans) in December 2026, for
  dependencies rather than speed: the FFT is ≤ 10% of `pdf_fft`'s time, so the swap alone
  measured 0.94–1.07x, but it drops the GPL FFTW binary and the MKL/LazyArtifacts chain
  (manifest 128 → 108 packages). The 1.3–19x `pdf_fft` speedup of the same change came from
  the tail, cf-grid and spline rewrites (see `docs/acceleration-research.md` §4). FFTL was
  one month old (v0.3.5) at the switch; if it ever misbehaves, `brfft` from FFTW.jl is a
  one-line swap back (same name, signature and scaling).
- `test/MonthRolling.csv` is legacy sample data for manual experiments; the test suite does not
  use it.

## Prior versions elsewhere (context — do not edit those folders)

Earlier attempts live under `../`; their fixes were ported here in July 2026, so they are now
reference-only:

- `../Distributions/AlphaStable/` — the source of the ported fixes (flat include style, FFT pdf,
  SQP fitting). Superseded by this repo.
- `../Distributions/Stable/` — stale byte-copy of this repo's pre-modernization state.
- `../Distributions/qastable/` — original MATLAB sources (`mfiles/`) plus a direct Julia port;
  the authority when a quadrature/series port is in doubt.
- `../StableDist/StandardStable/` — separate Borak/Härdle/Weron FFT attempt (`borak.jl`,
  `weronfft.jl`).
- Reference papers (PDFs) in `../Distributions/docs/` and `../StableDist/docs/`.
