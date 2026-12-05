# FFT-based evaluation of the stable pdf on a vector of points, by numerical
# inversion of the characteristic function (Witkovsky; Carr & Madan;
# Borak, Härdle & Weron). Fast for large batches — see pdf_fft / logpdf_fft.
# The transform is FFTL's brfft (pure Julia; replaced FFTW, see
# docs/acceleration-research.md for the measurements behind this design).
#
# References:
# - https://www.researchgate.net/publication/281465412 (Witkovsky)
# - Madan et al (1999): http://faculty.baruch.cuny.edu/lwu/890/ADP_Transform.pdf
# - http://prac.im.pwr.edu.pl/~hugo/publ/SFB2005-008_Borak_Haerdle_Weron.pdf

# Characteristic function of the alpha-stable distribution in Nolan's
# 0-parameterization (= Zolotarev's (M) form), matching stable_pdf/stable_cdf.
function stablechar(t::Float64, mu::Float64, alfa::Float64, beta::Float64,
                    sigma::Float64)
    μ, α, β, σ = mu, alfa, beta, sigma
    t == 0.0 && return complex(1.0)
    if α != 1.0
        # Two rewrites keep the skewness term accurate through α → 1, where the
        # naive forms cancel catastrophically and the cf silently degrades
        # toward the symmetric one:
        # - expm1 form of (σ|t|)^(1-α) - 1 (σ > 0 and t ≠ 0 here, so the log
        #   argument is positive)
        # - tan(πα/2) as -cot(π(α-1)/2): α - 1 is exact near 1, while the
        #   rounding of πα/2 near π/2 costs ~5 digits in the direct tangent
        logphi = im * μ * t - σ^α * abs(t)^α *
                 (1 + im * β * sign(t) * (-1 / tan(pi * (α - 1) / 2)) *
                      expm1((1 - α) * log(σ * abs(t))))
    else
        logphi = im * μ * t - σ * abs(t) * (1 + im * β * (2 / pi) * sign(t) * log(σ * abs(t)))
    end
    return exp(logphi)
end

stablechar(t::Real, mu::Real, alfa::Real, beta::Real, sigma::Real) =
    stablechar(Float64(t), Float64(mu), Float64(alfa), Float64(beta), Float64(sigma))

# Standardized body window [lower, upper] of stable_pdf_fft: between the two
# tail-series thresholds. At exactly α = 1 with β ≠ 0, ζ = -β·tan(π/2) ≈ ∓8e15
# is a floating-point artifact and the (M)-form tail series in (x - ζ) is
# meaningless, so a fixed window is used with a dedicated tail evaluation.
function fft_body_bounds(α::Float64, β::Float64)
    α == 1.0 && β != 0.0 && return -50.0, 50.0
    n_inf = pdf_series_terms(α, β)
    ζ = stable_zeta(α, β)
    return -tail_series_threshold(α, -ζ, n_inf), tail_series_threshold(α, ζ, n_inf)
end

# FFT grid (n points, steps dx and dt, left edge g_lo) covering the standardized
# body window [w_lo, w_hi] plus padding against aliasing.
function fft_grid(α::Float64, β::Float64, w_lo::Float64, w_hi::Float64)
    # frequency range needed for the cf to decay below ~1e-16, and a grid
    # step fine enough for ~1e-6 cubic-spline accuracy
    t_need = (-log(1e-16))^(1 / α)
    dx_target = min(0.1, pi / t_need)
    # spatial padding so the periodized tail images stay below ~1e-6
    c_tail = α * max(tail_cdf_coefficient(α, β), tail_cdf_coefficient(α, -β))
    pad = clamp((max(c_tail, 1e-4) / 1e-6)^(1 / (1 + α)), 8.0, 4000.0)

    # the 2^20 cap is only reached for α ≲ 0.7; below α ≈ 0.5 even that
    # grid cannot resolve the cf decay and accuracy degrades (documented)
    span = (w_hi - w_lo) + 2 * pad
    n = clamp(nextpow(2, ceil(Int, span / dx_target)), 1024, 1 << 20)
    return n, span / n, 2 * pi / span, w_lo - pad
end

# Number of grid points stable_pdf_fft would use for x (0 when every point lies
# in the tails). Building the grid is pdf_fft's fixed cost, so this is what a
# caller weighs against length(x) when choosing between pdf_fft and pdf_batch.
function stable_pdf_fft_gridsize(x::AbstractVector{<:Real}, mu::Real, alfa::Real,
                                 beta::Real, sigma::Real)
    μ, α, β, σ = Float64(mu), Float64(alfa), Float64(beta), Float64(sigma)
    lower, upper = fft_body_bounds(α, β)
    lo, hi = Inf, -Inf
    for xi in x
        s = (Float64(xi) - μ) / σ
        if lower <= s <= upper
            lo = min(lo, s)
            hi = max(hi, s)
        end
    end
    isfinite(lo) || return 0
    return fft_grid(α, β, lo - 0.5, hi + 0.5)[1]
end

# Grid design: work on the standardized law, restrict the FFT/spline to the
# body window between the two tail-series thresholds (points beyond them get
# the certified series instead of spline extrapolation), size the frequency
# range from the known cf decay |cf(t)| = exp(-t^α), and pad the spatial span
# so that the FFT's periodized tail images alias below ~1e-6. This keeps the
# grid size data-independent (the body window is threshold-capped) and lifts
# the accuracy of the old data-spanning grid (~1e-4) to ~1e-6 with exact
# relative accuracy in the tails.
function stable_pdf_fft(x::AbstractVector{<:Real}, mu::Real, alfa::Real,
                        beta::Real, sigma::Real; check::Bool = true)
    μ, α, β, σ = Float64(mu), Float64(alfa), Float64(beta), Float64(sigma)
    (0.0 < α <= 2.0 && σ > 0.0) ||
        throw(DomainError((α, σ), "stable_pdf_fft requires 0 < α ≤ 2 and σ > 0"))
    isempty(x) && return Float64[]

    n_inf = pdf_series_terms(α, β)
    ζ = stable_zeta(α, β)
    alpha_one_skewed = α == 1.0 && β != 0.0
    lower, upper = fft_body_bounds(α, β)

    # x-independent tail-series coefficients (as in StableQuadKernel), so a
    # tail point costs one evalpoly instead of ~90 loggamma/sin calls
    if alpha_one_skewed
        c_up = c_lo = Float64[]
    else
        c_up = tail_series_coefficients(α, β, n_inf; cdf = false)
        c_lo = β == 0.0 ? c_up : tail_series_coefficients(α, -β, n_inf; cdf = false)
    end

    out = Vector{Float64}(undef, length(x))
    body_idx = Int[]
    body_s = Float64[]
    for (i, xi) in pairs(x)
        s = (Float64(xi) - μ) / σ
        if s > upper
            out[i] = (alpha_one_skewed ? alpha_one_skewed_tail_pdf(s, β) :
                      tail_pdf_eval(c_up, s, α, ζ)) / σ
        elseif s < lower
            out[i] = (alpha_one_skewed ? alpha_one_skewed_tail_pdf(s, β) :
                      tail_pdf_eval(c_lo, -s, α, -ζ)) / σ
        else
            push!(body_idx, i)
            push!(body_s, s)
        end
    end

    if !isempty(body_idx)
        w_lo = minimum(body_s) - 0.5
        w_hi = maximum(body_s) + 0.5
        n, dx, dt, g_lo = fft_grid(α, β, w_lo, w_hi)

        # The density is real, so its cf is Hermitian (φ(-t) = conj φ(t)): sample
        # it on t = k·dt ≥ 0 only and let a complex-to-real FFT supply the
        # negative half. The shift to the grid's left edge g_lo is folded into
        # the cf's location term, so the output index m is the point
        # g_lo + m·dx directly, with no twiddle factors before or after.
        psi = conj.(stablechar.((0:(n ÷ 2)) .* dt, -g_lo, α, β, 1.0))
        pdfk = brfft(psi, n)

        # the spline is only evaluated inside the body window, so build it there
        # (plus 32 nodes, past which the end conditions' influence, ~0.27^k, is
        # below rounding), not over the aliasing padding
        i_lo = max(1, floor(Int, (w_lo - g_lo) / dx) + 1 - 32)
        i_hi = min(n, ceil(Int, (w_hi - g_lo) / dx) + 1 + 32)
        seg = pdfk[i_lo:i_hi]
        seg .*= dt / (2 * pi)
        itp = Interpolations.scale(interpolate(seg, BSpline(Cubic(Line(OnGrid())))),
                                   range(g_lo + (i_lo - 1) * dx; step = dx,
                                         length = length(seg)))
        for (b, s) in enumerate(body_s)
            out[body_idx[b]] = itp(s) / σ
        end
    end

    if check
        # guard against spline undershoot in regions of vanishing density
        @. out = ifelse(out <= 0, sqrt(eps(Float64)), out)
    end
    return out
end

# Nodes v, exact log v and weights of a 36-point trapezoidal rule (step 1/5,
# τ ∈ [-3.2, 3.8]) for ∫_0^∞ e^{-v} H(v) dv under Takahasi & Mori's
# double-exponential map for exponentially decaying half-line integrands,
# v = exp(τ - e^{-τ}). Used by alpha_one_skewed_tail_pdf.
const A1_TAIL_V, A1_TAIL_LOGV, A1_TAIL_W = let h = 0.2, τ = h .* (-16:19)
    lv = τ .- exp.(-τ)
    v = exp.(lv)
    (v, lv, h .* v .* exp.(-v) .* (1 .+ exp.(-τ)))
end

# Pdf at exactly α = 1 with β ≠ 0 beyond the FFT window (|s| > 50): ~1e-15
# relative accuracy in ~140 ns. With a = |s| and βs = ±β (reflection
# f(-s; 1, β) = f(s; 1, -β)), inverting stablechar gives
#     f(s) = (1/π) Re ∫_0^∞ exp(-t + i(a t + b t log t)) dt,   b = (2/π) βs,
# which oscillates ~6a times before e^{-t} decays (adaptive quadgk on it took
# up to ~0.15 s per point). Rotating the path to t = i u, where e^{iat} decays,
# removes the oscillation:
#     f(s) = (1/π) ∫_0^∞ exp(-u (a + b log u)) sin((1 + βs) u) du.
# For βs ≥ 0 the closing arc vanishes. For βs < 0 the rotated integrand grows
# again once u > e^{a/|b|} ≥ e^{78}, so the path instead returns to the real
# axis along Im t = U = 100/a. That leg is O(e^{-aU}) times (1 + βs), since at
# βs = -1 (where the rotated integral is exactly 0) the true density is
# doubly-exponentially small, so it is negligible relative to f and one
# formula serves both signs. With u = v/a,
#     f(s) = 1/(π a) ∫_0^∞ e^{-v} exp(ε v (log a - log v)) sin(κ v) dv,
#     ε = b/a, κ = (1 + βs)/a.
# The integrand is e^{-v} times a mild perturbation of κv, except for a v log v
# singularity at v = 0 that limits Gauss–Laguerre to O(n^-3) convergence
# (1e-9 at n = 160). Under the double-exponential map the integrand is entire
# in τ and the 36-node rule converges geometrically: ≤ 7e-16 relative against
# 256-bit quadrature for all a ≥ 50 (≤ 5e-16 down to a = 10; the rule fails
# for a ≲ 2). At βs = -1 (the Landau law's short tail) 1 + βs is exactly 0
# (Sterbenz), so the result is 0; the true density is below floatmin there.
function alpha_one_skewed_tail_pdf(s::Float64, β::Float64)
    a = abs(s)
    isinf(a) && return 0.0
    βs = s >= 0 ? β : -β
    ε = (2 / pi) * βs / a
    κ = (1 + βs) / a
    L = log(a)
    acc = 0.0
    @inbounds for k in eachindex(A1_TAIL_W)
        v = A1_TAIL_V[k]
        acc += A1_TAIL_W[k] * exp(ε * v * (L - A1_TAIL_LOGV[k])) * sin(κ * v)
    end
    return acc / (pi * a)
end

# Adaptive-quadrature pdf based on Nolan's integral representation
# (Borak, Härdle & Weron eq. 5-8). Slower than stable_pdf but independent of
# the precomputed quadrature tables — useful for verification.
function stable_pdf_quad(x::Real, mu::Real, alpha::Real, beta::Real, sigma::Real)
    return stdstable_pdf_quad(Float64((x - mu) / sigma), Float64(alpha),
                              Float64(beta)) / Float64(sigma)
end

function stdstable_pdf_quad(x::Float64, alpha::Float64, beta::Float64)
    α, β = alpha, beta
    halfpi = pi / 2

    if α != 1.0
        ζ = -β * tan(pi * α / 2)
        ξ = atan(-ζ) / α
        c = α / (α - 1)
        if x == ζ
            return gamma(1 + 1 / α) * cos(ξ) / (pi * (1 + ζ^2)^(1 / (2 * α)))
        elseif x < ζ
            return stdstable_pdf_quad(-x, α, -β)
        else
            V(θ) = cos(α * ξ)^(1 / (α - 1)) * (cos(θ) / sin(α * (ξ + θ)))^c *
                   cos(α * ξ + (α - 1) * θ) / cos(θ)
            xc = (x - ζ)^c
            int, _ = quadgk(θ -> V(θ) * exp(-xc * V(θ)), -ξ, halfpi;
                            rtol = 1e-10, atol = 1e-13)
            return α * (x - ζ)^(1 / (α - 1)) / (pi * abs(α - 1)) * int
        end
    else
        β == 0.0 && return 1 / (pi * (1 + x^2))
        β < 0.0 && return stdstable_pdf_quad(-x, α, -β)
        V1(θ) = (2 / pi) * ((halfpi + β * θ) / cos(θ)) *
                exp((1 / β) * (halfpi + β * θ) * tan(θ))
        g1 = exp(-halfpi * x / β)
        int, _ = quadgk(θ -> V1(θ) * exp(-g1 * V1(θ)), -halfpi, halfpi;
                        rtol = 1e-10, atol = 1e-13)
        return g1 / (2 * β) * int
    end
end
