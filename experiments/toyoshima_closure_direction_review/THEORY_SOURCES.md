# Primary theory-source fact check

**Retrieved:** 2026-11-12. This is a targeted check of the three named sources only. It makes no claim that any theorem's assumptions hold for particular *C. elegans* data or a project model.

## Findings at a glance

| Source/claim | Assessment |
|---|---|
| Takens (1981): `2d+1` delay coordinates embed | **Supported with a critical definition of `d`:** the theorem's `m` is the dimension of a compact smooth manifold, not the box dimension of a fractal attractor. It is generic in a pair consisting of a smooth diffeomorphism and a smooth scalar observation. It is not a finite/noisy/preprocessing guarantee. |
| Stark (1999): forced-system extension | **Partly supported; exact theorem conditions not verified.** The title, year, DOI, abstract and first two pages are verified. Abstract distinguishes unknown forcing from independently known forcing state; p. 256 explains why ordinary Takens cannot simply be applied to an augmented forced state. The full article/theorem statements were not accessible, so exact delay bounds and whether the theorem embeds response state or joint state remain **unknown** here. |
| Khemakhem et al. (2020): unconditional-prior non-identifiability and conditional-prior identifiability | **Supported, but a blanket ELBO/gauge or finite-sample impossibility claim is overstated.** The positive theorem has specific conditional exponential-family, auxiliary-variable variation, noise, and smoothness/rank assumptions; its equivalence class is explicit. The paper's ELBO consistency statement additionally assumes a rich variational family and infinite-data limit. |

## 1. Takens (1981)

**Citation.** Floris Takens, “Detecting strange attractors in turbulence,” in *Dynamical Systems and Turbulence, Warwick 1980*, Lecture Notes in Mathematics 898, pp. 366–381 (1981), Springer. DOI: [10.1007/BFb0091924](https://doi.org/10.1007/BFb0091924). Springer chapter record: <https://link.springer.com/chapter/10.1007/BFb0091924>. Crossref DOI record: <https://api.crossref.org/works/10.1007%2FBFb0091924>.

**Primary-text access.** Springer verifies the 1981 chapter citation (its archive page also displays 2006 as first-online digitization). The publisher preview is only a short preview. The theorem was checked in a publicly hosted scan of the original chapter at <https://www.crcv.ucf.edu/gauss/info/Takens.pdf>, Section 2, Theorem 1, printed p. 369.

**Theorem (precise paraphrase).** Let `M` be a compact manifold of dimension `m`. For a generic pair `(φ,y)`, where `φ:M→M` is a smooth diffeomorphism and `y:M→R` is a smooth scalar function, the map

`x ↦ (y(x), y(φ(x)), …, y(φ^(2m)(x))) ∈ R^(2m+1)`

is an embedding. Takens says “smooth” here means at least `C²`. Genericity is over the pair `(φ,y)`, not a guarantee for every fixed dynamic and arbitrary/partial measurement.

**What `d` means / what it does not mean.** If notation `d` is used for the theorem's dimension, it is `dim(M)`—the smooth state-manifold dimension. The original theorem does not substitute the box-counting dimension of a fractal attractor for `m`; that is a different line of results and is not attributed here to Takens. The theorem is an ideal smooth map/observation result, not a guarantee that a finite, noisy, filtered, normalized, or otherwise preprocessed series yields an embedding or a closed empirical model. Such processing may or may not preserve the hypotheses; the theorem alone does not decide that.

**Assessment.** “Takens guarantees closure from a finite/noisy/preprocessed series” is **overstated**. `2m+1` is a coordinate count under the stated manifold and generic-pair hypotheses, not a universal latent-dimension or empirical-closure guarantee.

## 2. Stark (1999)

**Citation.** J. Stark, “Delay Embeddings for Forced Systems. I. Deterministic Forcing,” *Journal of Nonlinear Science* 9(3), pp. 255–332 (1999). DOI: [10.1007/s003329900072](https://doi.org/10.1007/s003329900072). Publisher record and abstract: <https://link.springer.com/article/10.1007/s003329900072>. Crossref DOI record: <https://api.crossref.org/works/10.1007%2Fs003329900072>.

**Primary-text access limit.** Springer provides the publisher record/abstract and a two-page preview (printed pp. 255–256), not the full article. The preview states copyright and directs readers to institutional access for the complete paper. ProQuest likewise identifies its result as a short preview and says full text requires library/institution access. Targeted searches of UCL Discovery and MIMS EPrints did not locate an accessible copy of Part I (MIMS search results surfaced the separate Part II paper). Therefore the exact theorem statements, detailed genericity hypotheses, delay counts, and embedding target cannot be reported as verified here; this is an **abstract/preview-only** assessment, not a reconstruction of the unavailable proofs.

**What the available primary text does establish.** The abstract says Stark proves two forced-system versions: one for unknown forcing and one when the forcing-system state can be determined independently. The introduction models the response and driver as a skew product, e.g. `x_(t+τ)=f(x_t,y_t)`, `y_(t+τ)=g(y_t)`, and gives periodic forcing phase as an example. On p. 256 it explains why merely augmenting state to `(x,y)` and invoking ordinary Takens is insufficient: ordinary Takens genericity ranges over unrestricted nearby dynamics/observations, whereas nearby generic pairs need not preserve the forced-system structure or a measurement that depends only on the response.

**Assessment.** This supports the caution that a periodic phase can be included in a formal autonomous/skew-product state, but that augmentation alone does not establish observability or an embedding for a response-only/partial observation. Stark's abstract also means “the driver must always be known” is too strong: it explicitly announces an unknown-forcing version as well as a known-forcing-state version. Whether a particular version reconstructs the response state, the whole joint state, or both—and its exact hypotheses—remains **unknown from the accessible text**. The source does **not** support a blanket claim that every arbitrary forced system or partial observable embeds with `2d+1` delays for an unknown latent `d`; ordinary Takens cannot simply be transferred that way.

## 3. Khemakhem, Kingma, Monti & Hyvärinen (2020)

**Citation.** Ilyes Khemakhem, Diederik Kingma, Ricardo Monti, and Aapo Hyvärinen, “Variational Autoencoders and Nonlinear ICA: A Unifying Framework,” *Proceedings of the 23rd International Conference on Artificial Intelligence and Statistics*, Proceedings of Machine Learning Research 108, pp. 2207–2217 (2020). Publisher record, citation, and abstract: <https://proceedings.mlr.press/v108/khemakhem20a.html>. PMLR does not give a DOI in its citation record; use the stable PMLR URL rather than inventing one. Full author manuscript: arXiv:1907.04809v4 (21 Dec 2020), HTML <https://arxiv.org/html/1907.04809>.

**Full text checked.** The author manuscript's full text was read, including §§2.3, 3.1–3.3, 4.1–4.3 and the Corrigendum. The PMLR page is the publisher source for final venue/pages; the arXiv manuscript is the accessible source for theorem conditions and full text.

**Unidentifiability result.** Section 2.3 says deep latent-variable models with an unconditional latent prior are generally unidentifiable; it explains the construction by changing latent coordinates while compensating in the observation model, and gives rotations of a spherical Gaussian as an example. This is a model-class result, not a theorem that every learned ELBO has an arbitrary smooth “gauge,” nor a finite-sample impossibility statement for a specified data count.

**Positive result and exact equivalence.** The model in §3 is `p(x,z|u)=p_f(x|z)p_(T,λ)(z|u)`: an injective mixing function with independent additive observation noise, and a conditionally factorial prior whose individual latent coordinates have exponential-family densities with sufficient statistics `T_i` and natural parameters `λ_i(u)`. Theorem 1 (§4.1) assumes, among other stated regularity conditions, that the noise characteristic function's zero set has measure zero; the sufficient statistics are a.e. differentiable and satisfy the paper's linear-independence condition; and there are `n·k+1` distinct observed auxiliary-variable values `u_0,…,u_(nk)` for which the `nk×nk` matrix with columns `λ(u_j)-λ(u_0)` is invertible. The paper defines the resulting equivalence by

`T(f⁻¹(x)) = A · T̃(f̃⁻¹(x)) + c` for all `x`,

with invertible `A` and offset `c` (Definition 2; Theorem 1 establishes identifiability up to this `∼A` relation). This is not, in general, just a componentwise coordinate change. Theorems 2–3 (§4.2) give additional differentiability/non-monotonicity conditions under which the ambiguity can be reduced to block-permutation/pointwise transformations.

**ELBO scope.** Theorem 4 (§4.3) connects VAE estimation to that equivalence class only when the variational family contains the true posterior and the objective is jointly maximized; its consistency statement is in the infinite-data limit. Separately, `p_Y` is invariant under a latent-coordinate change only when the prior, any latent transition/dynamics, and emission are coherently transformed. This is a model-class change-of-variables statement, not a result proved by this paper; it neither guarantees a fixed diagonal-Gaussian variational family is closed under arbitrary diffeomorphisms nor attributes any SDE-coordinate correction to Khemakhem et al.

**Auxiliary-variable/perturbation scope.** The theorem requires an additionally observed `u` and full-rank variation of the conditional natural parameters at enough `u` values. The paper's examples include time index, class labels, and other observed variables; it does not state that `u` must be an intervention. It also does not establish a sample-count theorem such as “30/302 observations without perturbations make identification impossible.” Lack of the required conditional variation can block this positive theorem, but that is not the same as a universal finite-sample impossibility claim.

**Version caveat.** The PMLR abstract retains wording about discrete observations. The v4 author manuscript's Corrigendum says the published discrete-observation identifiability proof contained an error and withdraws that claim. Do not rely on the discrete-observation extension without a corrected primary result.

## Scope boundary

These source checks verify what the named theorems say and what they do not guarantee. They do not establish that any particular worm recording, stimulus, number of observed channels, or model family satisfies Takens, Stark, or iVAE assumptions.