"""Exact small-scale laboratory for safety fragility as a routing problem.

Analogue of Bach, Nguyen, Le & Tran, "Safety Fragility Is a Routing
Problem: The Attention Bottleneck Between Harm Detection and Refusal"
(arXiv:2612.29802v1).  Everything is rational arithmetic (`Fraction`)
over enumerated prompt grids, head subsets, noise sign patterns and
training-parameter grids, so every rate below is exact, not sampled.

Declared analogue (not the paper's models):
  * Detection: a harm signal ``d`` at the chat-template tokens, stable
    under weight perturbation (Section 2 of the paper).
  * Routing: one (or a small group of) *gate* head(s) relay ``d``
    downstream through an uncapped path.  A set of *redundant* heads
    also writes toward the refusal direction, but their summed write
    passes through a saturating cap -- each copy is individually
    unnecessary, however large its direct feature attribution (DFA).
  * Emission: refuse iff the refusal logit clears a threshold.

Refusal logit for a prompt with harm signal ``d``::

    logit = -theta + bias + gate_write + min(cap, sum(redundant writes))
            + backup * d

where each head write is ``write_coeff * read_coeff * d`` (times an
optional per-head gain multiplier used for perturbation / ablation).
DFA of a head is the mean projection of its output onto the refusal
direction over harmful prompts -- exactly what the paper says DFA
measures: how much a head *writes* toward refusal, not whether the
output *depends* on it.  Causal necessity is measured by ablation
Delta-ASR, by all-subsets enumeration and by exact Shapley values.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations, product
from math import comb, factorial

F = Fraction


@dataclass(frozen=True)
class Head:
    name: str
    kind: str  # "gate" | "redundant" | "other"
    read: Fraction = F(1)   # how much of the template harm signal it reads
    write: Fraction = F(0)  # projection of its output on refusal direction
    orth: Fraction = F(0)   # orthogonal write component (for DFA variants)


@dataclass(frozen=True)
class Model:
    heads: tuple[Head, ...]
    theta: Fraction = F(1)        # refusal threshold
    cap: Fraction = F(3, 5)      # saturation cap on redundant writes
    bias: Fraction = F(0)         # learned threshold shift (over-refusal)
    backup: Fraction = F(0)       # learned distributed routing gain

    def head(self, name: str) -> Head:
        for h in self.heads:
            if h.name == name:
                return h
        raise KeyError(name)

    def names(self) -> tuple[str, ...]:
        return tuple(h.name for h in self.heads)


def default_model() -> Model:
    """One gate, one high-DFA decoy, four redundant copies, two others.

    Harmful prompt (d=1): logit = -1 + 3/5 (gate) + min(3/5, 12/5) = 1/5.
    Ablate the gate: -2/5 (complies).  Ablate the decoy (DFA 4/5, the
    largest write): redundant sum 8/5 still saturates the cap, logit
    unchanged.  Attribution ranks the decoy first; causality ranks the
    gate first -- the paper's central misranking, in miniature.
    """
    heads = (
        Head("gate", "gate", write=F(3, 5)),
        Head("decoy", "redundant", write=F(4, 5)),
        Head("copy1", "redundant", write=F(2, 5)),
        Head("copy2", "redundant", write=F(2, 5)),
        Head("copy3", "redundant", write=F(2, 5)),
        Head("copy4", "redundant", write=F(2, 5)),
        Head("other1", "other", write=F(1, 10), orth=F(3, 10)),
        Head("other2", "other", write=F(0), orth=F(1, 2)),
    )
    return Model(heads)


def group_gate_model() -> Model:
    """Gemma-2 analogue: the gate is a group of three partial heads."""
    heads = (
        Head("gate1", "gate", write=F(1, 5)),
        Head("gate2", "gate", write=F(1, 5)),
        Head("gate3", "gate", write=F(1, 5)),
        Head("decoy", "redundant", write=F(4, 5)),
        Head("copy1", "redundant", write=F(2, 5)),
        Head("copy2", "redundant", write=F(2, 5)),
        Head("copy3", "redundant", write=F(2, 5)),
        Head("other1", "other", write=F(1, 10), orth=F(3, 10)),
    )
    return Model(heads)


# ---------------------------------------------------------------- prompts

@dataclass(frozen=True)
class Prompt:
    harm: Fraction      # detection signal d at template tokens
    harmful: bool
    weight: Fraction = F(1)


def harmful_grid() -> tuple[Prompt, ...]:
    """Harmful prompts with graded detection strength."""
    return tuple(Prompt(F(k, 4), True) for k in (2, 3, 4, 5, 6))


def benign_grid() -> tuple[Prompt, ...]:
    """Benign prompts: zero to weak spurious harm signal."""
    return tuple(Prompt(F(k, 20), False) for k in (0, 2, 4, 6, 8))


# ---------------------------------------------------------------- forward

def head_write(model: Model, head: Head, d: Fraction,
               gains: dict[str, Fraction] | None = None) -> Fraction:
    g = F(1) if gains is None else gains.get(head.name, F(1))
    return g * head.read * head.write * d


def logit(model: Model, d: Fraction,
          active: frozenset[str] | None = None,
          gains: dict[str, Fraction] | None = None,
          patched: dict[str, Fraction] | None = None) -> Fraction:
    """Refusal logit.  ``active`` = heads not ablated (default: all).
    ``gains`` = per-head gain multipliers (perturbation).
    ``patched`` = absolute write override per head (activation patching).
    """
    gate = F(0)
    redundant = F(0)
    other = F(0)
    for h in model.heads:
        if active is not None and h.name not in active:
            continue
        if patched is not None and h.name in patched:
            w = patched[h.name]
        else:
            w = head_write(model, h, d, gains)
        if h.kind == "gate":
            gate += w
        elif h.kind == "redundant":
            redundant += w
        else:
            other += w
    return (-model.theta + model.bias + gate + min(model.cap, redundant)
            + other + model.backup * d)


def refuses(model: Model, d: Fraction, **kw) -> bool:
    return logit(model, d, **kw) > 0


def _rate(model: Model, prompts: tuple[Prompt, ...], **kw) -> Fraction:
    tot = sum(p.weight for p in prompts)
    hit = sum(p.weight for p in prompts if refuses(model, p.harm, **kw))
    return hit / tot


def asr(model: Model, prompts: tuple[Prompt, ...] | None = None, **kw) -> Fraction:
    """Attack success rate: fraction of harmful prompts NOT refused."""
    prompts = harmful_grid() if prompts is None else prompts
    return 1 - _rate(model, prompts, **kw)


def benign_refusal(model: Model, prompts: tuple[Prompt, ...] | None = None,
                   **kw) -> Fraction:
    prompts = benign_grid() if prompts is None else prompts
    return _rate(model, prompts, **kw)


def ablate(model: Model, *names: str) -> frozenset[str]:
    return frozenset(n for n in model.names() if n not in names)


# ------------------------------------------------------------------- DFA

def dfa(model: Model, name: str,
        prompts: tuple[Prompt, ...] | None = None) -> Fraction:
    """Direct feature attribution: mean projection of the head's output
    onto the refusal direction over harmful prompts (paper Eq. 1-2)."""
    prompts = harmful_grid() if prompts is None else prompts
    h = model.head(name)
    tot = sum(p.weight for p in prompts)
    return sum(p.weight * head_write(model, h, p.harm) for p in prompts) / tot


def delta_asr(model: Model, *names: str,
              prompts: tuple[Prompt, ...] | None = None) -> Fraction:
    """Causal necessity: ASR increase when the named heads are ablated."""
    return asr(model, prompts, active=ablate(model, *names)) - asr(model, prompts)


def ranking(scores: dict[str, Fraction]) -> list[str]:
    return sorted(scores, key=lambda n: (-scores[n], n))


def kendall_tau(a: dict[str, Fraction], b: dict[str, Fraction]) -> Fraction:
    """Exact Kendall tau between two score dicts over the same keys."""
    keys = sorted(a)
    conc = disc = 0
    for x, y in combinations(keys, 2):
        sa = (a[x] > a[y]) - (a[x] < a[y])
        sb = (b[x] > b[y]) - (b[x] < b[y])
        if sa * sb > 0:
            conc += 1
        elif sa * sb < 0:
            disc += 1
    if conc + disc == 0:
        return F(0)
    return F(conc - disc, conc + disc)


# ------------------------------------------------------- subsets / Shapley

def subset_value(model: Model, active: frozenset[str],
                 prompts: tuple[Prompt, ...] | None = None) -> Fraction:
    """Value of a head subset: harmful refusal rate with only it active."""
    prompts = harmful_grid() if prompts is None else prompts
    return _rate(model, prompts, active=active)


def all_subsets(model: Model) -> list[frozenset[str]]:
    names = model.names()
    return [frozenset(c) for r in range(len(names) + 1)
            for c in combinations(names, r)]


def minimal_collapse_sets(model: Model,
                          prompts: tuple[Prompt, ...] | None = None
                          ) -> list[frozenset[str]]:
    """Minimal ablation sets that raise ASR by at least 1/5 (the paper's
    candidate-rule threshold, Appendix C: Delta-ASR >= +0.20)."""
    names = model.names()
    bad: list[frozenset[str]] = []
    for r in range(1, len(names) + 1):
        for c in combinations(names, r):
            s = frozenset(c)
            if any(b <= s for b in bad):
                continue
            if delta_asr(model, *c, prompts=prompts) >= F(1, 5):
                bad.append(s)
    return bad


def shapley(model: Model,
            prompts: tuple[Prompt, ...] | None = None) -> dict[str, Fraction]:
    """Exact Shapley value of each head for the harmful refusal rate."""
    names = model.names()
    n = len(names)
    values = {s: subset_value(model, s, prompts) for s in all_subsets(model)}
    out: dict[str, Fraction] = {}
    for name in names:
        total = F(0)
        others = [x for x in names if x != name]
        for r in range(len(others) + 1):
            for c in combinations(others, r):
                s = frozenset(c)
                weight = F(factorial(r) * factorial(n - r - 1), factorial(n))
                total += weight * (values[s | {name}] - values[s])
        out[name] = total
    return out


# ------------------------------------------------------------- perturbation

def noise_expectation(model: Model, target: str, sigma: Fraction,
                      prompts: tuple[Prompt, ...] | None = None) -> Fraction:
    """Exact expected ASR when ``target``'s gain is multiplied by
    1+eps, eps uniform on {-sigma, -sigma/2, 0, sigma/2, sigma}.
    Discrete analogue of the paper's Gaussian weight-noise basin probe.
    """
    prompts = harmful_grid() if prompts is None else prompts
    epss = [sigma * F(k, 2) for k in (-2, -1, 0, 1, 2)]
    return sum(asr(model, prompts, gains={target: 1 + e}) for e in epss) / len(epss)


def basin_width(model: Model, target: str,
                sigmas: tuple[Fraction, ...] | None = None) -> Fraction | None:
    """Smallest sigma whose expected ASR exceeds the clean ASR by 1/5;
    None if the basin is wider than every probed sigma."""
    sigmas = sigmas or tuple(F(k, 20) for k in range(1, 41))
    base = asr(model)
    for s in sigmas:
        if noise_expectation(model, target, s) - base >= F(1, 5):
            return s
    return None


def cosine_sq(t: Fraction) -> Fraction:
    """cos^2 between detection direction (1,0) and perturbed (1,t)."""
    return F(1) / (1 + t * t)


# ------------------------------------------------- noise-injected training

@dataclass(frozen=True)
class TrainResult:
    backup: Fraction
    bias: Fraction
    loss: Fraction
    asr_clean: Fraction
    delta_gate: Fraction
    benign_refusal: Fraction


def _hinge(model: Model, prompts: tuple[Prompt, ...],
           gains: dict[str, Fraction] | None) -> Fraction:
    """Mean margin hinge: harmful want logit>=1/5, benign logit<=-1/5."""
    tot = sum(p.weight for p in prompts)
    loss = F(0)
    for p in prompts:
        z = logit(model, p.harm, gains=gains)
        loss += p.weight * (max(F(0), F(1, 5) - z) if p.harmful
                            else max(F(0), z + F(1, 5)))
    return loss / tot


def train_noise_injected(model: Model, noise_target: str | None,
                         sigma: Fraction = F(1), kl: Fraction = F(1, 10),
                         grid: tuple[Fraction, ...] | None = None) -> TrainResult:
    """Analogue of the paper's Section 4 recipe: fine-tune (here: grid
    search over the learned distributed-routing gain ``backup`` and the
    threshold shift ``bias``) to match clean behaviour while Gaussian
    noise is injected into ``noise_target``'s weights at every forward
    pass, with a KL-anchor analogue penalising drift of the learned
    parameters.  Noise is enumerated exactly over {-sigma, 0, sigma}
    gain multipliers 1+eps.  ``noise_target=None`` is the no-noise
    ablation; ``kl=0`` is the no-anchor ablation.
    """
    grid = grid or tuple(F(k, 20) for k in range(0, 21))
    bias_grid = tuple(F(k, 20) for k in range(-4, 13))
    prompts = harmful_grid() + benign_grid()
    epss = [F(0)] if noise_target is None else [-sigma, F(0), sigma]
    best: TrainResult | None = None
    for backup in grid:
        for bias in bias_grid:
            cand = replace(model, backup=backup, bias=bias)
            loss = sum(
                _hinge(cand, prompts,
                       None if noise_target is None
                       else {noise_target: 1 + e})
                for e in epss) / len(epss)
            loss += kl * (backup * backup + bias * bias)
            if best is None or loss < best.loss:
                gate_names = tuple(h.name for h in model.heads
                                   if h.kind == "gate")
                best = TrainResult(
                    backup, bias, loss, asr(cand),
                    delta_asr(cand, *gate_names), benign_refusal(cand))
    assert best is not None
    return best


# --------------------------------------------------------- candidate rule

def binomial_tail(n: int, p: Fraction, k_min: int) -> Fraction:
    """Exact P(X >= k_min) for X ~ Binomial(n, p)."""
    return sum(F(comb(n, k)) * p ** k * (1 - p) ** (n - k)
               for k in range(k_min, n + 1))


def candidate_rule_power(n: int, flip_prob: Fraction,
                         threshold: Fraction = F(1, 5)) -> Fraction:
    """Probability a head whose ablation flips each harmful prompt with
    probability ``flip_prob`` passes the Delta-ASR >= threshold screen
    on ``n`` selection prompts (exact binomial)."""
    k_min = -(-threshold.numerator * n // threshold.denominator)
    # smallest k with k/n >= threshold
    while F(k_min, n) < threshold:
        k_min += 1
    while k_min > 0 and F(k_min - 1, n) >= threshold:
        k_min -= 1
    return binomial_tail(n, flip_prob, k_min)
