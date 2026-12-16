"""Bayesian inference of population structure and admixture."""

from __future__ import annotations

import json
import signal
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _popstrata
from ._popstrata import __version__

__all__ = ["Origin", "Result", "__version__", "infer"]

_MISSING = 255


class Origin(NamedTuple):
    """
    Probability that a member of a group has one migrant ancestor, or none.

    Attributes:
        individual: Position of the individual in the genotypes.
        migrant_from: Population of the migrant, or None for no migrant.
        generations_ago: 0 if the individual is the migrant, 1 for a parent and
            so on. None for no migrant.
        probability: Posterior probability.
    """

    individual: int
    migrant_from: str | None
    generations_ago: int | None
    probability: float


@dataclass(frozen=True)
class Result:
    """
    Results of a run. All values are means over the posterior distribution.

    Attributes:
        ancestry: An (individuals, populations) array with the share of the
            genome that comes from each population. With single ancestry, it is
            the probability that the individual comes from the population.
        intervals: An (individuals, populations, 2) array with the limits of the
            credible interval of each share. None with single ancestry.
        frequencies: A (populations, loci, alleles) array. The last axis has the
            codes of the genotypes. Codes that nobody has at a locus are zero.
        ancestral: A (loci, alleles) array with the frequencies of the ancestral
            population. None with independent frequencies.
        populations: Name of each population.
        parameters: Other parameters of the model.
        origins: The possible origins of each member of a group, if the groups
            are the origin of their members.
        trace: Parameters along the run, to check the convergence.
        ln_evidence: Rough estimate of the log probability of the data given the
            number of populations.
        ln_likelihood: Mean of the log likelihood.
        ln_likelihood_variance: Variance of the log likelihood.
        seed: The same seed and data give the same results.
    """

    ancestry: NDArray[np.float64]
    intervals: NDArray[np.float64] | None
    frequencies: NDArray[np.float64]
    ancestral: NDArray[np.float64] | None
    populations: list[str]
    parameters: dict[str, float]
    origins: list[Origin] | None
    trace: dict[str, NDArray[np.float64]]
    ln_evidence: float
    ln_likelihood: float
    ln_likelihood_variance: float
    seed: int


def infer(
    genotypes: ArrayLike,
    populations: int,
    *,
    groups: Sequence[str | None] | None = None,
    burn_in: int | None = None,
    iterations: int | None = None,
    seed: int | None = None,
    threads: int | None = None,
    settings: Mapping[str, Mapping[str, Any]] | None = None,
    progress: Callable[[int, int], object] | None = None,
) -> Result:
    """
    Infers the populations that the individuals come from.

    Args:
        genotypes: An (individuals, loci, ploidy) array of integers. Each allele
            is a code from 0 to 254, and a negative number is a missing allele.
        populations: Number of populations.
        groups: Sampling group of each individual, or None. Their role is
            ``settings["model"]["groups"]``.
        burn_in: Iterations that are discarded at the start.
        iterations: Iterations after the burn-in.
        seed: Without a seed, each run is different.
        threads: Number of threads. Zero uses all processors. It does not change
            the results.
        settings: Other settings, by section, with the names of the configuration
            file, e.g. ``{"model": {"ancestry": "single"}}``.
        progress: Function that receives the number of finished iterations and
            the total, about ten times per second.

    Raises:
        TypeError: if the genotypes are not integers.
        ValueError: if the genotypes, groups or settings are not valid.

    Example:
        >>> west, east = [[0, 0]] * 20, [[1, 1]] * 20
        >>> result = infer([west] * 5 + [east] * 5, 2, seed=1, burn_in=200, iterations=200)
        >>> result.ancestry.shape
        (10, 2)
    """
    codes = _to_codes(genotypes)
    if groups is not None:
        groups = list(groups)
        if len(groups) != len(codes):
            raise ValueError("groups must have one value for each individual")
        if "" in groups:
            raise ValueError("a group cannot have an empty name: use None for no group")

    config: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (settings or {}).items()}
    if "data" in config or "directory" in config.get("output", {}):
        raise ValueError("settings cannot have files: 'data' and 'output.directory'")
    # The sampler only checks if there are groups.
    config["data"] = {"genotypes": "", "groups": None if groups is None else ""}
    config.setdefault("model", {})["populations"] = populations
    options = {"burn_in": burn_in, "iterations": iterations, "seed": seed, "threads": threads}
    run = config.setdefault("run", {})
    run.update((name, value) for name, value in options.items() if value is not None)

    out = _popstrata.infer(codes.ravel(), codes.shape, groups, json.dumps(config), progress)

    individuals, loci, _ = codes.shape
    names: list[str] = out["populations"]
    intervals = out["intervals"].reshape(-1, len(names), 2)
    ancestral = out["ancestral"].reshape(loci, -1)
    origins = out["origins"]
    if origins is not None:
        origins = [
            Origin(i, None if source is None else names[source], generations, probability)
            for i, source, generations, probability in origins
        ]
    return Result(
        ancestry=out["ancestry"].reshape(individuals, len(names)),
        intervals=intervals if intervals.size else None,
        frequencies=np.moveaxis(out["frequencies"].reshape(loci, -1, len(names)), 2, 0),
        ancestral=ancestral if ancestral.size else None,
        populations=names,
        parameters=out["parameters"],
        origins=origins,
        trace=out["trace"],
        ln_evidence=out["ln_evidence"],
        ln_likelihood=out["ln_likelihood"],
        ln_likelihood_variance=out["ln_likelihood_variance"],
        seed=out["seed"],
    )


def _to_codes(genotypes: ArrayLike) -> NDArray[np.uint8]:
    data = np.asarray(genotypes)
    if data.ndim != 3:
        raise ValueError("genotypes must be an (individuals, loci, ploidy) array")
    if data.dtype.kind not in "iu":
        raise TypeError(f"genotypes must be integers, and not {data.dtype}")
    if data.size and data.max() >= _MISSING:
        raise ValueError("the code of an allele must be from 0 to 254")
    return np.where(data < 0, _MISSING, data).astype(np.uint8)


def _main() -> None:
    # Python would only see Ctrl+C at the end of the run.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    sys.exit(_popstrata.main(sys.argv))
