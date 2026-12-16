"""Compares popstrata with STRUCTURE 2.3.4 on simulated data.

Both programs run the same models, with the same priors, on the same data. The
script prints how far their posterior means are from each other, and from the
values of the simulation.

Usage:
    uv run --with numpy python validation/compare_with_structure.py \\
        path/to/structure target/release/popstrata
"""

from __future__ import annotations

import argparse
import itertools
import re
import subprocess
import tempfile
import time
import tomllib
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#
# Simulated data
#


@dataclass(frozen=True)
class Scenario:
    """One simulated data set and the settings of both programs."""

    name: str
    settings: Mapping[str, Mapping[str, object]]
    structure: Mapping[str, object]
    individuals: int = 150
    loci: int = 300
    concentration: float = 0.3
    drift: Sequence[float] = (0.05, 0.1, 0.2)
    grouped: bool = False
    migrants: int = 0
    missing: float = 0.02


@dataclass
class Result:
    """Posterior means of one run."""

    shares: np.ndarray
    ln_evidence: float
    ln_likelihood: float
    seconds: float
    parameters: dict[str, float] = field(default_factory=dict)
    low: np.ndarray | None = None
    high: np.ndarray | None = None


def simulate(scenario: Scenario, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """Returns the genotypes, the true shares and the group of each individual."""
    n, k = scenario.individuals, len(scenario.drift)
    groups = np.arange(n) * k // n
    if scenario.grouped:
        shapes = np.full((k, k), 0.1) + np.eye(k) * 2
        shares = np.array([rng.dirichlet(shapes[g]) for g in groups])
    elif scenario.concentration == 0:
        shares = np.eye(k)[rng.integers(k, size=n)]
    else:
        shares = rng.dirichlet([scenario.concentration] * k, size=n)
    if scenario.migrants:
        shares = np.eye(k)[groups]
        for position, i in enumerate(rng.choice(n, scenario.migrants, replace=False)):
            share = 0.5 ** (position % 3)
            shares[i] *= 1 - share
            shares[i, (groups[i] + 1) % k] = share
    ancestral = rng.uniform(0.05, 0.95, size=scenario.loci)
    sizes = (1 - np.array(scenario.drift)) / np.array(scenario.drift)
    frequencies = np.array([rng.beta(ancestral * s, (1 - ancestral) * s) for s in sizes])
    sources = np.array([rng.choice(k, size=(scenario.loci, 2), p=q) for q in shares])
    if scenario.migrants:
        # Only one parent descends from a migrant ancestor.
        for i in np.flatnonzero((shares > 0).sum(axis=1) == 2):
            other = (groups[i] + 1) % k
            descends = rng.random(scenario.loci) < 2 * shares[i, other]
            sources[i] = groups[i]
            sources[i, descends, rng.integers(2, size=scenario.loci)[descends]] = other
    chance = frequencies[sources, np.arange(scenario.loci)[None, :, None]]
    genotypes = (rng.random(chance.shape) < chance).astype(int)
    genotypes[rng.random(chance.shape) < scenario.missing] = -1
    return genotypes, shares, groups


#
# popstrata
#


def run_popstrata(
    program: Path,
    scenario: Scenario,
    data: tuple[np.ndarray, ...],
    seed: int,
    folder: Path,
    run: dict,
) -> Result:
    genotypes, _, groups = data
    folder.mkdir()
    n, loci, _ = genotypes.shape
    header = ["individual", *(f"L{i}" for i in range(loci))]
    symbol = {-1: ".", 0: "A", 1: "G"}
    rows = [
        [f"i{i}", *("/".join(symbol[a] for a in copies) for copies in genotypes[i])]
        for i in range(n)
    ]
    _write_table(folder / "genotypes.csv", [header, *rows])
    _write_table(
        folder / "groups.csv",
        [["individual", "group"], *([f"i{i}", f"g{g}"] for i, g in enumerate(groups))],
    )
    settings = {
        "data": {"genotypes": "genotypes.csv", "groups": "groups.csv"},
        **scenario.settings,
        "run": {**run, "seed": seed},
    }
    settings["model"] = {"populations": len(scenario.drift), **settings.get("model", {})}
    (folder / "run.toml").write_text(_to_toml(settings))
    start = time.perf_counter()
    subprocess.run([program, folder / "run.toml", "--quiet"], check=True)
    seconds = time.perf_counter() - start

    summary = tomllib.loads((folder / "results/summary.toml").read_text())
    lines = (folder / "results/ancestry.csv").read_text().splitlines()[1:]
    table = np.array([[float(x) for x in line.split(",")[2:]] for line in lines])
    k = len(scenario.drift)
    intervals = table[:, k:].reshape(n, -1, 2) if table.shape[1] > k else None
    return Result(
        shares=table[:, :k],
        ln_evidence=summary["ln_evidence"],
        ln_likelihood=summary["ln_likelihood_mean"],
        seconds=seconds,
        parameters=summary["parameters"],
        low=None if intervals is None else intervals[..., 0],
        high=None if intervals is None else intervals[..., 1],
    )


def _write_table(path: Path, rows: Sequence[Sequence[str]]) -> None:
    path.write_text("".join(",".join(row) + "\n" for row in rows))


def _to_toml(settings: Mapping[str, Mapping[str, object]]) -> str:
    def value(x: object) -> str:
        return str(x).lower() if isinstance(x, bool) else repr(x)

    sections = (
        f"[{name}]\n" + "".join(f"{key} = {value(x)}\n" for key, x in section.items())
        for name, section in settings.items()
    )
    return "\n".join(sections)


#
# STRUCTURE
#


def run_structure(
    program: Path,
    scenario: Scenario,
    data: tuple[np.ndarray, ...],
    seed: int,
    folder: Path,
    run: dict,
) -> Result:
    genotypes, _, groups = data
    folder.mkdir()
    n, loci, _ = genotypes.shape
    k = len(scenario.drift)
    rows = [
        f"i{i} {groups[i] + 1} 1 " + " ".join(str(a) if a >= 0 else "-9" for a in genotypes[i].flat)
        for i in range(n)
    ]
    (folder / "data").write_text("\n".join(rows) + "\n")
    main = {
        "MAXPOPS": k, "BURNIN": run["burn_in"], "NUMREPS": run["iterations"],
        "INFILE": "data", "OUTFILE": "out", "NUMINDS": n, "NUMLOCI": loci, "PLOIDY": 2,
        "MISSING": -9, "ONEROWPERIND": 1, "LABEL": 1, "POPDATA": 1, "POPFLAG": 1, "LOCDATA": 0,
        "PHENOTYPE": 0, "EXTRACOLS": 0, "MARKERNAMES": 0, "RECESSIVEALLELES": 0,
        "MAPDISTANCES": 0,
    }  # fmt: skip
    extra = {
        "NOADMIX": 0, "LINKAGE": 0, "USEPOPINFO": 0, "LOCPRIOR": 0, "FREQSCORR": 1, "ONEFST": 0,
        "INFERALPHA": 1, "POPALPHAS": 0, "ALPHA": 1.0, "INFERLAMBDA": 0, "LAMBDA": 1.0,
        "FPRIORMEAN": 0.05, "FPRIORSD": 0.05, "UNIFPRIORALPHA": 1, "ALPHAMAX": 10.0,
        "GENSBACK": 2, "MIGRPRIOR": 0.05, "LOCISPOP": 1, "LOCPRIORINIT": 1.0, "MAXLOCPRIOR": 20.0,
        "ANCESTDIST": 1, "NUMBOXES": 1000, "ANCESTPINT": 0.9, "COMPUTEPROB": 1,
        "ALPHAPROPSD": 0.025, "RANDOMIZE": 0, "METROFREQ": 10, "UPDATEFREQ": 10000,
        **scenario.structure,
    }  # fmt: skip
    for name, values in (("mainparams", main), ("extraparams", extra)):
        (folder / name).write_text("".join(f"#define {k} {v}\n" for k, v in values.items()))
    start = time.perf_counter()
    subprocess.run(
        [program, "-D", str(seed), "-o", "out"], cwd=folder, check=True, capture_output=True
    )
    seconds = time.perf_counter() - start
    return _read_structure((folder / "out_f").read_text(), k, groups, seconds)


def _read_structure(text: str, k: int, groups: np.ndarray, seconds: float) -> Result:
    def find(label: str) -> float:
        match = re.search(re.escape(label) + r"\s*=\s*(-?[\d.]+)", text)
        return float(match[1]) if match else float("nan")

    body = text.split("Inferred ancestry of individuals")[1].split("Estimated Allele")[0]
    shares, intervals = [], []
    for line in body.splitlines():
        if not re.match(r"\s*\d+\s+i\d+\s", line):
            continue
        values = line.split(":", 1)[1]
        if "|" in values:
            home = groups[len(shares)]
            first, *others = values.split("|")
            row = np.zeros(k)
            row[home] = float(first.split()[0])
            for other in others:
                match = re.match(r"\s*Pop (\d+):(.*)", other)
                if match:
                    chances = [float(x) for x in match[2].split()[:3]]
                    for generation, chance in enumerate(chances):
                        row[int(match[1]) - 1] += chance * 0.5**generation
                        row[home] += chance * (1 - 0.5**generation)
            shares.append(row)
            continue
        shares.append([float(x) for x in values.split("(")[0].split()[:k]])
        limits = re.findall(r"\(([\d.]+),([\d.]+)\)", values)
        intervals.append([[float(a), float(b)] for a, b in limits])
    parameters = {
        "concentration": find("Mean value of alpha"),
        "similarity": find("Mean value of r"),
    }
    parameters |= {
        f"drift.population_{i + 1}": find(f"Mean value of Fst_{i + 1}") for i in range(k)
    }
    limits = np.array(intervals) if intervals and intervals[0] else None
    return Result(
        shares=np.array(shares),
        ln_evidence=find("Estimated Ln Prob of Data"),
        ln_likelihood=find("Mean value of ln likelihood"),
        seconds=seconds,
        parameters=parameters,
        low=None if limits is None else limits[..., 0],
        high=None if limits is None else limits[..., 1],
    )


#
# Comparison
#

SINGLE = {"ancestry": "single"}
INDEPENDENT = {"frequencies": "independent"}
WEAK = {"drift": (0.02, 0.03, 0.04), "loci": 100, "grouped": True}

SCENARIOS = [
    Scenario("admixed, correlated", {}, {}),
    Scenario("admixed, independent", {"model": INDEPENDENT}, {"FREQSCORR": 0}),
    Scenario("single, correlated", {"model": SINGLE}, {"NOADMIX": 1}, concentration=0, loci=100),
    Scenario(
        "single, independent",
        {"model": SINGLE | INDEPENDENT},
        {"NOADMIX": 1, "FREQSCORR": 0},
        concentration=0,
        loci=100,
    ),
    Scenario("origin", {"model": {"groups": "origin"}}, {"USEPOPINFO": 1}, migrants=12, loci=100),
    Scenario(
        "origin, no missing data",
        {"model": {"groups": "origin"}},
        {"USEPOPINFO": 1},
        migrants=12,
        loci=100,
        missing=0,
    ),
    Scenario("admixed, hint", {"model": {"groups": "hint"}}, {"LOCPRIOR": 1}, **WEAK),
    Scenario("admixed, same data, no hint", {}, {}, **WEAK),
    Scenario(
        "single, hint",
        {"model": SINGLE | {"groups": "hint"}},
        {"LOCPRIOR": 1, "NOADMIX": 1},
        **WEAK,
    ),
]


def align(shares: np.ndarray, reference: np.ndarray) -> list[int]:
    """Finds the order of the populations that is closest to the reference."""
    orders = itertools.permutations(range(shares.shape[1]))
    return min(map(list, orders), key=lambda order: np.abs(shares[:, order] - reference).sum())


def rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def describe(program: str, result: Result, truth: np.ndarray, base: Result) -> str:
    order = align(result.shares, truth)
    base_order = align(base.shares, truth)
    shares = result.shares[:, order]
    cells = [
        f"  {program:<12}",
        f"error {rms(shares, truth):.4f}",
        f"distance {rms(shares, base.shares[:, base_order]):.4f}",
        f"lnL {result.ln_likelihood:.1f}",
        f"lnP(X|K) {result.ln_evidence:.1f}",
    ]
    for name in ("concentration", "similarity"):
        value = result.parameters.get(name)
        if value is None and name == "concentration":
            overall = [
                v for k, v in result.parameters.items() if re.fullmatch(r"concentration\.[^.]+", k)
            ]
            value = float(np.mean(overall)) if overall else None
        if value is not None and not np.isnan(value):
            cells.append(f"{name} {value:.3f}")
    drift = [v for k, v in result.parameters.items() if k.startswith("drift.")]
    if drift and not np.isnan(drift[0]):
        cells.append("drift " + " ".join(f"{drift[i]:.3f}" for i in order))
    if result.low is not None and base.low is not None and base.low.max() > 0:
        low, high = (
            rms(result.low[:, order], base.low[:, base_order]),
            rms(result.high[:, order], base.high[:, base_order]),
        )
        cells.append(f"interval distance {low:.4f} {high:.4f}")
    return ", ".join(cells) + f", {result.seconds:.1f} s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("structure", type=Path)
    parser.add_argument("popstrata", type=Path)
    parser.add_argument("--burn-in", type=int, default=5_000)
    parser.add_argument("--iterations", type=int, default=20_000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--only", default="", help="run the scenarios that contain this text")
    parser.add_argument("--threads", type=int, default=1, help="threads of popstrata")
    options = parser.parse_args()
    run = {"burn_in": options.burn_in, "iterations": options.iterations, "threads": options.threads}
    programs = {
        "structure": (run_structure, options.structure.resolve()),
        "popstrata": (run_popstrata, options.popstrata.resolve()),
    }
    for scenario in SCENARIOS:
        if options.only not in scenario.name:
            continue
        data = simulate(scenario, np.random.default_rng(42))
        print(f"{scenario.name}: {scenario.individuals} individuals, {scenario.loci} loci")
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(6) as executor:
            futures = {
                (name, seed): executor.submit(
                    function, program, scenario, data, seed, Path(folder, f"{name}-{seed}"), run
                )
                for name, (function, program) in programs.items()
                for seed in range(1, options.runs + 1)
            }
            base = futures["structure", 1].result()
            for (name, _), future in futures.items():
                print(describe(name, future.result(), data[1], base), flush=True)


if __name__ == "__main__":
    main()
