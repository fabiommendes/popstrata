import signal
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

import popstrata

SHORT = {"burn_in": 300, "iterations": 300, "seed": 3}


@pytest.fixture(scope="module")
def genotypes():
    """Two populations of 15 individuals, with 4 alleles and missing data."""
    rng = np.random.default_rng(1)
    frequencies = rng.dirichlet(np.ones(4), size=(2, 60))
    data = np.array(
        [
            [rng.choice(4, size=2, p=p) for p in frequencies[population]]
            for population in np.repeat([0, 1], 15)
        ]
    )
    data[rng.random(data.shape) < 0.05] = -1
    return data


def same_source(ancestry):
    """Probability that alleles of two individuals have the same source."""
    return ancestry @ ancestry.T


def test_finds_the_populations(genotypes):
    result = popstrata.infer(genotypes, 2, **SHORT)
    same = same_source(result.ancestry)
    assert same[:15, :15].min() > 0.8
    assert same[:15, 15:].max() < 0.2
    assert result.ancestry.sum(axis=1) == pytest.approx(1)
    assert result.populations == ["population_1", "population_2"]
    assert result.intervals.shape == (30, 2, 2)
    low, high = np.moveaxis(result.intervals, 2, 0)
    assert (low <= high).all()
    assert result.frequencies.shape == (2, 60, 4)
    assert result.frequencies.sum(axis=2) == pytest.approx(1)
    assert result.ancestral.shape == (60, 4)
    assert result.ln_evidence < result.ln_likelihood < 0
    assert result.origins is None
    assert list(result.trace["iteration"][:2]) == [10, 20]
    assert {len(column) for column in result.trace.values()} == {60}
    assert set(result.parameters) == set(result.trace) - {"iteration", "ln_likelihood"}


def test_gives_the_same_results_as_the_program(genotypes, tmp_path):
    names = np.array([*"0123", "."])
    lines = ["individual," + ",".join(map(str, range(60)))]
    for i, row in enumerate(genotypes):
        lines.append(f"{i}," + ",".join("/".join(names[copies]) for copies in row))
    (tmp_path / "data.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "run.toml").write_text(
        "[data]\ngenotypes = 'data.csv'\n[model]\npopulations = 2\nancestry = 'single'\n"
        "[run]\nburn_in = 300\niterations = 300\nseed = 3\n"
    )
    command = [sys.executable, "-m", "popstrata", tmp_path / "run.toml", "--quiet"]
    subprocess.run(command, check=True)
    summary = tomllib.loads((tmp_path / "results/summary.toml").read_text())
    table = np.genfromtxt(tmp_path / "results/ancestry.csv", delimiter=",", skip_header=1)

    # The program numbers the alleles in the order that they appear.
    codes = np.full_like(genotypes, -1)
    for locus in range(60):
        seen = {}
        for cell in np.ndindex(30, 2):
            allele = genotypes[cell[0], locus, cell[1]]
            if allele >= 0:
                codes[cell[0], locus, cell[1]] = seen.setdefault(allele, len(seen))
    result = popstrata.infer(codes, 2, settings={"model": {"ancestry": "single"}}, **SHORT)
    assert result.intervals is None
    assert result.ln_likelihood == summary["ln_likelihood_mean"]
    assert result.ancestry == pytest.approx(table[:, 2:], abs=1e-5)


def test_threads_do_not_change_the_results(genotypes):
    one, three = (popstrata.infer(genotypes, 3, threads=n, **SHORT) for n in (1, 3))
    np.testing.assert_array_equal(one.ancestry, three.ancestry)
    np.testing.assert_array_equal(one.frequencies, three.frequencies)


def test_without_a_seed_the_result_says_which_one_it_used(genotypes):
    options = {"burn_in": 20, "iterations": 20}
    first = popstrata.infer(genotypes, 2, **options)
    again = popstrata.infer(genotypes, 2, seed=first.seed, **options)
    np.testing.assert_array_equal(first.ancestry, again.ancestry)


def test_frequencies_keep_the_codes_of_the_alleles(genotypes):
    data = np.where(genotypes < 0, genotypes, genotypes * 2 + 1)
    data[:, 7] = -1
    result = popstrata.infer(data, 2, settings={"model": {"frequencies": "independent"}}, **SHORT)
    assert result.frequencies.shape == (2, 60, 8)
    assert (result.frequencies[:, :, ::2] == 0).all()
    assert (result.frequencies[:, 7] == 0).all()
    assert result.ancestral is None


def test_finds_a_migrant(genotypes):
    groups = ["south"] + ["north"] * 14 + ["south"] * 14 + [None]
    settings = {"model": {"groups": "origin"}}
    result = popstrata.infer(genotypes, 2, groups=groups, settings=settings, **SHORT)
    assert result.populations == ["north", "south"]
    assert {origin.individual for origin in result.origins} == set(range(29))
    resident = {x.individual: x.probability for x in result.origins if x.migrant_from is None}
    assert resident.pop(0) < 0.01
    assert min(resident.values()) > 0.5
    assert result.ancestry[29, 1] > 0.8


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"populations": 0}, "model.populations"),
        ({"groups": ["a"]}, "one value for each individual"),
        ({"groups": [""] * 30}, "empty name"),
        ({"settings": {"model": {"K": 2}}}, "unknown field `K`"),
        ({"settings": {"model": {"groups": "hint"}}}, "need the groups"),
        ({"settings": {"data": {}}}, "cannot have files"),
        ({"genotypes": np.zeros((3, 4), int)}, "ploidy"),
        ({"genotypes": np.full((3, 4, 2), 255)}, "from 0 to 254"),
        ({"genotypes": np.full((3, 4, 2), -1)}, "all genotypes are missing"),
        ({"genotypes": np.zeros((0, 4, 2), int)}, "missing|no individuals"),
    ],
)
def test_rejects_invalid_arguments(genotypes, change, message):
    with pytest.raises(ValueError, match=message):
        popstrata.infer(**{"genotypes": genotypes, "populations": 2, **SHORT, **change})


def test_rejects_genotypes_that_are_not_integers():
    with pytest.raises(TypeError, match="integers"):
        popstrata.infer(np.zeros((3, 4, 2)), 2)


def test_shows_the_progress(genotypes):
    calls = []
    popstrata.infer(genotypes, 2, progress=lambda *args: calls.append(args), **SHORT)
    assert calls[-1] == (600, 600)


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_stops_before_the_end(genotypes, error):
    def progress(done, total):
        if error is KeyboardInterrupt:
            signal.raise_signal(signal.SIGINT)
        else:
            raise error

    with pytest.raises(error):
        popstrata.infer(genotypes, 2, iterations=10**9, progress=progress)


def test_the_program_shows_its_version_and_errors():
    command = [sys.executable, "-m", "popstrata"]
    shown = subprocess.run([*command, "--version"], capture_output=True, text=True)
    assert shown.stdout.split() == ["popstrata", popstrata.__version__]
    failed = subprocess.run([*command, Path("none.toml")], capture_output=True, text=True)
    assert failed.returncode == 1
    assert "cannot read the settings" in failed.stderr
