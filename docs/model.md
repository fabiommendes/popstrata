# Model and sampler

The models are those of three papers:

- Pritchard, Stephens and Donnelly (2000), *Inference of population structure
  using multilocus genotype data*, Genetics 155: 945-959.
- Falush, Stephens and Pritchard (2003), *Inference of population structure
  using multilocus genotype data: linked loci and correlated allele
  frequencies*, Genetics 164: 1567-1587. Only the correlated frequencies.
- Hubisz, Falush, Stephens and Pritchard (2009), *Inferring weak population
  structure with the assistance of sample group information*, Molecular Ecology
  Resources 9: 1322-1332.

popstrata is written from the papers. It has no code from STRUCTURE, the
program of the authors, which serves only as a reference in the validation.

## Likelihood

There are K populations in Hardy-Weinberg and linkage equilibrium. Each allele
copy comes from one population, and is a draw from the allele frequencies of
this population. Missing copies are ignored.

## Ancestry

- **Admixed.** The shares of each individual have a Dirichlet prior, with the
  same concentration for all populations. The concentration has a uniform prior.
- **Single.** All copies of an individual come from the same population. All
  populations have the same prior probability.

## Allele frequencies

- **Independent.** The frequencies of each locus and population have a
  symmetric Dirichlet prior.
- **Correlated.** An ancestral population has this prior. The frequencies `p` of
  a population with drift `F` follow `Dirichlet(a (1 - F) / F)`, where `a` are the
  ancestral frequencies. The drift has a gamma prior, truncated at 1.

The default prior of the drift is different from the one in STRUCTURE, which has
mean 0.01 and standard deviation 0.05. Such a gamma distribution has shape 0.04,
and puts about half of its mass below 1e-9. A population with this drift is equal
to the ancestral one, so the prior favors populations that do not differ. A chain
that moves well finds this state and hides weak structure. The default here has
mean and standard deviation 0.05, which is an exponential distribution.

## Groups

- **Origin** (Pritchard et al. 2000, equations 15 to 17). Each group is a
  population. A member comes only from there with probability `1 - m`, where `m`
  is the migration rate. Otherwise it has a single migrant ancestor, `t`
  generations ago. An ancestor in generation `t` has prior weight `2^t`, and a
  share of `2^-t` of the genome. The alleles of a genotype come from different
  parents, so at most one of them comes from the migrant, unless `t` is zero.
- **Hint** (Hubisz et al. 2009). The prior of the ancestry changes from group to
  group, around an overall value. The similarity says how much it changes. It is
  estimated, so groups that say nothing about the ancestry are ignored.
  - Admixed: the concentration of a group and population has a gamma prior with
    the overall concentration as mean, and variance equal to the mean divided by
    the similarity.
  - Single: the proportions of a group have a Dirichlet prior with the overall
    proportions times the similarity as shapes.

Individuals without a group follow the model without groups. In the hint model,
they follow the overall values.

## Sampler

It is a Gibbs sampler with Metropolis steps, as in the papers. One iteration
updates:

1. the parameters of the ancestry prior, given the sources of the allele copies;
2. the drift and the ancestral frequencies, given the sources;
3. the allele frequencies, given the prior and the sources;
4. the shares of each individual and the sources of its allele copies.

These points differ from the papers. They change how fast the chain moves, and
not the distribution that it samples:

- Steps 1 and 2 integrate the shares and the frequencies out. The papers update
  the parameters given the current shares and frequencies, which depend strongly
  on them.
- Positive parameters move in a logarithmic scale, so they reach values close to
  zero.
- The width of the proposals adapts during the burn-in and is fixed afterwards.

In the first half of the burn-in, the parameters of the priors keep their
starting values. The chain starts with random sources, without any structure. If
the priors adjust to this state, the chain can get stuck there.

In the single ancestry model, the likelihood of each individual also has a power
in this phase, the cube of the fraction of it that has passed. With the full
likelihood from the start, the chain often gets stuck with two populations
together and another one divided.

Every ten iterations, the admixed individuals also try to replace all their
shares by a draw from the prior. This lets them jump between populations when the
concentration is small.

## Number of populations

`ln_evidence` is the estimate of Pritchard et al. (2000, equation 12) of the log
probability of the data given K: the mean of the log likelihood minus half of its
variance. The authors call it an ad hoc guide. Compare it among several values
of K, with some runs for each one.

## Labels

The numbers of the populations mean nothing, and change with the seed. With
`groups = "origin"`, the populations have the names of the groups.

## Reproducibility

Each individual and each block of loci has its own random stream. The results
depend on the seed, and not on the number of threads.
