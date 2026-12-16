# AGENTS.md

Orientações para agentes de IA (e para pessoas) que trabalham neste repositório.

## Idioma

Nível 2 (aplicativo público), conforme
`~/git/tools/tooling-root/dev/adr/0002-idioma-dos-repositorios.md`: este arquivo
e tudo em `dev/` em português; código, comentários, mensagens, `README.md`,
`docs/` e commits em inglês.

## O que é

`popstrata` infere estrutura populacional e mistura a partir de genótipos. É uma
implementação dos modelos do programa STRUCTURE **a partir dos artigos**.

## Regras

1. Não copie código, formato de arquivo nem nomes do STRUCTURE. O programa não
   tem licença clara. Ele só serve de referência na validação.
2. Os nomes seguem a tabela "Names in the papers" de
   `docs/structure-mapping.md`. Uma configuração nova entra nesse arquivo e em
   `docs/configuration.md`.
3. Todo modelo novo entra em `tests/posterior.rs`, que compara o amostrador com
   a posterior exata em dados pequenos. A referência desse teste não usa nenhum
   código do amostrador.
4. O resultado depende só da semente, e não do número de threads. Cada unidade
   de trabalho paralelo cria a própria sequência com `random::stream`.
5. O vetor vem da autovetorização dos laços de `src/batch.rs`, sem `unsafe` e sem
   instruções próprias de um processador. Não use FMA: o resultado mudaria de um
   processador para outro.
6. Fora do escopo por enquanto: modelo de ligação e alelos recessivos.

## Comandos

```sh
scripts/check.sh    # formatação, clippy e testes (Rust e Python): define "pronto"
uv run pytest       # só os testes do Python; recompila o módulo se preciso
cargo build --release
uv run --no-project --with numpy python validation/compare_with_structure.py \
    CAMINHO/structure target/release/popstrata
```

O sandbox do Claude Code não roda o `sccache`: use `RUSTC_WRAPPER= cargo ...`.

## Publicação

Atualize a versão em `Cargo.toml` e envie a tag `vX.Y.Z`. O
`.github/workflows/release.yml` gera os wheels com `maturin` e publica no PyPI.
Para testar só os wheels, rode o workflow manualmente.

## Estrutura

O repositório tem dois pacotes Cargo: o principal, com a biblioteca e o programa,
e `python/`, com o módulo em PyO3. O segundo só converte dados: a lógica fica no
primeiro, onde `unsafe` é proibido.

```
src/config.rs        configuração em TOML e validação
src/genotypes.rs     matriz de genótipos; leitura de .bed, .csv e .tsv
src/groups.rs        grupos dos indivíduos
src/chain.rs         cadeia de Markov: uma iteração e a atualização dos indivíduos
src/likelihood.rs    frequências dos alelos de um indivíduo, em lotes
src/batch.rs         laços vetorizados: logaritmos, produtos e números aleatórios
src/ancestry.rs      priors da ancestralidade (concentração, proporções, similaridade)
src/frequencies.rs   frequências alélicas, população ancestral e deriva
src/report.rs        resumos das amostras e arquivos de saída
src/random.rs        sequências aleatórias, sorteios e passos de Metropolis
src/special.rs       funções especiais
src/run.rs           laço de uma execução completa, usado pelo programa e pelo Python
src/cli.rs           linha de comando
python/src/lib.rs    módulo compilado do Python
python/popstrata/    API pública do Python (`infer`) e o comando `popstrata` do wheel
python/tests/        testes do pacote Python
```
