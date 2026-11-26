# Notebooks da revisão observacional

Os notebooks leem os artefatos imutáveis da execução A0–A6. Defina
`FIREGROWTH_REVIEW_ROOT` para outra execução antes de executar.

```bash
export FIREGROWTH_REVIEW_ROOT=/mnt/dados/publicacoes/matopiba-fire-events/reports/observational-review-v1/20261117T-a0-a7
jupyter nbconvert --execute --to notebook --inplace notebooks/observational_review/*.ipynb
```

Eles são exploratórios e não substituem o comando `firegrowth review`, que é a
fonte executável dos produtos e hashes.
