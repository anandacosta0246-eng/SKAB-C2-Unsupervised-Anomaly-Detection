# Mapa público de partição — SKAB V2 (B_V2)

[experiment_split.csv](experiment_split.csv) — mapa mínimo extraído dos dois manifestos congelados, verificados pelos SHA-256 originais. Não contém medições, rótulos, timestamps, índices de observação ou contagens por experimento.

- `development`: 27 experimentos. Cada experimento tem um `validation_fold` (1, 2 ou 3); nos outros dois folds, participa do conjunto de ajuste. São 18 experimentos de ajuste e 9 de validação em cada fold.
- `test`: 7 experimentos, fora de todos os folds. O campo `validation_fold` fica vazio.
- O ajuste C2 utiliza somente as observações/janelas normais elegíveis, e não todas as observações de desenvolvimento.
- Mapa derivado, não substitui os manifestos completos, o lock ou a distribuição original. Não é um novo sorteio. Os sete experimentos de teste já foram avaliados na V1.

[Protocolo completo documentado e procedimento de auditoria](../../protocol/v2/README.md).
