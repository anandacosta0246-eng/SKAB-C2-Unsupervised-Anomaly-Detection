# Auditoria da distribuição

Verificações realizadas sobre a versão organizada: seis notebooks válidos (58 células de código compiladas, sem saídas anteriores), 14 scripts históricos compilados e preservados, 356 produtos exportados com SHA-256 conferidos e seleção sem duplicatas de caminho. A busca textual por referências fora do escopo e padrões comuns de credenciais não encontrou ocorrências; isso não substitui uma revisão de publicação.

## Resultado da auditoria executada

```text
Exported products: 356 hashes verified
Historical scripts: 14 hashes verified
1_20_E: 10 configurations, 76610 predictions; max metric difference 1.78e-15
1_29_B: 10 configurations, 79350 predictions; max metric difference 7.11e-15
1_30_B: 5 configurations, 119005 predictions; max metric difference 1.42e-14
APPROVED: 25 configurations, 274965 predictions. No model training.
Scope: exported pointwise metrics and integrity. ADD/NAB and full pipeline execution are not independently reproduced.
```

Ambiente da auditoria local: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0. As versões do Colab original estão em `environment_observed.json`.

## Auditoria complementar 1.31.D — V3

O pacote original foi disponibilizado para conferência, sem inclusão nesta distribuição. O SHA-256 do ZIP coincide com o arquivo de verificação recebido. O `verify_package.py` original aprovou 71 entradas do manifesto, os locks do particionamento e das métricas. Os 35 CSVs brutos coincidiram com seus hashes e tamanhos registrados. Os nove produtos do pacote de entrada registrados no congelamento B e os sete hashes dos arquivos brutos do teste B também coincidiram.

O script `tools/audit_official.py` executou o avaliador original congelado e conferiu, em todas as configurações, os identificadores, rótulos, changepoints, horários, cobertura, métricas binárias e métricas temporais. Foram usadas transições observadas (`abs(diff(y_pred, prepend=0))`) e a janela temporal oficial de 60 segundos à direita. O resultado está em `auditoria_oficial_1_31_D.csv`.

| Avaliação | Configurações | Previsões | ADD/NAB |
|---|---:|---:|---|
| Validação B | 10 | 76.610 | 10/10 |
| Teste B | 10 | 79.350 | 10/10 |
| Teste A | 5 | 119.005 | 5/5 |
| Total | 25 | 274.965 | 25/25 |

Todas as métricas temporais coincidiram com os valores exportados (tolerância absoluta de 1e-6 s no ADD e 1e-9 nas demais métricas). Nenhum score, previsão ou resultado histórico foi alterado. As dependências locais observadas estão em `requirements-audit.txt`.

O escopo desta auditoria é a verificação dos resultados exportados e das métricas das três avaliações principais, sem reexecução integral dos modelos e treinamentos. As limitações metodológicas estão descritas em [Limitações e escopo](LIMITACOES.md).
