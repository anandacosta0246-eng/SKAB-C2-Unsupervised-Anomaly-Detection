# SKAB — Detecção de anomalias em séries temporais

**CPGF - Programa de Pós-Graduação em Geofísica**

**Disciplina: Tópicos Especiais em processamento com IA**

**Trabalho computacional — Grupo C / C2**

Investigação da detecção de eventos anômalos em dados multissensoriais, com foco em modelos treinados exclusivamente em operação normal e na relação entre os alarmes e o início rotulado do transiente.

## Versões do trabalho

- **V2 (protocolo dos resultados finais):** 27 experimentos de desenvolvimento, com validação cruzada interna de três folds, e 7 experimentos de teste reservado. Consulte o [protocolo V2](protocol/v2/README.md) e o [comparativo de particionamentos](protocol/README.md). O teste foi anteriormente avaliado na V1 e não é um teste externo cego.
- **V1 (distribuição histórica V4):** os notebooks, scripts, resultados e gráficos já incluídos neste repositório referem-se ao pipeline histórico. As métricas abaixo são da V1; não devem ser confundidas com os resultados finais da V2.

A **[pasta V2](V2/README.md)** reúne o mapa mínimo de particionamento, notebook comentado, 23 scripts, métricas e figuras agregadas autorizadas pela autora. Os manifestos completos, dados brutos e previsões por observação da V2 não integram essa distribuição. Os diretórios históricos da V1 permanecem em seus caminhos originais para preservar referências e compatibilidade.

- [Mapa dos 34 experimentos](V2/protocol/experiment_split.csv)
- [Resultados finais V2](V2/results/README.md)
- [Relatório individual C2 V2](V2/SKAB_C2_Individual_Report.ipynb)
- [Sete notebooks computacionais V2](V2/notebooks/README.md)
- [Notebook integral V2](V2/notebooks/SKAB_C2_V2_Colab.ipynb)
- [Como reproduzir a V2](V2/docs/REPRODUCAO.md)

## Objetivo e metodologia — V1 (histórico)

Cinco detectores: Isolation Forest, PCA T², PCA SPE, One-Class SVM e LSTM Autoencoder. O cenário B usa separação por experimento e compara o regime original com o exclusivamente normal. O cenário A reproduz a divisão cronológica do benchmark. O pipeline utiliza oito sensores, normalização ajustada no treino, janelas causais de 60 observações para os detectores temporais e limiares P95 congelados. Os dois scores de PCA são calculados por observação. As análises adicionais incluem sensibilidade a janelas e limiares, persistência, robustez, ablação, SHAP, decomposição de erro da LSTM, transientes, incerteza e agrupamento.

## Resultados históricos V1 — cenário B, teste reservado, treino normal

| Detector | F1 | AP | AUC-PR | FAR (%) | Eventos detectados |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 0.3442 | 0.4695 | 0.4694 | 12.22 | 3 |
| LSTM Autoencoder | 0.1486 | 0.3848 | 0.3847 | 9.90 | 2 |
| One Class SVM | 0.4206 | 0.5004 | 0.5077 | 18.87 | 7 |
| PCA SPE | 0.1753 | 0.4256 | 0.4255 | 3.11 | 5 |
| PCA T2 | 0.0748 | 0.3695 | 0.3692 | 4.25 | 7 |

O One-Class SVM detectou 7/7 eventos com atraso médio de 23,86 s, mas FAR de 18,87%. Foram encontrados alarmes candidatos de 12 s (LSTM) e 1 s (PCA T²), sem comprovação de antecipação física.

[Consultar o gráfico de F1 no teste B (PNG)](./figures/scenario_B/1_29_b/F1_SKAB_1_29_B.png).

## Cenário A — reprodução complementar da V1

| Detector | F1 | AP | AUC-PR | FAR (%) | Eventos detectados |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 0.3353 | 0.5622 | 0.5621 | 17.39 | 18 |
| LSTM Autoencoder | 0.2860 | 0.6271 | 0.6271 | 11.66 | 20 |
| One Class SVM | 0.3623 | 0.5634 | 0.5733 | 24.82 | 32 |
| PCA SPE | 0.2629 | 0.6567 | 0.6567 | 3.08 | 22 |
| PCA T2 | 0.2168 | 0.6163 | 0.6162 | 3.52 | 32 |

Os resultados dos dois cenários não constituem comparação pareada, pois as partições são distintas.

## Organização histórica da V1

| Pasta | Conteúdo |
|---|---|
| `notebooks/` | Seis notebooks em ordem de execução |
| `scripts_C2/` | Scripts históricos verificados por SHA-256 |
| `results/` | Tabelas selecionadas e previsões das três avaliações principais |
| `figures/` | Gráficos dos experimentos |
| `configs/` | Políticas e registros metodológicos |
| `protocol/` | Resumo do particionamento |
| `data/` | Instruções para obtenção autorizada do pacote de entrada |
| `docs/` | Mapa de etapas, ambiente, limitações e proveniência |
| `tools/` | Auditoria independente das métricas exportadas |

## Como consultar e reproduzir a V1 (histórico)

Para conferir os resultados, execute `python tools/audit_results.py` com as dependências de auditoria. Com o pacote de entrada autorizado extraído, execute também `python tools/audit_official.py /caminho/SKAB_V1_SHARED` para verificar os rótulos, os horários, a cobertura e as métricas temporais oficiais ADD/NAB. A auditoria 1.31.D confirmou as 25 configurações e 274.965 previsões das três avaliações principais; consulte [o relatório](docs/AUDITORIA_ENTREGA.md). Para reproduzir os experimentos, siga [as instruções de reprodução](docs/REPRODUCAO.md). Consulte [as limitações](docs/LIMITACOES.md) e [as condições de acesso aos dados](data/README.md).

**Estado da distribuição histórica V1 (pacote V4):** versão auditada dos resultados computacionais. O pacote de entrada, o protocolo congelado e as métricas por observação e temporais das três avaliações principais foram conferidos. O treinamento e a inferência não foram reexecutados integralmente em ambiente limpo. A autorização de publicação dos materiais derivados e as pendências de conformidade da disciplina permanecem a confirmar. A comparação com o trabalho supervisionado é uma atividade coletiva separada.