# SKAB C2 — V2

**CPGF - Programa de Pós-Graduação em Geofísica (UFPA)**

Detecção de anomalias multissensoriais com modelos ajustados ao comportamento normal. Protocolo B_V2: partição por experimento completo, três folds internos (27 experimentos de desenvolvimento), 7 experimentos reservados. Política principal P95 dos escores normais de ajuste.

## Comece pelo relatório individual

[Relatório individual SKAB C2 V2](SKAB_C2_Individual_Report.ipynb) — tabelas agregadas incorporadas e figuras originais do repositório. [Sete notebooks computacionais](notebooks/README.md) — códigos originais separados por etapas, sem saídas de execução individuais na nova distribuição pública. O notebook integral anterior e os scripts V2 são preservados. A organização não envolveu novo treinamento.

## Navegação

| Pasta | Conteúdo |
|---|---|
| [protocol](protocol/README.md) | Mapa mínimo dos 34 experimentos e respectivos folds |
| [notebooks](notebooks/SKAB_C2_V2_Colab.ipynb) | Notebook comentado, códigos vinculados e figuras agregadas |
| [scripts](scripts/) | 23 scripts originais (etapas 2.01–2.19.B), com SHA-256 |
| [results](results/README.md) | Métricas agregadas de validação e teste, eventos, robustez e XAI |
| [figures](figures/README.md) | Figuras originais agregadas |
| [docs](docs/REPRODUCAO.md) | Reprodução, dependências e [referência da base](docs/DADOS_E_CITACAO.md) |

## Resultados principais (P95)

| Detector | F1 | AP | AUC-PR | FPR (%) | Eventos detectados | Atraso mediano (s) |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.2265 | 0.5038 | 0.5037 | 3.48 | 3/7 | 9 |
| PCA T² | 0.0851 | 0.3584 | 0.3580 | 4.85 | 7/7 | 19 |
| PCA SPE | 0.1417 | 0.3947 | 0.3942 | 5.14 | 7/7 | 37 |
| One-Class SVM | 0.3271 | 0.4477 | 0.4475 | 12.72 | 7/7 | 75 |
| LSTM Autoencoder | 0.3120 | 0.4682 | 0.4681 | 9.53 | 2/7 | 29.5 |

Os cinco detectores evidenciam capacidade parcial de detecção, com compromisso entre falsos alarmes, cobertura de eventos e atraso. Não foi demonstrada antecipação física confiável de transientes; os sinais anteriores ao início rotulado são candidatos. O teste reservado não é externo cego: os mesmos sete experimentos já foram avaliados na V1. Não houve novo treinamento ao organizar o repositório. A V1 permanece nas pastas históricas da raiz.