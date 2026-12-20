# Resultados agregados — SKAB C2 V2

## Teste reservado — política principal P95

7 experimentos, 7.935 observações (5.171 normais e 2.764 anômalas). O P95 é calculado apenas nos escores normais de ajuste, por detector. FPR é a proporção de observações normais sinalizadas; AP (average precision) e AUC-PR trapezoidal são medidas diferentes. Atraso é a mediana dos eventos detectados.

| Detector | F1 | AP | AUC-PR | FPR (%) | Eventos detectados | Atraso mediano (s) |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.2265 | 0.5038 | 0.5037 | 3.48 | 3/7 | 9 |
| PCA T² | 0.0851 | 0.3584 | 0.3580 | 4.85 | 7/7 | 19 |
| PCA SPE | 0.1417 | 0.3947 | 0.3942 | 5.14 | 7/7 | 37 |
| One-Class SVM | 0.3271 | 0.4477 | 0.4475 | 12.72 | 7/7 | 75 |
| LSTM Autoencoder | 0.3120 | 0.4682 | 0.4681 | 9.53 | 2/7 | 29.5 |

OCSVM obteve maior F1 e detectou 7/7 eventos, mas com FPR de 12,72% e maior atraso mediano. PCA T² e SPE detectaram 7/7; isso não equivale à detecção de todas as observações anômalas. IF obteve maior AP e menor FPR, porém detectou 3/7 eventos. LSTM não superou os demais em todas as medidas. A detecção de eventos e os pré-alertas candidatos não comprovam antecipação física do transiente. A exposição normal no teste é curta; taxas diárias extrapoladas são descritivas.

## Tabelas originais

- [Teste P95 e política complementar (2.14)](metricas_teste_2_14.csv)
- [Seleção e avaliação interna OOF, P95 (2.10)](comparacao_P95_2_10.csv)
- [Eventos, atrasos e pré-alertas candidatos (2.15)](resumo_eventos_2_15.csv)
- [Falsos alarmes e exposição normal (2.15)](resumo_falsos_alarmes_2_15.csv)
- [Sensibilidade aos limiares (2.14)](sensibilidade_teste_2_14.csv)
- [Importância global SHAP (2.17)](SHAP_importancia_global_2_17.csv)
- [Robustez aos sensores, agregada por cenário (2.18.A)](resumo_robustez_2_18_A.csv)
- [Custo de inferência em segundos, ambiente original (2.14)](tempos_inferencia_2_14.csv)

CSV exportados das etapas originais, sem recalcular métricas nem alterar valores. A política complementar é apresentada separadamente da política principal. As figuras estão em [figures](../figures/README.md). A V2 não constitui teste externo cego; o conjunto reservado já foi utilizado na V1. O bootstrap por experimento é descritivo e tem apenas sete unidades de teste. As contribuições XAI explicam escores, não confirmam causalidade física. A robustez simulada não garante robustez em campo.
