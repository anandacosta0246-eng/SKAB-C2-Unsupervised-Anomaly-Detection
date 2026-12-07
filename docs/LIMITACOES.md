# Limitações e escopo

- O teste B não é pristine blind: houve inspeção exploratória global anterior. O ajuste e a calibração dos detectores congelados não utilizaram o teste, conforme as políticas exportadas.
- O regime normal utiliza rótulos para selecionar o treino, não para ajustar classificadores supervisionados. O regime original é comparador com contaminação.
- Os alarmes anteriores ao CP1 são candidatos, não confirmação de precursores físicos; o CP1 é um início rotulado. Atrasos são calculados sobre eventos detectados elegíveis.
- FAR por observação e episódios de falso alarme por dia equivalente não são a mesma métrica. O dia equivalente assume 1 s nominal por observação normal, não dias industriais observados.
- AP e AUC-PR trapezoidal são distintas. A proporção de anomalias no teste B é 34,83%, não uma estimativa de prevalência industrial.
- Cenários A e B têm partições diferentes e dados parcialmente compartilhados; não são réplicas independentes. A divisão A é cronológica, não aleatória.
- SHAP explica a saída do IF, e a decomposição de MSE da LSTM quantifica contribuições ao score; nenhuma comprova causalidade. As análises de robustez e incerteza em validação não são ajustes do teste.
- A comparação C1/C2 é atividade coletiva separada. A verificação das exigências de divisão aleatória e baselines supervisionados permanece pendente; não se afirma conformidade integral com a disciplina.
- A auditoria desta distribuição verifica produtos exportados, alinhamento aos dados de origem e ADD/NAB nas três avaliações principais. Não reexecuta inferência ou treinamento, nem todas as análises complementares.
