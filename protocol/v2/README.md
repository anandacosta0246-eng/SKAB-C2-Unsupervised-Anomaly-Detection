# Protocolo experimental SKAB V2 — cenário B_V2

## Escopo

Este documento registra o protocolo empregado nos resultados finais do C2, separado da metodologia histórica V1. A V2 **não é uma nova divisão escolhida a partir dos resultados do teste**: a unidade de partição é o experimento completo, e os sete experimentos reservados anteriormente foram mantidos. O protocolo compartilhado permite a comparação C1/C2 na mesma base.

Identificação: `SKAB_V2`, cenário `B_V2`, candidato `P01_00001`. Consulte o registro de congelamento autorizado para os metadados completos. O congelamento do protocolo não implica aprovação formal pelo professor.

## Particionamento

- Desenvolvimento: 27 experimentos completos (29.466 observações).
- Teste reservado: 7 experimentos completos (7.935 observações).
- Total: 34 experimentos (37.401 observações).
- Validação cruzada interna: 3 folds, semente 42, agrupamento por experimento e estratificação por família experimental.
- Em cada fold: 18 experimentos de ajuste e 9 de validação. Os 27 experimentos aparecem exatamente uma vez como validação, permitindo obter escores fora da amostra (OOF).
- Nenhum experimento de teste integra os folds. No C2, apenas observações ou janelas normais elegíveis são utilizadas no ajuste do pré-processamento, dos detectores e da política principal de limiar. O número de observações da partição de desenvolvimento inclui ambas as condições e não representa a quantidade efetivamente utilizada para ajustar os modelos.

## Seleção, calibração e avaliação

1. Fixar o manifesto principal e os folds compartilhados antes da seleção.
2. Ajustar o pré-processamento e construir janelas causais de acordo com cada fold, sem misturar experimentos.
3. Selecionar configurações por validação interna, utilizando os rótulos apenas nas operações previstas no protocolo (seleção de normalidade e avaliação).
4. Reajustar os detectores finais nos dados normais elegíveis do desenvolvimento.
5. Congelar modelos, pré-processamento e limiares. A política principal é o P95 dos escores normais de treino por detector. A política complementar foi selecionada no desenvolvimento.
6. Avaliar uma única partição reservada sob o protocolo congelado, sem usá-la para selecionar configurações ou limiares.

A V2 tem cinco detectores: Isolation Forest, PCA T², PCA SPE, One-Class SVM e LSTM Autoencoder. As métricas por observação, os eventos, os transientes, os falsos alarmes, a robustez, a interpretabilidade e o custo devem ser identificados pela versão e pela política de limiar utilizadas.

## Limitação do teste

A separação é disjunta por experimento em relação ao desenvolvimento da V2, mas **os sete experimentos já foram avaliados na V1**. Portanto, o teste reservado não constitui uma avaliação externa cega ou completamente inédita. A validade operacional requer confirmação em dados independentes e controle de falsos alarmes. A exposição histórica ao conjunto não é resolvida por renomear os arquivos ou reorganizar o GitHub.

A seleção retrospectiva de um novo particionamento com base em resultados do teste não é permitida pelo protocolo congelado. Qualquer futuro protocolo deve ser versionado separadamente e exigir uma nova avaliação de C1 e C2, sem alterar os resultados históricos.

## Arquivos e auditoria

A auditoria local utiliza três arquivos, obtidos por acesso autorizado ao pacote de referência:

- `SKAB_V2_B_split_manifest.csv` — manifesto principal.
- `SKAB_V2_internal_cv_manifest.csv` — manifesto dos folds.
- `SKAB_V2_protocol_lock.json` — registro de congelamento.

Não confundir esses arquivos com os manifestos do cenário histórico V1. Não redistribuir dados brutos, rótulos, previsões, tabelas derivadas ou arquivos de referência sem a autorização descrita em [dados de entrada](../../data/README.md). O manifesto completo não integra esta atualização. O [mapa público mínimo](../../V2/protocol/experiment_split.csv) contém somente o nome do experimento, sua partição e o fold de validação; foi extraído dos manifestos congelados, não sorteado novamente. As [métricas agregadas](../../V2/results/) e [figuras originais agregadas](../../V2/figures/) da V2 foram autorizadas pela autora.

Execute, a partir da raiz do repositório:

```bash
python tools/audit_partition_v2.py /caminho/00_protocolo_compartilhado_C1_C2
```

O script verifica os SHA-256 esperados dos manifestos, a unidade de partição, as contagens, a consistência dos metadados, a disjunção entre desenvolvimento e teste, a cobertura dos três folds e a correspondência com o registro de congelamento. A conferência foi executada nos manifestos de referência; também foi testada a rejeição de um manifesto modificado. Não reexecuta o treinamento nem comprova, sozinho, ausência de vazamento em todas as etapas da modelagem.

Os resultados publicados anteriormente no README da raiz correspondem à V1 e não devem ser reportados como resultados da V2.
