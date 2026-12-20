# Protocolo experimental — SKAB

## V2 — protocolo dos resultados finais

O cenário B_V2 mantém a separação por experimento completo. O desenvolvimento integra os antigos conjuntos de treino e validação, totalizando 27 experimentos. A seleção é realizada mediante três folds internos (18 experimentos de treino e 9 de validação por fold). Os 7 experimentos reservados para teste continuam fora da validação cruzada.

O teste reservado da V2 já havia sido avaliado na V1 e, portanto, não é uma avaliação externa cega. Não é permitido ajustar configurações ou limiares a partir do teste.

- [Descrição e auditoria do protocolo V2](v2/README.md)
- [Script de auditoria local](../tools/audit_partition_v2.py)

## V1 — particionamento histórico

Este resumo preserva os particionamentos do pipeline histórico V1, não substitui os manifestos oficiais. Os manifestos e o avaliador fazem parte do pacote de entrada autorizado.

| Cenário | Treino | Validação | Teste |
|---|---:|---:|---:|
| B (experimentos disjuntos) | 20 / 21805 | 7 / 7661 | 7 / 7935 |
| A (cronológico por experimento) | 34 / 13600 | sem partição externa | 34 / 23801 |

No cenário A, as linhas 0–399 de cada experimento são usadas no treino; as restantes no teste. No cenário B, a política de congelamento e os hashes estão em `../configs/scenario_B/1_28_c/`. A reprodução em validação precede o teste (1.29.A e 1.29.B). Consulte as políticas originais para as regras exatas.

A presença de 296 observações anômalas no treino A foi preservada para respeitar o protocolo. No regime normal B, rótulos são utilizados na seleção de dados normais, mas não no ajuste supervisionado dos estimadores.
