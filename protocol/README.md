# Protocolo experimental

Este resumo descreve os particionamentos utilizados no pipeline, não substitui os manifestos oficiais. Os manifestos e o avaliador fazem parte do pacote de entrada autorizado.

| Cenário | Treino | Validação | Teste |
|---|---:|---:|---:|
| B (experimentos disjuntos) | 20 / 21805 | 7 / 7661 | 7 / 7935 |
| A (cronológico por experimento) | 34 / 13600 | sem partição externa | 34 / 23801 |

No cenário A, as linhas 0–399 de cada experimento são usadas no treino; as restantes no teste. No cenário B, a política de congelamento e os hashes estão em `../configs/scenario_B/1_28_c/`. A reprodução em validação precede o teste (1.29.A e 1.29.B). Consulte as políticas originais para as regras exatas.

A presença de 296 observações anômalas no treino A foi preservada para respeitar o protocolo. No regime normal B, rótulos são utilizados na seleção de dados normais, mas não no ajuste supervisionado dos estimadores.
