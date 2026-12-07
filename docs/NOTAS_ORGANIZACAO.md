# Organização preliminar dos códigos SKAB C2

Esta pasta contém somente os códigos do pipeline SKAB. O notebook histórico não deve ser publicado.

## Ordem
1. `01_preparation.ipynb`
2. `02_models_validation_B.ipynb`
3. `03_normal_training_B.ipynb`
4. `04_sensitivity_robustness_B.ipynb`
5. `05_explainability_uncertainty_B.ipynb`
6. `06_final_evaluation_A_B.ipynb`

## Preparação para reprodução (não executar na pasta de resultados original)
- Usar Google Colab e uma área de Drive separada com o caminho de trabalho esperado pelos códigos. A parametrização geral de caminhos ainda precisa ser auditada.
- Obter por meio autorizado `SKAB_V1_SHARED.zip` e `SKAB_V1_SHARED.sha256`, incluindo o avaliador e o protocolo fornecidos com o pacote. Não estão incluídos nesta distribuição preliminar.
- Copiar a pasta `scripts_C2` para `Processamento_IA_Trabalho_C2/SKAB_V1_C2/scripts_C2/` no ambiente de reprodução. Manter os bytes dos scripts: etapas posteriores verificam hashes.
- Conferir dependências e versões antes de executar. A versão instalada no ambiente final não demonstra compatibilidade de todas as etapas anteriores.
- A etapa 1.22.D.2 executa lotes de até dois novos modelos por vez; repetir conforme a saída até a consolidação. Instalar SHAP se necessário antes da etapa 1.23.A.
- Os bloqueios de sobrescrita são intencionais. Não apagar resultados históricos para contorná-los.

## Alterações editoriais e controle de versão
- Removidas células fora do escopo, saídas de execução, metadados originais, tentativas substituídas e células de upload/download redundantes.
- A etapa 1.2 usa o código de extração que substituiu a tentativa de montagem que falhou. A etapa 1.20.C usa a versão corrigida. A etapa 1.20.E incorpora a conversão numérica no filtro de classes do último gráfico; a correção é limitada à visualização. O script corrigido de 1.22.D.3 foi reconstruído a partir da correção documentada e corresponde ao SHA-256 do inventário.
- Os scripts posteriores mantêm exatamente os bytes registrados no inventário. As células de chamada dos scripts foram simplificadas.
- `mapa_etapas.csv` registra a origem das células (numeração iniciando em 1) e os scripts. `sha256_scripts.csv` registra os hashes conferidos.

## Estado
Sintaxe e estrutura dos notebooks verificadas; scripts comparados aos hashes do inventário. Esta nota registra a organização preliminar dos códigos. A distribuição V3 já reúne resultados e documentação, com auditoria independente das métricas das três avaliações principais. O treinamento integral em ambiente limpo e a autorização de publicação permanecem pendentes.
