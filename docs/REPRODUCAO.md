# Reprodução computacional

## Conferência dos resultados sem treinamento

Na raiz do pacote, execute `python tools/audit_results.py`. O script confere o índice de proveniência, os hashes dos scripts históricos, as métricas por observação, a cobertura e as decisões nos testes A e B. Requer NumPy, pandas e scikit-learn (ver `requirements-audit.txt`). Não utiliza o Drive nem altera arquivos. Para verificar também os rótulos e horários diretamente nos dados de origem e recalcular ADD/NAB, utilize o pacote autorizado extraído e execute `python tools/audit_official.py /caminho/SKAB_V1_SHARED`. Essa segunda auditoria foi executada com sucesso na etapa 1.31.D. Ela utiliza também Matplotlib e SciPy, sem treinamento.

## Reprodução integral em Colab (ainda não reexecutada nesta distribuição)

1. Obtenha os arquivos autorizados do pacote de entrada, incluindo seus manifestos, locks e avaliador.
2. Use uma conta/área de Drive de reprodução isolada, **sem resultados históricos** no caminho fixo `/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2`. Os scripts ainda têm caminhos fixos. Não execute na pasta original nem renomeie/apague resultados para contornar bloqueios.
3. Copie `scripts_C2/` para essa raiz de reprodução. Preserve os bytes dos scripts para as auditorias.
4. Abra os seis notebooks na ordem numérica e execute as células em sequência. No início do notebook 01, selecione o ZIP e o arquivo SHA-256 autorizados. A etapa de organização do pacote prepara o caminho no Drive.
5. Use o ambiente Colab. Confira as versões registradas em `environment_observed.json` e nos JSONs de cada etapa. `requirements.txt` é um registro de referência, não uma garantia de compatibilidade de instalação limpa. O ambiente Colab fornece `google.colab`.
6. A ablação LSTM (1.22.D2) usa lotes; repita essa célula até a consolidação. Não avance se um produto necessário estiver ausente.
7. Na avaliação final, execute congelamento B, reprodução da validação, teste B e depois cenário A. Não ajuste modelos ou limiares a partir do teste.

As pastas de resultados desta entrega são instantâneos para leitura e auditoria; **não** substituem a estrutura operacional `02_resultados_C2/` gerada pelos notebooks. Os modelos binários, matrizes intermediárias, pacote de entrada e avaliador não estão incluídos. Os hashes de origem foram conferidos na etapa 1.31.D. A execução integral dos notebooks e scripts em ambiente limpo e a reprodução de todos os modelos e versões históricas continuam pendentes.
