# CredAIR — Análise Exploratória e Modelagem de Risco de Inadimplência

Projeto de Ciência de Dados e Machine Learning desenvolvido para identificar os principais fatores associados à inadimplência de crédito (`inadimplente`: `0` = adimplente, `1` = inadimplente) e construir um modelo preditivo interpretável e reprodutível.

--------------------------------------------

## 1. Visão Geral do Pipeline

O fluxo completo do projeto está documentado no notebook `analise_inadimplencia.ipynb` e segue quatro etapas principais:

1. **Saneamento e Qualidade dos Dados:** Remoção de inconsistências cadastrais e registros duplicados.
2. **Análise Exploratória de Dados (EDA):** Avaliação estatística e visual das variáveis demográficas, financeiras e comportamentais por faixas (quantis) de risco.
3. **Engenharia de Features e Pré-processamento:** Criação de indicadores de comprometimento de renda, divisão estratificada (`80/20`) e escalonamento robusto (`RobustScaler`) encapsulado em `Pipeline` para evitar *data leakage*.
4. **Treinamento, Comparação e Seleção de Modelos:** Benchmarking entre **Regressão Logística**, **HistGradientBoostingClassifier** e **RandomForestClassifier**, com análise de coeficientes (*odds ratios*) e sensibilidade de *threshold*.

--------------------------------------------

## 2. Tratamento de Dados e Engenharia de Features

### Limpeza da Base (`df_clean`)
A base original de **5.000 registros** passou por dois filtros de integridade, resultando em **4.966 registros válidos** (taxa base de inadimplência de **~34,42%**):

* **Remoção de 15 registros com idade implausível (`> 100` anos):** Elimina ruído de cadastro que distorceria estatísticas descritivas e relações com o perfil do tomador.
* **Remoção de 19 duplicatas exatas:** Impede viés de frequência no treino e evita vazamento de registros idênticos entre os conjuntos de treino e teste.

### Engenharia de Features e Divisão Treino/Teste
* **Features derivadas de negócio:**
  * `proporcao_valor_renda = valor_solicitado / renda_mensal` (relação entre o montante solicitado e a renda mensal).
  * `parcela_estimada_renda = (valor_solicitado / prazo_meses) / renda_mensal` (peso estimado da parcela mensal no orçamento do cliente).
* **Conjunto de preditoras (`9` features numéricas):** `score_credito`, `renda_mensal`, `dividas_ativas`, `valor_solicitado`, `prazo_meses`, `proporcao_valor_renda`, `parcela_estimada_renda`, `idade` e `tempo_emprego_anos`.
* **Split estratificado:** `80%` treino (**3.972 registros**, inadimplência de `34,42%`) e `20%` teste (**994 registros**, inadimplência de `34,41%`), com `random_state=42`.
* **Escalonamento:** `RobustScaler` (baseado em mediana e intervalo interquartil) aplicado via `ColumnTransformer` dentro do `Pipeline`, reduzindo a sensibilidade a *outliers* e assimetria à direita em `renda_mensal`, `valor_solicitado` e razões derivadas.

--------------------------------------------

## 3. Principais Achados da EDA

A análise empírica por quartis e faixas revelou padrões consistentes de capacidade de pagamento e histórico de crédito:

* **`score_credito` (`r ≈ -0,30`):** Principal fator isolado de diferenciação. A taxa de inadimplência cai de **54,27%** no 1º quartil (`335` a `594`) para **16,50%** no 4º quartil (`710` a `850`).
* **`renda_mensal` (`r ≈ -0,19`):** Clientes no quartil inferior (`R$ 100,00` a `R$ 2.698,62`) apresentam **50,72%** de inadimplência, contra **21,98%** no quartil superior (`R$ 6.457,58` a `R$ 44.814,19`).
* **`dividas_ativas` (`r ≈ +0,17`):** O acúmulo de obrigações em aberto eleva a inadimplência de **27,26%** (`0` a `1` dívida) para **37,27%** (`1` a `3` dívidas) e **48,14%** (`acima de 3` até `7` dívidas).
* **Demais variáveis:** `valor_solicitado` (`r ≈ +0,14`), `prazo_meses` (`r ≈ -0,10`), `tempo_emprego_anos` (`r ≈ -0,08`) e `idade` (`r ≈ -0,04`) exercem efeitos lineares complementares; variáveis categóricas (`escolaridade` e `finalidade`) mantiveram taxas próximas entre categorias (~`32,2%` a `37,6%`) e não foram incluídas neste ciclo inicial.

--------------------------------------------

## 4. Comparativo de Modelos e Escolha Final

Os três algoritmos foram treinados e avaliados sobre exatamente a mesma partição de teste (`994` registros) utilizando o limiar padrão de classificação (`threshold = 0,50`):

| Modelo | ROC-AUC | Acurácia | Precision (Classe 1) | Recall (Classe 1) | F1-Score (Classe 1) | Falsos Negativos (FN) | Falsos Positivos (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística** | **0,7694** | **0,7374** | **0,6884** | 0,4327 | 0,5314 | 194 | **71** |
| **HistGradientBoosting** | 0,7615 | 0,7334 | 0,6571 | **0,4708** | **0,5486** | **181** | 84 |
| **Random Forest** | 0,7555 | 0,7344 | 0,6741 | 0,4415 | 0,5336 | 191 | 73 |

### Modelo Selecionado: Regressão Logística

A **Regressão Logística** foi escolhida como modelo de referência deste ciclo pelos seguintes motivos técnicos e de negócio:

1. **Melhor capacidade de ordenação e precisão:** Liderou em **ROC-AUC (`0,7694`)**, **acurácia (`0,7374`)** e **precision na classe `1` (`0,6884`)**, gerando o menor volume de falsos positivos (`71` casos).
2. **Interpretabilidade e auditoria:** Os coeficientes e *odds ratios* confirmam coerência econômica — `score_credito` (`coef = -1,1516`, `OR ≈ 0,32`) e `tempo_emprego_anos` (`coef = -0,4067`, `OR ≈ 0,67`) reduzem o risco estimado, enquanto `dividas_ativas` (`coef = +0,7036`, `OR ≈ 2,02`) e `parcela_estimada_renda` (`coef = +0,6213`, `OR ≈ 1,86`) o elevam.
3. **Flexibilidade operacional via ajuste de *threshold*:** Embora o `HistGradientBoostingClassifier` tenha apresentado leve ganho de *recall* (`0,4708` vs. `0,4327`) no corte `0,50`, a Regressão Logística permite calibrar o ponto de corte conforme a política de crédito sem perder transparência:
   * `threshold = 0,50`: Precision `0,6884` | Recall `0,4327` | F1 `0,5314` | Acurácia `0,7374`
   * `threshold = 0,40`: Precision `0,6176` | Recall `0,5760` | F1 `0,5961` | Acurácia `0,7314`
   * `threshold = 0,35`: Precision `0,5789` | Recall `0,6754` | F1 `0,6235` | Acurácia `0,7193`

--------------------------------------------

## 5. Estrutura do Repositório e Execução

```text
├── analise_inadimplencia.ipynb   # Notebook completo (limpeza, EDA, modelagem e avaliação)
└── README.md                     # Documentação consolidada do projeto