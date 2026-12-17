# Classificação de espectros Raman com aprendizado de máquina

Identificação da concentração de azeite de oliva extravirgem (EVOO) em
misturas com óleo de girassol a partir do espectro Raman da amostra,
usando pré-processamento espectral clássico + modelos de aprendizado
de máquina.

Projeto de estudo de Emanuel Conrado Gomes (professor de Física,
Matemática e Robótica), como preparação para pesquisa em
espectroscopia Raman/SERS + aprendizado de máquina no mestrado em
Física da Matéria Condensada (PPGFA-UTFPR).

## Problema

A adulteração de azeite de oliva com óleos vegetais mais baratos é um
problema real de controle de qualidade. A espectroscopia Raman lê a
"impressão digital" vibracional das moléculas da amostra, mas o
espectro bruto vem com linha de base de fluorescência, ruído e
variação global de intensidade entre medidas. A pergunta deste projeto:
**com pré-processamento adequado, um modelo clássico consegue dizer a
concentração da mistura só olhando o espectro — inclusive em dias de
medição que ele nunca viu?**

## Dados

- **Fonte:** [Raman Spectra of Olive and Sunflower oil mixtures](https://www.data.gouv.fr/datasets/644b79f82ef3605eb5c660aa) (data.gouv.fr)
- **Licença:** Licence Ouverte 2.0 (lov2) — uso livre com atribuição
- **Conteúdo:** 605 espectros Raman reais de misturas azeite de oliva /
  óleo de girassol, medidos entre nov/2022 e abr/2023, na faixa de
  500–2500 cm⁻¹ (710 pontos por espectro)
- **Classes usadas aqui:** as 5 concentrações principais —
  0% (85 espectros), 25% (55), 50% (80), 75% (45) e 100% (90) de EVOO,
  totalizando **355 espectros**

O script baixa o CSV público automaticamente na primeira execução
(pasta `dados/`, fora do controle de versão).

## Método

1. **Correção de linha de base** por mínimos quadrados assimétricos
   (ALS — Eilers & Boelens, 2005), removendo o fundo de fluorescência;
2. **Suavização Savitzky–Golay** (janela 11, polinômio de grau 3);
3. **Normalização SNV** por espectro, removendo a variação global de
   intensidade entre medidas;
4. **Divisão treino/teste agrupada por dia de medição**
   (`GroupShuffleSplit`): espectros medidos no mesmo dia nunca ficam
   dos dois lados. Isso é essencial — réplicas do mesmo dia são muito
   parecidas, e uma divisão aleatória comum vazaria informação e
   inflaria a acurácia;
5. **Dois modelos:** PCA (20 componentes) + SVM com núcleo RBF, e
   Random Forest (500 árvores).

Um detalhe físico importante: nos espectros brutos, a intensidade
geral cresce com a concentração de EVOO (fundo de fluorescência).
Um modelo treinado no dado bruto poderia "acertar" usando esse atalho,
que não é a assinatura vibracional da mistura e não generaliza para
outro equipamento. O pré-processamento remove esse atalho de propósito.

![Espectros médios por classe, antes e depois do pré-processamento](resultados/espectros_medios.png)

![PCA dos espectros pré-processados](resultados/pca.png)

## Resultados

Teste com **105 espectros de 4 dias de medição nunca vistos no treino**
(07/12/2022, 01/02/2023, 28/02/2023 e 01/03/2023); treino com
250 espectros de 12 dias.

| Modelo | Acurácia | F1 macro |
|---|---:|---:|
| PCA + SVM | **0,933** | **0,909** |
| Random Forest | 0,924 | 0,894 |

Os dois modelos acertam 100% das classes 0%, 25% e 100%. Todos os
erros estão na fronteira entre 50% e 75%: parte dos espectros de 75%
é classificada como 50% — o que faz sentido físico, pois concentrações
vizinhas têm espectros quase idênticos e a diferença entre elas é
menor que a variabilidade entre dias de medição.

![Matriz de confusão — PCA + SVM](resultados/matriz_confusao_pca_svm.png)

![Matriz de confusão — Random Forest](resultados/matriz_confusao_random_forest.png)

## Como rodar

```bash
pip install -r requirements.txt
python classificacao_raman.py
```

O script baixa os dados, pré-processa, treina os dois modelos, imprime
as métricas e salva gráficos e `metricas.json` em `resultados/`.

## Estrutura

```
classificacao_raman.py   # pipeline completo, comentado em português
requirements.txt
dados/                   # CSV baixado automaticamente (não versionado)
resultados/              # gráficos PNG + metricas.json
```

## Limitações e próximos passos

- Classificação em 5 concentrações fixas; o passo natural é
  **regressão** (estimar a concentração contínua, ex.: PLS ou SVR),
  usando também as concentrações intermediárias do conjunto completo.
- Validação em um único sorteio de dias; validação cruzada agrupada
  (Leave-One-Day-Out) daria uma estimativa mais robusta.
- Comparar com rede neural 1D e verificar quais bandas espectrais
  mais pesam na decisão (interpretabilidade física do modelo).

🤖 Conteúdo criado com ajuda de IA
