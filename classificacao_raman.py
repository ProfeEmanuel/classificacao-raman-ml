#!/usr/bin/env python3
"""
Classificação de espectros Raman com aprendizado de máquina.

Problema: identificar a concentração de azeite de oliva extravirgem (EVOO)
em misturas com óleo de girassol a partir do espectro Raman da amostra.
Classes: 0%, 25%, 50%, 75% e 100% de EVOO (as concentrações principais
do conjunto de dados).

Dados: "Raman Spectra of Olive and Sunflower oil mixtures" (data.gouv.fr),
605 espectros reais medidos entre nov/2022 e abr/2023, 500–2500 cm⁻¹.
Licença: Licence Ouverte 2.0 (lov2). O script baixa o CSV público na
primeira execução e guarda em dados/ (o arquivo não vai para o GitHub).

Pipeline:
  1. correção de linha de base (fluorescência) por mínimos quadrados
     assimétricos (ALS, Eilers & Boelens, 2005);
  2. suavização Savitzky–Golay;
  3. normalização SNV (Standard Normal Variate) por espectro;
  4. divisão treino/teste AGRUPADA POR DIA de medição — espectros do
     mesmo dia nunca ficam dos dois lados, evitando vazamento de dados
     (réplicas do mesmo dia são muito parecidas entre si);
  5. dois modelos: PCA + SVM (RBF) e Random Forest;
  6. métricas (acurácia, F1 macro), matrizes de confusão e gráficos.

Uso:
    pip install -r requirements.txt
    python classificacao_raman.py
"""

import json
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # salva PNG sem precisar de tela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# --------------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------------

RAIZ = Path(__file__).resolve().parent
PASTA_DADOS = RAIZ / "dados"
PASTA_RESULTADOS = RAIZ / "resultados"
ARQUIVO_CSV = PASTA_DADOS / "raman-oils-raw.csv"

URL_DADOS = (
    "https://static.data.gouv.fr/resources/"
    "spectres-raman-de-melanges-dhuiles-dolive-et-de-tournesol-"
    "raman-spectra-of-olive-and-sunflower-oil-mixtures/"
    "20230428-094746/raman-oils-raw.csv"
)

CLASSES = [0, 25, 50, 75, 100]  # % de azeite de oliva (EVOO)
SEMENTE = 42


# --------------------------------------------------------------------------
# 1. Carregamento dos dados
# --------------------------------------------------------------------------

def baixar_dados() -> Path:
    """Baixa o CSV público se ele ainda não estiver em dados/."""
    PASTA_DADOS.mkdir(exist_ok=True)
    if not ARQUIVO_CSV.exists():
        print(f"Baixando dados de {URL_DADOS} ...")
        urllib.request.urlretrieve(URL_DADOS, ARQUIVO_CSV)
    return ARQUIVO_CSV


def carregar_espectros() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Lê o CSV e devolve (números de onda, espectros, classes, dias).

    O CSV usa ';' como separador e ',' como decimal. As 9 primeiras
    colunas são metadados (data, concentração etc.); as demais são as
    intensidades, e o nome de cada coluna é o número de onda em cm⁻¹.
    """
    caminho = baixar_dados()
    df = pd.read_csv(caminho, sep=";", decimal=",")

    # Concentração de EVOO vem como texto ("25%"); converte para número.
    concentracao = (
        df["EVOO (%)"].astype(str).str.rstrip("%").astype(float).astype(int)
    )

    # Mantém só as 5 concentrações principais (classes do problema).
    mascara = concentracao.isin(CLASSES)
    df = df[mascara].reset_index(drop=True)
    y = concentracao[mascara].to_numpy()
    dias = df["Date"].astype(str).to_numpy()  # grupo p/ divisão sem vazamento

    colunas_espectro = df.columns[9:]
    numeros_de_onda = np.array(
        [float(c.replace(",", ".")) for c in colunas_espectro]
    )
    X = df[colunas_espectro].to_numpy(dtype=float)
    return numeros_de_onda, X, y, dias


# --------------------------------------------------------------------------
# 2. Pré-processamento espectral
# --------------------------------------------------------------------------

def linha_de_base_als(y: np.ndarray, lam: float = 1e6, p: float = 0.001,
                      n_iter: int = 10) -> np.ndarray:
    """
    Estima a linha de base (fluorescência) por mínimos quadrados
    assimétricos (AsLS): ajusta uma curva suave que fica "por baixo"
    dos picos, penalizando mais os pontos acima dela.
    """
    n = len(y)
    # Matriz de diferenças de segunda ordem (suavidade da linha de base).
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2],
                     shape=(n - 2, n), format="csc")
    penalidade = lam * (D.T @ D)
    pesos = np.ones(n)
    base = y.copy()
    for _ in range(n_iter):
        W = sparse.diags(pesos, 0, shape=(n, n), format="csc")
        base = spsolve(W + penalidade, pesos * y)
        # Pontos acima da base (picos) recebem peso pequeno.
        pesos = np.where(y > base, p, 1 - p)
    return base


def pre_processar(X: np.ndarray) -> np.ndarray:
    """Aplica, espectro a espectro: ALS → Savitzky–Golay → SNV."""
    X_proc = np.empty_like(X, dtype=float)
    for i, espectro in enumerate(X):
        sem_base = espectro - linha_de_base_als(espectro)
        suave = savgol_filter(sem_base, window_length=11, polyorder=3)
        # SNV: centra e escala cada espectro (remove variação global
        # de intensidade entre medidas, ex.: foco e potência do laser).
        X_proc[i] = (suave - suave.mean()) / suave.std()
    return X_proc


# --------------------------------------------------------------------------
# 3. Gráficos
# --------------------------------------------------------------------------

def grafico_espectros_medios(wn, X_bruto, X_proc, y):
    """Espectro médio de cada classe, antes e depois do pré-processamento."""
    fig, eixos = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    for classe in CLASSES:
        sel = y == classe
        eixos[0].plot(wn, X_bruto[sel].mean(axis=0), label=f"{classe}% EVOO")
        eixos[1].plot(wn, X_proc[sel].mean(axis=0), label=f"{classe}% EVOO")
    eixos[0].set_title("Espectros brutos (média por classe)")
    eixos[0].set_ylabel("Intensidade (contagens)")
    eixos[1].set_title("Após ALS + Savitzky–Golay + SNV")
    eixos[1].set_ylabel("Intensidade normalizada (SNV)")
    for eixo in eixos:
        eixo.set_xlabel("Deslocamento Raman (cm$^{-1}$)")
        eixo.legend(fontsize=8)
        eixo.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / "espectros_medios.png", dpi=150)
    plt.close(fig)


def grafico_pca(X_proc, y):
    """Projeção dos espectros nas duas primeiras componentes principais."""
    pca = PCA(n_components=2, random_state=SEMENTE)
    projecao = pca.fit_transform(StandardScaler().fit_transform(X_proc))
    variancia = pca.explained_variance_ratio_ * 100
    fig, eixo = plt.subplots(figsize=(7, 5.5))
    for classe in CLASSES:
        sel = y == classe
        eixo.scatter(projecao[sel, 0], projecao[sel, 1],
                     s=14, alpha=0.7, label=f"{classe}% EVOO")
    eixo.set_xlabel(f"PC1 ({variancia[0]:.1f}% da variância)")
    eixo.set_ylabel(f"PC2 ({variancia[1]:.1f}% da variância)")
    eixo.set_title("PCA dos espectros pré-processados")
    eixo.legend(fontsize=8)
    eixo.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / "pca.png", dpi=150)
    plt.close(fig)


def grafico_matriz_confusao(y_real, y_pred, titulo, arquivo):
    matriz = confusion_matrix(y_real, y_pred, labels=CLASSES)
    fig, eixo = plt.subplots(figsize=(6, 5))
    imagem = eixo.imshow(matriz, cmap="Blues")
    eixo.set_xticks(range(len(CLASSES)), [f"{c}%" for c in CLASSES])
    eixo.set_yticks(range(len(CLASSES)), [f"{c}%" for c in CLASSES])
    eixo.set_xlabel("Classe prevista (% EVOO)")
    eixo.set_ylabel("Classe real (% EVOO)")
    eixo.set_title(titulo)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            cor = "white" if matriz[i, j] > matriz.max() / 2 else "black"
            eixo.text(j, i, matriz[i, j], ha="center", va="center", color=cor)
    fig.colorbar(imagem, ax=eixo, shrink=0.85)
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / arquivo, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. Modelos e avaliação
# --------------------------------------------------------------------------

def main():
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    wn, X_bruto, y, dias = carregar_espectros()
    print(f"Espectros: {len(y)} | pontos por espectro: {X_bruto.shape[1]} "
          f"| faixa: {wn.min():.0f}–{wn.max():.0f} cm⁻¹")
    for classe in CLASSES:
        print(f"  classe {classe}% EVOO: {(y == classe).sum()} espectros")

    print("Pré-processando (ALS + Savitzky–Golay + SNV) ...")
    X = pre_processar(X_bruto)

    grafico_espectros_medios(wn, X_bruto, X, y)
    grafico_pca(X, y)

    # Divisão agrupada por dia: nenhum dia aparece em treino E teste.
    divisor = GroupShuffleSplit(n_splits=1, test_size=0.25,
                                random_state=SEMENTE)
    idx_treino, idx_teste = next(divisor.split(X, y, groups=dias))
    print(f"\nTreino: {len(idx_treino)} espectros "
          f"({len(set(dias[idx_treino]))} dias) | "
          f"Teste: {len(idx_teste)} espectros "
          f"({len(set(dias[idx_teste]))} dias)")
    print("Dias no teste:", sorted(set(dias[idx_teste])))

    modelos = {
        "PCA + SVM": Pipeline([
            ("escala", StandardScaler()),
            ("pca", PCA(n_components=20, random_state=SEMENTE)),
            ("svm", SVC(kernel="rbf", C=10, gamma="scale")),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, random_state=SEMENTE, n_jobs=-1
        ),
    }

    resultados = {}
    for nome, modelo in modelos.items():
        modelo.fit(X[idx_treino], y[idx_treino])
        previsao = modelo.predict(X[idx_teste])
        acuracia = accuracy_score(y[idx_teste], previsao)
        f1 = f1_score(y[idx_teste], previsao, average="macro")
        resultados[nome] = {"acuracia": acuracia, "f1_macro": f1}
        print(f"\n=== {nome} ===")
        print(f"Acurácia: {acuracia:.3f} | F1 macro: {f1:.3f}")
        print(classification_report(
            y[idx_teste], previsao,
            labels=CLASSES,
            target_names=[f"{c}% EVOO" for c in CLASSES],
            zero_division=0,
        ))
        arquivo = "matriz_confusao_" + nome.lower().replace(" ", "_") \
            .replace("+", "").replace("__", "_") + ".png"
        grafico_matriz_confusao(y[idx_teste], previsao,
                                f"Matriz de confusão — {nome}", arquivo)

    # Salva as métricas para o README não depender de copiar do terminal.
    resumo = {
        "n_espectros": int(len(y)),
        "n_treino": int(len(idx_treino)),
        "n_teste": int(len(idx_teste)),
        "dias_teste": sorted(set(dias[idx_teste])),
        "modelos": resultados,
    }
    with open(PASTA_RESULTADOS / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)
    print(f"\nGráficos e métricas salvos em {PASTA_RESULTADOS}/")


if __name__ == "__main__":
    main()
