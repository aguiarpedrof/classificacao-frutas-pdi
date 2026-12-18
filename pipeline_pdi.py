"""
===============================================================================
ECOI24 - Computação Gráfica e Processamento Digital de Imagens
Trabalho Prático - Pipeline de Classificação de Imagens
Universidade Federal de Itajubá (UNIFEI) - Campus Itabira
Professor: Dr. André Ribeiro de Brito

Integrantes:
  - Iago Vieira Vilela
  - Lucas Assunção Zanon
  - Pedro Fernandes Aguiar
  - Robson Dias Carvalho Soares

Base de dados:
  Fruits-360 (100x100 RGB JPEG, licença CC BY-SA 4.0)
  Repositório oficial: https://github.com/fruits-360/fruits-360-100x100
  Kaggle: https://www.kaggle.com/datasets/moltean/fruits
  Referência: H. Mureșan e M. Oltean, "Fruit recognition from images using
              deep learning", Acta Univ. Sapientiae, Informatica, 10(1), 2017.

Bibliotecas necessárias:
  - opencv-python (cv2)
  - numpy
  - scikit-image (skimage)
  - scikit-learn (sklearn)
  - matplotlib
  - joblib

Instalação das dependências:
  pip install opencv-python numpy scikit-image scikit-learn matplotlib joblib

Como executar:
  1. Certifique-se de que a pasta 'dataset/' contém as subpastas das classes
     (Apple_Red_1, Banana_1, Kiwi_1, Pear_1, Strawberry_1) com as imagens .jpg.
  2. Execute no terminal:
       python pipeline_pdi.py
  3. O programa executará toda a pipeline, salvará o melhor modelo em
     'modelo_pdi.joblib', gerará as figuras em 'figuras/' e um resumo em
     'resultados_metricas.json', e testará a função classificar_imagem()
     nas imagens da pasta 'imagens_novas/'.
===============================================================================
"""

import os
import json
import glob
import warnings
import numpy as np
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")  # Backend não interativo para salvar figuras com segurança
import matplotlib.pyplot as plt

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity,
)
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# =============================================================================
# PARÂMETROS GLOBAIS E SEMENTE ALEATÓRIA (REPRODUTIBILIDADE)
# =============================================================================
RANDOM_STATE = 42
DIR_BASE = "dataset"
DIR_NOVAS = "imagens_novas"
DIR_FIGURAS = "figuras"
CAMINHO_MODELO = "modelo_pdi.joblib"
CAMINHO_JSON = "resultados_metricas.json"

# Nomes legíveis para exibição nos gráficos e relatório
NOMES_LEGIVEIS = {
    "Apple_Red_1": "Maçã",
    "Banana_1": "Banana",
    "Kiwi_1": "Kiwi",
    "Pear_1": "Pera",
    "Strawberry_1": "Morango",
}

# Parâmetros de ruído, filtragem, segmentação e descritores
RUIDO_SIGMA = 20.0

PARAMS_FILTROS = {
    "Media_3x3": {"ksize": (3, 3)},
    "Non_Local_Means": {"h": 15, "templateWindowSize": 7, "searchWindowSize": 21},
    "Difusao_Anisotropica": {"n_iter": 15, "kappa": 25.0, "gamma": 0.15},
}

PARAMS_HOG = {
    "tamanho": (64, 64),
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


# =============================================================================
# 1. CARREGAMENTO DA BASE DE DADOS
# =============================================================================
def carregar_base(diretorio_base=DIR_BASE):
    """
    Carrega todas as imagens das subpastas de `diretorio_base` em escala de
    cinza (uint8, 0..255).

    Retorna:
        imagens (list[np.ndarray]): lista de imagens em escala de cinza.
        rotulos (np.ndarray): vetor de índices inteiros das classes.
        classes (list[str]): nomes ordenados das classes.
        caminhos (list[str]): caminhos dos arquivos carregados.
    """
    if not os.path.isdir(diretorio_base):
        raise FileNotFoundError(
            f"Diretório '{diretorio_base}' não encontrado. "
            "Baixe as classes da base Fruits-360 conforme instruções."
        )

    classes = sorted(
        d for d in os.listdir(diretorio_base)
        if os.path.isdir(os.path.join(diretorio_base, d))
    )
    imagens = []
    rotulos = []
    caminhos = []

    for idx_classe, nome_classe in enumerate(classes):
        pasta_classe = os.path.join(diretorio_base, nome_classe)
        arquivos = sorted(
            glob.glob(os.path.join(pasta_classe, "*.jpg"))
            + glob.glob(os.path.join(pasta_classe, "*.png"))
        )
        for arq in arquivos:
            img = cv2.imread(arq, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                imagens.append(img)
                rotulos.append(idx_classe)
                caminhos.append(arq)

    print(
        f"[1/8] Base carregada: {len(imagens)} imagens em {len(classes)} classes "
        f"({[NOMES_LEGIVEIS.get(c, c) for c in classes]})."
    )
    return imagens, np.array(rotulos), classes, caminhos


# =============================================================================
# 2. APLICAÇÃO DE RUÍDO
# =============================================================================
def aplicar_ruido(imagens, sigma=RUIDO_SIGMA, seed=RANDOM_STATE):
    """
    Aplica ruído gaussiano aditivo N(0, sigma^2) a todas as imagens da base.
    """
    rng = np.random.default_rng(seed)
    imagens_ruidosas = []
    for img in imagens:
        ruido = rng.normal(loc=0.0, scale=sigma, size=img.shape)
        img_ruidosa = np.clip(img.astype(np.float64) + ruido, 0, 255).astype(np.uint8)
        imagens_ruidosas.append(img_ruidosa)

    print(f"[2/8] Ruído gaussiano (mu=0, sigma={sigma}) aplicado a {len(imagens_ruidosas)} imagens.")
    return imagens_ruidosas


# =============================================================================
# 3. FILTRAGEM E COMPARAÇÃO DE FILTROS
# =============================================================================
def difusao_anisotropica(img, n_iter=15, kappa=25.0, gamma=0.15):
    """
    Implementação da Difusão Anisotrópica de Perona-Malik (1990) com função de
    condutância exponencial c(nabla I) = exp(-(||nabla I|| / kappa)^2).
    Preserva bordas de alto gradiente enquanto suaviza regiões homogêneas.
    """
    u = img.astype(np.float64).copy()
    for _ in range(n_iter):
        # Diferenças finitas nas 4 direções cardeais (N, S, L, O)
        delta_n = np.zeros_like(u)
        delta_s = np.zeros_like(u)
        delta_l = np.zeros_like(u)
        delta_o = np.zeros_like(u)

        delta_n[1:, :] = u[:-1, :] - u[1:, :]
        delta_s[:-1, :] = u[1:, :] - u[:-1, :]
        delta_l[:, :-1] = u[:, 1:] - u[:, :-1]
        delta_o[:, 1:] = u[:, :-1] - u[:, 1:]

        # Coeficientes de condução (Perona-Malik exponencial)
        c_n = np.exp(-((delta_n / kappa) ** 2))
        c_s = np.exp(-((delta_s / kappa) ** 2))
        c_l = np.exp(-((delta_l / kappa) ** 2))
        c_o = np.exp(-((delta_o / kappa) ** 2))

        u += gamma * (c_n * delta_n + c_s * delta_s + c_l * delta_l + c_o * delta_o)

    return np.clip(u, 0, 255).astype(np.uint8)


def aplicar_filtro_unico(img, nome_filtro):
    """
    Aplica um filtro específico (por nome) a uma única imagem em escala de cinza.
    Garante exatamente os mesmos parâmetros tanto no treino quanto em imagens novas.
    """
    p = PARAMS_FILTROS[nome_filtro]
    if nome_filtro == "Media_3x3":
        return cv2.blur(img, p["ksize"])
    elif nome_filtro == "Non_Local_Means":
        return cv2.fastNlMeansDenoising(
            img,
            None,
            h=p["h"],
            templateWindowSize=p["templateWindowSize"],
            searchWindowSize=p["searchWindowSize"],
        )
    elif nome_filtro == "Difusao_Anisotropica":
        return difusao_anisotropica(
            img,
            n_iter=p["n_iter"],
            kappa=p["kappa"],
            gamma=p["gamma"],
        )
    else:
        raise ValueError(f"Filtro desconhecido: {nome_filtro}")


def aplicar_filtros(imagens_ruidosas):
    """
    Aplica os 3 filtros configurados (Média 3x3, Non-Local Means e Difusão
    Anisotrópica) a todas as imagens ruidosas.
    """
    resultados = {}
    for nome_filtro in PARAMS_FILTROS:
        filtradas = [aplicar_filtro_unico(img, nome_filtro) for img in imagens_ruidosas]
        resultados[nome_filtro] = filtradas
        print(f"      - Filtro '{nome_filtro}' aplicado ({len(filtradas)} imagens).")
    print("[3/8] Filtragem concluída para os 3 filtros.")
    return resultados


def calcular_metricas(imagens_originais, imagens_filtradas_dict):
    """
    Calcula MSE, PSNR (dB) e SSIM (média e desvio-padrão) comparando cada
    imagem filtrada com a imagem original sem ruído.
    Retorna o dicionário de métricas e o nome do melhor filtro (critério SSIM).
    """
    resumo = {}
    for nome_filtro, lista_filt in imagens_filtradas_dict.items():
        mses, psnrs, ssims = [], [], []
        for orig, filt in zip(imagens_originais, lista_filt):
            mses.append(mean_squared_error(orig, filt))
            psnrs.append(peak_signal_noise_ratio(orig, filt, data_range=255))
            ssims.append(structural_similarity(orig, filt, data_range=255))

        resumo[nome_filtro] = {
            "mse_mean": float(np.mean(mses)),
            "mse_std": float(np.std(mses)),
            "psnr_mean": float(np.mean(psnrs)),
            "psnr_std": float(np.std(psnrs)),
            "ssim_mean": float(np.mean(ssims)),
            "ssim_std": float(np.std(ssims)),
        }

    # Critério principal conforme especificação: maior SSIM médio
    melhor_filtro = max(resumo.keys(), key=lambda k: resumo[k]["ssim_mean"])

    print("\n--- Comparação de Filtros (Média +/- Desvio-Padrão) ---")
    for nome, m in resumo.items():
        print(
            f"  {nome:22s} | MSE: {m['mse_mean']:6.2f} +/- {m['mse_std']:5.2f} "
            f"| PSNR: {m['psnr_mean']:5.2f} +/- {m['psnr_std']:4.2f} dB "
            f"| SSIM: {m['ssim_mean']:.4f} +/- {m['ssim_std']:.4f}"
        )
    print(f"==> Melhor filtro selecionado (critério SSIM): {melhor_filtro}\n")
    return resumo, melhor_filtro


# =============================================================================
# 4. SEGMENTAÇÃO (OTSU + MORFOLOGIA MATEMÁTICA)
# =============================================================================
def segmentar_imagem_unica(img):
    """
    Segmenta o objeto de interesse (fruta) sobre o fundo claro uniforme usando
    limiarização de Otsu invertida, seguida de fechamento e abertura morfológica
    e seleção do maior componente conectado.
    """
    _, mascara = cv2.threshold(
        img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel_close)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel_open)

    # Mantém apenas o maior componente conectado (evita artefatos isolados)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mascara)
    if num_labels > 1:
        maior_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mascara = np.where(labels == maior_label, 255, 0).astype(np.uint8)

    return mascara


def segmentar(imagens):
    """
    Aplica a segmentação por Otsu + morfologia a toda a lista de imagens.
    """
    mascaras = [segmentar_imagem_unica(img) for img in imagens]
    print(f"[4/8] Segmentação concluída ({len(mascaras)} máscaras binárias geradas).")
    return mascaras


# =============================================================================
# 5. EXTRAÇÃO DE DESCRITORES (HOG E MOMENTOS INVARIANTES DE HU)
# =============================================================================
def extrair_hog_unico(img, mascara=None):
    """
    Extrai o descritor HOG da imagem (com fundo zerado pela máscara, se fornecida)
    redimensionada para 64x64 pixels.
    Tamanho do vetor resultante: 1764 características.
    """
    img_proc = cv2.bitwise_and(img, img, mask=mascara) if mascara is not None else img
    img_res = cv2.resize(img_proc, PARAMS_HOG["tamanho"], interpolation=cv2.INTER_AREA)
    vetor = hog(
        img_res,
        orientations=PARAMS_HOG["orientations"],
        pixels_per_cell=PARAMS_HOG["pixels_per_cell"],
        cells_per_block=PARAMS_HOG["cells_per_block"],
        block_norm=PARAMS_HOG["block_norm"],
        feature_vector=True,
    )
    return vetor.astype(np.float64)


def extrair_hu_unico(mascara):
    """
    Extrai os 7 Momentos Invariantes de Hu da máscara binária segmentada,
    aplicando a transformação logarítmica (-sinal(h) * log10(|h|)).
    Tamanho do vetor resultante: 7 características.
    """
    momentos = cv2.moments(mascara)
    hu = cv2.HuMoments(momentos).flatten()
    hu_log = np.zeros_like(hu, dtype=np.float64)
    for i, h in enumerate(hu):
        if h != 0.0:
            hu_log[i] = -np.sign(h) * np.log10(abs(h))
        else:
            hu_log[i] = 0.0
    return hu_log


def extrair_descritores(imagens, mascaras):
    """
    Extrai os vetores de características HOG e Momentos de Hu para todas as imagens.
    Retorna um dicionário {nome_descritor: matriz_X (N x D)}.
    """
    X_hog = np.array([extrair_hog_unico(img, m) for img, m in zip(imagens, mascaras)])
    X_hu = np.array([extrair_hu_unico(m) for m in mascaras])

    descritores = {
        "HOG": X_hog,
        "Hu": X_hu,
    }
    print(
        f"[5/8] Descritores extraídos: HOG {X_hog.shape} | Momentos de Hu {X_hu.shape}."
    )
    return descritores


# =============================================================================
# 6. TREINAMENTO E AVALIAÇÃO DOS CLASSIFICADORES
# =============================================================================
def criar_classificadores():
    """
    Instancia os classificadores clássicos (SVM com kernel RBF e Naive Bayes).
    """
    return {
        "SVM": SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "Naive Bayes": GaussianNB(),
    }


def treinar_classificadores(descritores, rotulos, classes):
    """
    Realiza divisão estratificada 70%/30% (mesmos índices para todos os
    descritores), ajusta StandardScaler somente no treino, treina SVM e
    Naive Bayes e calcula acurácia, precisão, revocação, F1-score e matriz de
    confusão no conjunto de teste.
    """
    indices = np.arange(len(rotulos))
    idx_train, idx_test = train_test_split(
        indices,
        test_size=0.30,
        stratify=rotulos,
        random_state=RANDOM_STATE,
    )

    resultados = {}
    melhor_acc = -1.0
    melhor_combo = None
    melhor_pacote = None

    print("\n--- Resultados da Classificação (Conjunto de Teste: 30%) ---")
    for nome_desc, X in descritores.items():
        X_train, X_test = X[idx_train], X[idx_test]
        y_train, y_test = rotulos[idx_train], rotulos[idx_test]

        # Normalizador ajustado SOMENTE no conjunto de treino
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        for nome_clf, clf in criar_classificadores().items():
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_test_scaled)

            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
            rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
            f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            cm = confusion_matrix(y_test, y_pred)

            chave = f"{nome_desc} + {nome_clf}"
            resultados[chave] = {
                "descritor": nome_desc,
                "classificador": nome_clf,
                "dimensao": int(X.shape[1]),
                "acuracia": acc,
                "precisao": prec,
                "revocacao": rec,
                "f1_score": f1,
                "matriz_confusao": cm.tolist(),
            }

            print(
                f"  {chave:20s} | Acc: {acc*100:6.2f}% | Prec: {prec*100:6.2f}% "
                f"| Rec: {rec*100:6.2f}% | F1: {f1*100:6.2f}%"
            )

            if acc > melhor_acc:
                melhor_acc = acc
                melhor_combo = chave
                melhor_pacote = {
                    "descritor": nome_desc,
                    "classificador_nome": nome_clf,
                    "classificador": clf,
                    "scaler": scaler,
                    "classes": classes,
                    "acuracia_teste": acc,
                }

    print(f"==> Melhor combinação: {melhor_combo} (Acurácia = {melhor_acc*100:.2f}%)\n")
    return resultados, melhor_combo, melhor_pacote, (idx_train, idx_test)


# =============================================================================
# 7. ANÁLISE DO IMPACTO DO RUÍDO E DA FILTRAGEM (SEÇÃO 5)
# =============================================================================
def analisar_impacto_ruido(
    imagens_originais,
    imagens_ruidosas,
    imagens_filtradas_dict,
    melhor_filtro,
    rotulos,
    idx_train,
    idx_test,
    melhor_descritor,
    melhor_classificador,
):
    """
    Avalia a melhor combinação (descritor + classificador) em:
      (a) imagens originais, sem ruído;
      (b) imagens com ruído, sem filtragem;
      (c) imagens com ruído, filtradas com o melhor filtro;
    e adicionalmente nos outros 2 filtros para responder se o maior SSIM
    também levou à melhor classificação.
    """
    cenarios = {
        "Originais (sem ruído)": imagens_originais,
        f"Com ruído (sigma={int(RUIDO_SIGMA)})": imagens_ruidosas,
        f"Filtradas ({melhor_filtro})": imagens_filtradas_dict[melhor_filtro],
    }
    # Adiciona também os demais filtros para análise aprofundada
    for nome_f, imgs_f in imagens_filtradas_dict.items():
        if nome_f != melhor_filtro:
            cenarios[f"Filtradas ({nome_f})"] = imgs_f

    resultados_impacto = {}
    print("--- Análise do Impacto do Ruído e da Filtragem (Seção 5) ---")
    for nome_cenario, imgs in cenarios.items():
        mascaras = [segmentar_imagem_unica(im) for im in imgs]
        if melhor_descritor == "HOG":
            X = np.array([extrair_hog_unico(im, m) for im, m in zip(imgs, mascaras)])
        else:
            X = np.array([extrair_hu_unico(m) for m in mascaras])

        X_train, X_test = X[idx_train], X[idx_test]
        y_train, y_test = rotulos[idx_train], rotulos[idx_test]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        clf = criar_classificadores()[melhor_classificador]
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        resultados_impacto[nome_cenario] = {"acuracia": acc, "f1_score": f1}
        print(f"  {nome_cenario:36s} | Acc: {acc*100:6.2f}% | F1: {f1*100:6.2f}%")

    print()
    return resultados_impacto


# =============================================================================
# 8. GERAÇÃO DAS FIGURAS PARA O RELATÓRIO
# =============================================================================
def gerar_figuras(
    imagens_originais,
    imagens_ruidosas,
    imagens_filtradas_dict,
    mascaras,
    rotulos,
    classes,
    resultados_clf,
    resultados_impacto,
    melhor_filtro,
    dir_saida=DIR_FIGURAS,
):
    """
    Gera e salva todas as figuras em alta resolução (300 DPI) para o relatório IEEE:
      1. fig_ruido_filtros.png: exemplos Original -> Ruído -> 3 Filtros.
      2. fig_segmentacao.png: exemplos de imagem filtrada e máscara Otsu por classe.
      3. fig_matrizes_confusao.png: grade 2x2 com as 4 matrizes de confusão.
      4. fig_acuracia.png: gráfico de barras comparando as 4 combinações.
      5. fig_impacto_ruido.png: comparação (a) Original, (b) Ruído, (c) Filtrada.
    """
    os.makedirs(dir_saida, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "serif"})

    # Seleciona 1 imagem representativa de cada classe
    exemplos_idx = [int(np.where(rotulos == c)[0][0]) for c in range(len(classes))]

    # --- Figura 1: Original vs Ruído vs 3 Filtros (3 classes de exemplo) ---
    idxs_f1 = exemplos_idx[:3]
    colunas = [
        ("Original", imagens_originais),
        (f"Ruído ($\\sigma={int(RUIDO_SIGMA)}$)", imagens_ruidosas),
        ("Média 3×3", imagens_filtradas_dict["Media_3x3"]),
        ("Non-Local Means", imagens_filtradas_dict["Non_Local_Means"]),
        ("Difusão Anisotr.", imagens_filtradas_dict["Difusao_Anisotropica"]),
    ]
    fig, axes = plt.subplots(len(idxs_f1), len(colunas), figsize=(10.5, 6.2))
    for r, idx in enumerate(idxs_f1):
        nome_cls = NOMES_LEGIVEIS.get(classes[rotulos[idx]], classes[rotulos[idx]])
        for c, (titulo, lista) in enumerate(colunas):
            axes[r, c].imshow(lista[idx], cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titulo, fontsize=10, fontweight="bold")
            if c == 0:
                axes[r, c].set_ylabel(nome_cls, fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(dir_saida, "fig_ruido_filtros.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figura 2: Máscaras de Segmentação (Otsu + Morfologia) das 5 classes ---
    imgs_melhor = imagens_filtradas_dict[melhor_filtro]
    fig, axes = plt.subplots(2, len(classes), figsize=(10.5, 4.3))
    for c, idx in enumerate(exemplos_idx):
        nome_cls = NOMES_LEGIVEIS.get(classes[c], classes[c])
        axes[0, c].imshow(imgs_melhor[idx], cmap="gray", vmin=0, vmax=255)
        axes[0, c].set_title(nome_cls, fontsize=10, fontweight="bold")
        axes[0, c].set_xticks([])
        axes[0, c].set_yticks([])

        axes[1, c].imshow(mascaras[idx], cmap="gray", vmin=0, vmax=255)
        axes[1, c].set_xticks([])
        axes[1, c].set_yticks([])
        if c == 0:
            axes[0, c].set_ylabel("Filtrada", fontsize=10, fontweight="bold")
            axes[1, c].set_ylabel("Máscara Otsu", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(dir_saida, "fig_segmentacao.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figura 3: Matrizes de Confusão (2x2) ---
    nomes_curtos = [NOMES_LEGIVEIS.get(c, c) for c in classes]
    chaves = list(resultados_clf.keys())
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.6))
    for ax, chave in zip(axes.flat, chaves):
        cm = np.array(resultados_clf[chave]["matriz_confusao"])
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(
            f"{chave} (Acc: {resultados_clf[chave]['acuracia']*100:.1f}%)",
            fontsize=10,
            fontweight="bold",
        )
        ticks = np.arange(len(nomes_curtos))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(nomes_curtos, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticklabels(nomes_curtos, fontsize=8.5)
        ax.set_xlabel("Classe Prevista", fontsize=9)
        ax.set_ylabel("Classe Real", fontsize=9)
        limiar = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="white" if cm[i, j] > limiar else "black",
                )
    plt.tight_layout()
    plt.savefig(os.path.join(dir_saida, "fig_matrizes_confusao.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figura 4: Gráfico de Barras da Acurácia ---
    plotar_acuracia(resultados_clf, os.path.join(dir_saida, "fig_acuracia.png"))

    # --- Figura 5: Impacto do Ruído e da Filtragem (Seção 5) ---
    chaves_s5 = [
        "Originais (sem ruído)",
        f"Com ruído (sigma={int(RUIDO_SIGMA)})",
        f"Filtradas ({melhor_filtro})",
    ]
    rotulos_s5 = ["(a) Originais\n(sem ruído)", "(b) Com Ruído\n(sem filtragem)", f"(c) Filtradas\n({melhor_filtro.replace('_', ' ')})"]
    accs_s5 = [resultados_impacto[k]["acuracia"] * 100.0 for k in chaves_s5]
    cores_s5 = ["#2b5c8f", "#c44e52", "#4c956c"]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    barras = ax.bar(rotulos_s5, accs_s5, color=cores_s5, edgecolor="black", width=0.52)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Acurácia no Conjunto de Teste (%)", fontweight="bold")
    ax.set_title("Impacto do Ruído e da Filtragem na Classificação", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for barra, val in zip(barras, accs_s5):
        ax.text(
            barra.get_x() + barra.get_width() / 2.0,
            val + 1.8,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(os.path.join(dir_saida, "fig_impacto_ruido.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[7/8] Figuras salvas em '{dir_saida}/'.")


def plotar_acuracia(resultados_clf, caminho_saida=os.path.join(DIR_FIGURAS, "fig_acuracia.png")):
    """
    Plota um gráfico de barras comparando a acurácia de cada combinação de
    descritor e classificador no conjunto de teste, com título, eixos e valores.
    """
    combinacoes = list(resultados_clf.keys())
    acuracias = [resultados_clf[c]["acuracia"] * 100.0 for c in combinacoes]
    cores = ["#1f77b4", "#5fa2ce", "#d95f02", "#fdae6b"]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    barras = ax.bar(combinacoes, acuracias, color=cores[: len(combinacoes)], edgecolor="black", width=0.55)
    ax.set_ylim(0, 112)
    ax.set_xlabel("Combinação (Descritor + Classificador)", fontweight="bold")
    ax.set_ylabel("Acurácia no Conjunto de Teste (%)", fontweight="bold")
    ax.set_title("Comparação de Acurácia entre Descritores e Classificadores", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for barra, val in zip(barras, acuracias):
        ax.text(
            barra.get_x() + barra.get_width() / 2.0,
            val + 1.8,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    plt.tight_layout(h_pad=1.6)
    plt.savefig(caminho_saida, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 9. CLASSIFICAÇÃO DE IMAGEM NOVA (SEÇÃO 4)
# =============================================================================
def classificar_imagem(caminho, caminho_modelo=CAMINHO_MODELO):
    """
    Carrega o modelo salvo (classificador + normalizador + parâmetros da pipeline)
    e classifica uma imagem nova que não participou do treinamento.

    A imagem passa exatamente pelas mesmas etapas do treino:
      Leitura em escala de cinza -> Filtragem (melhor filtro) ->
      Segmentação (Otsu + morfologia) -> Extração do descritor ->
      Normalização (scaler ajustado no treino) -> Predição.
    """
    if not os.path.isfile(caminho):
        raise FileNotFoundError(f"Imagem não encontrada: {caminho}")

    pacote = joblib.load(caminho_modelo)
    img = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Não foi possível ler a imagem: {caminho}")

    # 1. Filtragem com o mesmo filtro e parâmetros do treino
    img_filtrada = aplicar_filtro_unico(img, pacote["melhor_filtro"])

    # 2. Segmentação com os mesmos parâmetros do treino
    mascara = segmentar_imagem_unica(img_filtrada)

    # 3. Extração do descritor escolhido
    if pacote["descritor"] == "HOG":
        vetor = extrair_hog_unico(img_filtrada, mascara)
    else:
        vetor = extrair_hu_unico(mascara)

    # 4. Normalização com o StandardScaler ajustado apenas no treino
    vetor_norm = pacote["scaler"].transform(vetor.reshape(1, -1))

    # 5. Predição sem retreinar o modelo
    clf = pacote["classificador"]
    idx_pred = int(clf.predict(vetor_norm)[0])
    classe_prevista = pacote["classes"][idx_pred]

    confianca = None
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(vetor_norm)[0]
        confianca = float(probs[idx_pred])

    return classe_prevista, confianca


def plotar_imagens_novas(
    resultados_novas,
    dir_novas=DIR_NOVAS,
    caminho_saida=os.path.join(DIR_FIGURAS, "fig_imagens_novas.png"),
):
    """
    Gera uma grade visual 2x5 com as imagens inéditas classificadas por
    classificar_imagem(), exibindo a classe real, a classe prevista e a confiança.
    """
    if not resultados_novas:
        return

    plt.rcParams.update({"font.size": 9.5, "font.family": "serif"})
    n = len(resultados_novas)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.5, 5.2))
    axes = np.atleast_2d(axes)

    for idx, ax in enumerate(axes.flat):
        if idx >= n:
            ax.axis("off")
            continue
        item = resultados_novas[idx]
        arq = os.path.join(dir_novas, item["arquivo"])
        img_bgr = cv2.imread(arq)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Infere classe real pelo prefixo do nome do arquivo
        classe_real_key = item["arquivo"].split("_nova_")[0]
        classe_real = NOMES_LEGIVEIS.get(classe_real_key, classe_real_key)
        classe_prev = item["classe_legivel"]
        conf = item["confianca"] * 100.0 if item["confianca"] is not None else 0.0
        acertou = (classe_real_key == item["classe_prevista"])

        ax.imshow(img_rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        cor = "#1b7837" if acertou else "#c51b2a"
        ax.set_title(
            f"Real: {classe_real}\nPrev: {classe_prev} ({conf:.1f}%)",
            fontsize=8.8,
            fontweight="bold",
            color=cor,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(cor)
            spine.set_linewidth(1.8)

    plt.tight_layout(h_pad=1.6)
    plt.savefig(caminho_saida, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# FUNÇÃO PRINCIPAL (ORQUESTRAÇÃO DA PIPELINE)
# =============================================================================
def main():
    print("=" * 75)
    print("PIPELINE DE CLASSIFICAÇÃO DE IMAGENS - ECOI24 (UNIFEI)")
    print("=" * 75)

    # Etapa 1: Base de dados
    imagens_orig, rotulos, classes, caminhos = carregar_base(DIR_BASE)

    # Etapa 2: Ruído gaussiano
    imagens_ruidosas = aplicar_ruido(imagens_orig, sigma=RUIDO_SIGMA, seed=RANDOM_STATE)

    # Etapa 3: Filtragem e seleção do melhor filtro (MSE, PSNR, SSIM)
    imagens_filtradas_dict = aplicar_filtros(imagens_ruidosas)
    metricas_filtros, melhor_filtro = calcular_metricas(imagens_orig, imagens_filtradas_dict)
    imagens_escolhidas = imagens_filtradas_dict[melhor_filtro]

    # Etapa 4: Segmentação (Otsu + Morfologia)
    mascaras = segmentar(imagens_escolhidas)

    # Etapa 5: Extração de descritores (HOG e Momentos de Hu)
    descritores = extrair_descritores(imagens_escolhidas, mascaras)

    # Etapa 6: Classificação e avaliação
    resultados_clf, melhor_combo, melhor_pacote, (idx_train, idx_test) = (
        treinar_classificadores(descritores, rotulos, classes)
    )

    # Salvamento do modelo treinado e metadados da pipeline
    melhor_pacote["melhor_filtro"] = melhor_filtro
    melhor_pacote["params_filtros"] = PARAMS_FILTROS[melhor_filtro]
    melhor_pacote["params_hog"] = PARAMS_HOG
    joblib.dump(melhor_pacote, CAMINHO_MODELO)
    print(f"[6/8] Melhor modelo ({melhor_combo}) salvo em '{CAMINHO_MODELO}'.\n")

    # Etapa 7: Análise do impacto do ruído e da filtragem (Seção 5)
    resultados_impacto = analisar_impacto_ruido(
        imagens_originais=imagens_orig,
        imagens_ruidosas=imagens_ruidosas,
        imagens_filtradas_dict=imagens_filtradas_dict,
        melhor_filtro=melhor_filtro,
        rotulos=rotulos,
        idx_train=idx_train,
        idx_test=idx_test,
        melhor_descritor=melhor_pacote["descritor"],
        melhor_classificador=melhor_pacote["classificador_nome"],
    )

    # Etapa 8: Figuras para o relatório
    gerar_figuras(
        imagens_originais=imagens_orig,
        imagens_ruidosas=imagens_ruidosas,
        imagens_filtradas_dict=imagens_filtradas_dict,
        mascaras=mascaras,
        rotulos=rotulos,
        classes=classes,
        resultados_clf=resultados_clf,
        resultados_impacto=resultados_impacto,
        melhor_filtro=melhor_filtro,
        dir_saida=DIR_FIGURAS,
    )

    # Teste da função classificar_imagem() em imagens novas (fora da base)
    resultados_novas = []
    if os.path.isdir(DIR_NOVAS):
        arquivos_novos = sorted(glob.glob(os.path.join(DIR_NOVAS, "*.jpg")))
        print("\n--- Classificação de Imagens Novas (fora da base de treino/teste) ---")
        for arq in arquivos_novos:
            pred, conf = classificar_imagem(arq, CAMINHO_MODELO)
            nome_arq = os.path.basename(arq)
            nome_pred = NOMES_LEGIVEIS.get(pred, pred)
            conf_str = f"{conf*100:.2f}%" if conf is not None else "N/A"
            print(f"  {nome_arq:30s} -> Prevista: {nome_pred:10s} (confiança: {conf_str})")
            resultados_novas.append({
                "arquivo": nome_arq,
                "classe_prevista": pred,
                "classe_legivel": nome_pred,
                "confianca": conf,
            })
        plotar_imagens_novas(resultados_novas)

    # Salva todas as métricas numéricas em JSON para referência exata no relatório
    resumo_completo = {
        "base": {
            "total_imagens": len(imagens_orig),
            "classes": classes,
            "imagens_por_classe": int(len(imagens_orig) // len(classes)),
            "resolucao": list(imagens_orig[0].shape),
            "treino": int(len(idx_train)),
            "teste": int(len(idx_test)),
        },
        "ruido": {"tipo": "Gaussiano", "media": 0.0, "sigma": RUIDO_SIGMA},
        "filtros": metricas_filtros,
        "melhor_filtro": melhor_filtro,
        "classificacao": resultados_clf,
        "melhor_combinacao": melhor_combo,
        "impacto_ruido": resultados_impacto,
        "imagens_novas": resultados_novas,
    }
    with open(CAMINHO_JSON, "w", encoding="utf-8") as fp:
        json.dump(resumo_completo, fp, indent=2, ensure_ascii=False)

    print(f"\n[8/8] Pipeline finalizada com sucesso! Métricas salvas em '{CAMINHO_JSON}'.")


if __name__ == "__main__":
    main()
