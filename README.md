# Classificação de frutas sob ruído gaussiano

Pipeline de visão computacional clássica para classificar maçã, banana, kiwi, pera e morango em imagens do Fruits-360. Trabalho em equipe da disciplina ECOI24 — Computação Gráfica e Processamento Digital de Imagens, UNIFEI, Campus Itabira.

| Maçã | Banana | Kiwi | Pera | Morango |
| --- | --- | --- | --- | --- |
| ![Maçã](exemplos_base/Apple_Red_1/0_100.jpg) | ![Banana](exemplos_base/Banana_1/0_100.jpg) | ![Kiwi](exemplos_base/Kiwi_1/0_100.jpg) | ![Pera](exemplos_base/Pear_1/0_100.jpg) | ![Morango](exemplos_base/Strawberry_1/0_100.jpg) |

## Resultados

O experimento usou 300 imagens balanceadas em cinco classes, com divisão estratificada de 210 para treino e 90 para teste. A equipe comparou três filtros usando MSE, PSNR e SSIM, segmentou as frutas com Otsu e operações morfológicas e comparou descritores HOG e momentos de Hu com SVM e Naive Bayes Gaussiano.

| Cenário | Acurácia com HOG + SVM |
| --- | ---: |
| Imagens originais | 97,78% (88/90) |
| Ruído gaussiano (σ = 20), sem filtragem | 93,33% (84/90) |
| Após filtragem Non-Local Means | 97,78% (88/90) |
| Amostra de imagens inéditas do Fruits-360 | 90,00% (9/10) |

O Non-Local Means obteve SSIM médio de 0,8402 e PSNR médio de 28,24 dB no experimento de restauração. Os resultados são restritos às classes e às condições de captura do Fruits-360. A equipe usou o mesmo conjunto de 90 imagens para comparar e selecionar os modelos. A amostra inédita de 10 imagens fornece uma verificação adicional de pequena escala. Consulte o [relatório técnico](relatorio.pdf) para ver as matrizes de confusão, as métricas por configuração e o protocolo experimental.

## Executar a demonstração

Na raiz do repositório, com Python 3.13 e um ambiente virtual ativo:

```sh
python -m pip install -r requirements.txt
python -c "from pipeline_pdi import classificar_imagem; print(classificar_imagem('imagens_novas/Banana_1_nova_1.jpg'))"
```

A função devolve a classe prevista e, quando disponível, a probabilidade estimada pelo modelo. Use arquivos Joblib de origem confiável. O modelo incluído foi serializado com scikit-learn 1.8.0.

## Treinar e avaliar

1. Baixe o [Fruits-360 100×100](https://github.com/fruits-360/fruits-360-100x100).
2. Selecione 60 imagens da divisão oficial `Training` para cada uma das cinco classes e coloque-as em `dataset/Apple_Red_1/`, `dataset/Banana_1/`, `dataset/Kiwi_1/`, `dataset/Pear_1/` e `dataset/Strawberry_1/`. Uma nova seleção de imagens pode produzir números diferentes dos publicados.
3. Na raiz do repositório, execute `python pipeline_pdi.py`. O script atualiza `modelo_pdi.joblib` e gera gráficos em `figuras/` e métricas em `resultados_metricas.json`.

`exemplos_base/` contém imagens ilustrativas e `imagens_novas/` contém duas imagens por classe da divisão oficial `Test`. Consulte o [registro da base](LINK_BASE_DE_DADOS.txt) para detalhes.

## Autoria e dados

Projeto acadêmico de Iago Vieira Vilela, Lucas Assunção Zanon, Pedro Fernandes Aguiar e Robson Dias Carvalho Soares.

As imagens de exemplo são do [Fruits-360](https://github.com/fruits-360/fruits-360-100x100), de Horea Mureșan e Mihai Oltean, sob [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
