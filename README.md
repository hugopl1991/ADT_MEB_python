# 🌊 ADT_MEB_Python

Projeto em **Python** para processamento e análise de dados de **ADT (Absolute Dynamic Topography)**, com foco em aplicações oceanográficas e estudo do nível do mar.

Este repositório reúne scripts e rotinas para leitura, manipulação, extração e análise de dados (ex: arquivos `.mat`, NetCDF ou similares), permitindo avaliar variações espaciais e temporais da topografia dinâmica absoluta.

---

## 📌 Objetivos do Projeto

- Processar dados de **ADT**
- Realizar análises temporais e espaciais
- Extrair séries temporais em pontos específicos
- Gerar mapas e gráficos para estudos oceanográficos
- Automatizar rotinas de tratamento de dados

---

## 🗂 Estrutura do Repositório

Os scripts disponíveis são:

- `analise_estatistica_2d.py`: calcula estatísticas espaciais da TDA e gera mapas.
- `series_temporais_12_pontos.py`: gera séries temporais e tendências para 12 pontos.
- `series_temporais_12_pontos_estatisticas.py`: agrega as séries dos 12 pontos e calcula estatísticas gerais.
- `series_temporais_12_pontos_filtradas.py`: aplica um filtro de três passadas e analisa a série filtrada.
- `series_temporais_12_pontos_filtradas_com_dados.py`: compara os dados originais com a série filtrada.
- `series_temporais_12_pontos_r2.py`: gera séries temporais com tendência e coeficiente de determinação.

Os scripts esperam um arquivo MATLAB v7.3 (`adt_11y_sel.mat`) no caminho configurado no próprio código.

---

## ⚙️ Requisitos

Recomenda-se utilizar Python **3.8+**.

Dependências utilizadas pelos scripts:

- `numpy`
- `h5py`
- `matplotlib`
- `cartopy`
- `pandas`
- `scipy`

---

## 📦 Instalação

Clone o repositório:

```bash
git clone https://github.com/hugopl1991/ADT_MEB_python.git
cd ADT_MEB_python
python -m pip install -r requirements.txt
```

---

## 📄 Licença

Este projeto está licenciado sob a [Licença MIT](LICENSE).
