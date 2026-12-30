#  ADT_MEB_Python

Projeto em **Python** para processamento e análise de dados de **topografia dinâmica absoluta (ADT)**, com foco em aplicações oceanográficas e estudo do nível do mar.

Este repositório reúne scripts e rotinas para leitura, manipulação, extração e análise de dados, permitindo avaliar variações espaciais e temporais da ADT.

---

##  Objetivos do Projeto

- Processar dados de **ADT**
- Realizar análises temporais e espaciais
- Extrair séries temporais em pontos específicos
- Gerar mapas e gráficos para estudos oceanográficos
- Automatizar rotinas de tratamento de dados

---

##  Estrutura do Repositório

Os scripts disponíveis são:

- `analise_estatistica_2d.py`: calcula estatísticas espaciais da ADT e gera mapas.
- `series_temporais_12_pontos.py`: gera séries temporais e tendências para 12 pontos.
- `series_temporais_12_pontos_estatisticas.py`: agrega as séries dos 12 pontos e calcula estatísticas gerais.
- `series_temporais_12_pontos_filtradas.py`: aplica um filtro de três passadas e analisa a série filtrada.
- `series_temporais_12_pontos_filtradas_com_dados.py`: compara os dados originais com a série filtrada.
- `series_temporais_12_pontos_r2.py`: gera séries temporais com tendência e coeficiente de determinação.
- `analise_fft_12_pontos.py`: gera os espectros FFT individuais de cada ponto e a figura agrupada dos 12 pontos.
- `analise_ondaletas_12_pontos.py`: executa análise tempo-frequência por ondaletas (CWT com ondaleta analítica de Morse e cone de influência) no modelo visual `parula` (referência MATLAB).
- `analise_ondaletas_12_pontos_v1.py`: versão anterior do modelo visual das figuras de ondaletas (paleta `turbo`, sombreamento fora do cone de influência e grade horizontal).
- `gerar_adt_regiao_periodo.py`: conversão em Python do script MATLAB `prog_02_adt_regiao_periodo.m`, usada para gerar o arquivo `.mat`.

Os oito scripts de análise usam `adt_11y_sel.mat` por padrão. O arquivo pode ser informado como primeiro argumento:

```bash
python analise_estatistica_2d.py caminho/para/adt_11y_sel.mat
```

---

##  Origem dos dados

O arquivo `adt_11y_sel.mat` é gerado pelo script MATLAB `prog_02_adt_regiao_periodo.m`, disponível no repositório em MATLAB. Ele seleciona uma região e um período do produto de nível do mar do **Copernicus Marine Service**.

O arquivo NetCDF de origem incluído neste repositório é:

```text
cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_1746034247974.nc
```

O script `gerar_adt_regiao_periodo.py` é o equivalente em Python. Ele lê o NetCDF, seleciona a região e o período definidos no script MATLAB e grava `adt_11y_sel.mat` no formato MATLAB v7.3:

```bash
python gerar_adt_regiao_periodo.py
```

Para usar outros arquivos ou parâmetros:

```bash
python gerar_adt_regiao_periodo.py --entrada entrada.nc --saida saida.mat
```

---

##  Requisitos

Recomenda-se utilizar Python **3.8+**.

Dependências utilizadas pelos scripts:

- `numpy`
- `h5py`
- `matplotlib`
- `cartopy`
- `pandas`
- `scipy`

---

##  Instalação

Clone o repositório:

```bash
git clone https://github.com/hugopl1991/ADT_MEB_python.git
cd ADT_MEB_python
python -m pip install -r requirements.txt
```

---

##  Exemplos de execução

Os comandos abaixo usam o arquivo `adt_11y_sel.mat` localizado na pasta do script:

```bash
python analise_estatistica_2d.py
python series_temporais_12_pontos.py
python series_temporais_12_pontos_estatisticas.py
python series_temporais_12_pontos_filtradas.py
python series_temporais_12_pontos_filtradas_com_dados.py
python series_temporais_12_pontos_r2.py
python analise_fft_12_pontos.py
python analise_ondaletas_12_pontos.py
python analise_ondaletas_12_pontos_v1.py
```

Os scripts também aceitam o caminho do arquivo `.mat` como primeiro argumento.

---

##  Exemplo de resultado

![Séries temporais da ADT em 12 pontos](adt_serie_temporal_12_pontos_final.png)

---

##  Licença

Este projeto está licenciado sob a [Licença MIT](LICENSE).
