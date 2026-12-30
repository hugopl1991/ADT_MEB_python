import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
})


ARQUIVO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "adt_11y_sel.mat"
SAIDA = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent
FIGS_INDIVIDUAIS = SAIDA / "figs_fft"
DIAS_POR_ANO = 365.25

PONTOS = [
    ("AP-01", 3.8125, -51.0625),
    ("AP-02", 1.704127, -49.859644),
    ("PA-03", 0.420762, -49.510942),
    ("PA-04", -0.6875, -46.6875),
    ("MA-05", -1.3125, -45.3125),
    ("MA-06", -2.4375, -44.3125),
    ("PI-07", -2.6875, -41.8125),
    ("PI-08", -2.8125, -41.3125),
    ("CE-09", -2.8125, -40.3125),
    ("CE-10", -3.6875, -38.5625),
    ("RN-11", -4.8125, -37.1875),
    ("RN-12", -5.4375, -35.1875),
]


def carregar_dados():
    with h5py.File(ARQUIVO, "r") as dados:
        lon = np.asarray(dados["lon_sel"]).squeeze()
        lat = np.asarray(dados["lat_sel"]).squeeze()
        adt = np.asarray(dados["topog_sel"])

    if adt.shape[-1] != 11322:
        adt = np.transpose(adt)
    return lon, lat, adt


def selecionar_series(lon, lat, adt):
    lon_min, lat_min = lon.min(), lat.min()
    dlon = lon[1] - lon[0]
    dlat = lat[1] - lat[0]
    series = []

    for codigo, latitude, longitude in PONTOS:
        ind_lon = int(np.floor((longitude - lon_min) / dlon))
        ind_lat = int(np.floor((latitude - lat_min) / dlat))
        series.append((codigo, adt[ind_lon, ind_lat, :].squeeze()))

    return series


def calcular_fft(serie):
    serie = np.asarray(serie, dtype=np.float64)
    serie = serie - np.nanmean(serie)
    indices = np.arange(len(serie))
    validos = ~np.isnan(serie)
    serie = np.interp(indices, indices[validos], serie[validos])

    n2 = len(serie) // 2
    transformada = np.fft.fft(serie)
    amplitudes = np.abs(transformada[1:n2 + 1]) / n2
    periodos_dias = len(serie) / np.arange(1, n2 + 1)
    periodos_anos = periodos_dias / DIAS_POR_ANO
    return periodos_anos, amplitudes


def configurar_eixo(ax, ultimo_ponto=False):
    ax.set_xlim(1, 31)
    ax.set_ylim(0, 0.07)
    ax.set_xticks(np.arange(1, 32))
    ax.grid(True)
    ax.tick_params(axis="both", labelsize=9)
    if ultimo_ponto:
        ax.set_xlabel("Período (anos)", fontsize=11, fontweight="bold")
        ax.set_xticklabels([
            "1", "", "", "", "", "", "7", "", "", "", "", "", "13",
            "", "", "", "", "", "19", "", "", "", "", "", "25",
            "", "", "", "", "", "31",
        ])
    else:
        ax.set_xticklabels([])


def gerar_figura_individual(codigo, periodos, amplitudes):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(periodos, amplitudes, width=0.8, linewidth=0.8)
    ax.set_title(f"Espectro de Fourier (FFT) - TDA - {codigo}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Período (anos)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Amplitude (m)", fontsize=11, fontweight="bold")
    ax.set_xlim(1, 31)
    ax.set_ylim(0, 0.07)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(FIGS_INDIVIDUAIS / f"fft_{codigo}_tda.png", dpi=300)
    plt.close(fig)


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    FIGS_INDIVIDUAIS.mkdir(parents=True, exist_ok=True)
    lon, lat, adt = carregar_dados()

    fig, eixos = plt.subplots(3, 4, figsize=(16, 10), constrained_layout=True)
    eixos = eixos.flatten()
    resultados = []

    for indice, (codigo, serie) in enumerate(selecionar_series(lon, lat, adt)):
        periodos, amplitudes = calcular_fft(serie)
        resultados.append((codigo, periodos, amplitudes))
        gerar_figura_individual(codigo, periodos, amplitudes)

        ax = eixos[indice]
        ax.bar(periodos, amplitudes, width=0.8, linewidth=0.8)
        ax.set_title(f"{codigo}", fontsize=12, fontweight="bold")
        configurar_eixo(ax, ultimo_ponto=indice >= 8)
        if indice % 4 == 0:
            ax.set_ylabel("Amplitude (m)", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Espectro de Fourier (FFT) das Séries de TDA - 12 pontos (1993-2023)",
        fontsize=16,
        fontweight="bold",
    )
    fig.savefig(SAIDA / "fft_12_pontos_tda.png", dpi=300)
    plt.close(fig)

    print(f"Figuras individuais: {FIGS_INDIVIDUAIS}")
    print(f"Figura agrupada: {SAIDA / 'fft_12_pontos_tda.png'}")


if __name__ == "__main__":
    main()
