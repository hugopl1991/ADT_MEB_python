import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from scipy.stats import linregress
import h5py
import sys
from pathlib import Path

ARQUIVO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "adt_11y_sel.mat"

# Abrir arquivo .mat v7.3
with h5py.File(ARQUIVO, "r") as f:
    lon = np.array(f['lon_sel']).squeeze()
    lat = np.array(f['lat_sel']).squeeze()
    adt = np.array(f['topog_sel'])  # deve ser (lon, lat, tempo)

# Garantir que tempo está na última dimensão
if adt.shape[-1] != 11322:
    adt = np.transpose(adt)

nutime = adt.shape[2]
datas = pd.date_range(start='1993-01-01', periods=nutime, freq='D')

# Lista dos 12 pontos (Código, Longitude, Latitude)
pontos = [
    ("AP-01", -51.0625, 3.8125),
    ("AP-02", -49.859644, 1.704127),
    ("PA-03", -49.510942, 0.420762),
    ("PA-04", -46.6875, -0.6875),
    ("MA-05", -45.3125, -1.3125),
    ("MA-06", -44.3125, -2.4375),
    ("PI-07", -41.8125, -2.6875),
    ("PI-08", -41.3125, -2.8125),
    ("CE-09", -40.3125, -2.8125),
    ("CE-10", -38.5625, -3.6875),
    ("RN-11", -37.1875, -4.8125),
    ("RN-12", -35.1875, -5.4375),
]

lonmin, lonmax = lon.min(), lon.max()
latmin, latmax = lat.min(), lat.max()
dlon = lon[1] - lon[0]
dlat = lat[1] - lat[0]

# Listas para armazenar slopes e séries
slopes = []
altim_all = []

# Criar figura com 12 subplots (3 linhas x 4 colunas)
fig, axs = plt.subplots(3, 4, figsize=(24, 14))
axs = axs.flatten()

for i, (codigo, lonsel, latsel) in enumerate(pontos):
    indlonsel = int(np.floor((lonsel - lonmin) / dlon))
    indlatsel = int(np.floor((latsel - latmin) / dlat))

    altim1d = adt[indlonsel, indlatsel, :].squeeze()
    altim_all.append(altim1d)

    dias = np.arange(nutime)

    # Ajuste linear + correlação
    slope, intercept, r_value, p_value, std_err = linregress(dias, altim1d)
    slopes.append(slope)
    altim_pol = intercept + slope * dias

    # R²
    R2 = r_value**2

    ax = axs[i]
    ax.plot(datas, altim1d, color='blue', linewidth=1.5)
    ax.plot(datas, altim_pol, color='red', linestyle='--', linewidth=2)

    ax.grid(alpha=0.3)
    ax.set_ylim([0.2, 1.2])
    ax.set_xlim([datas[0], datas[-1]])
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.tick_params(axis='x', rotation=45, labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    ax.set_xlabel('Ano', fontsize=12, fontweight='bold')
    ax.set_ylabel('TDA (m)', fontsize=12, fontweight='bold')

    titulo = f"TDA - {codigo}"
    ax.set_title(titulo, fontsize=13, fontweight='bold', pad=12)

    # Texto dentro do gráfico
    ax.text(
        datas[int(nutime*0.70)],
        altim1d.min() + 0.05,
        f"Tend: {slope*365*1000:.3f} mm/ano", #\nr = {r_value:.3f}",
        fontsize=10,
        color='red',
        fontweight='bold'
    )

    # Legenda com R²
    ax.legend(
        ["Dados", f"Tendência (R² = {R2:.3f})"],
        fontsize=10,
        loc='upper left'
    )

# Converter lista em array
altim_all = np.array(altim_all)
slopes = np.array(slopes)

# Slope da média
altim_mean = np.mean(altim_all, axis=0)
slope_mean, intercept_mean, r_mean, p_mean, slope_mean_stderr = linregress(dias, altim_mean)

# Impressão no terminal
print("\n===== RESULTADOS GERAIS =====")
print(f"Média dos slopes individuais: {np.mean(slopes)*365*1000:.3f} mm/ano")
print(f"Desvio padrão dos slopes individuais: {np.std(slopes)*365*1000:.3f} mm/ano")

print(f"\nSlope da série média: {slope_mean*365*1000:.3f} mm/ano")
print(f"Desvio padrão do slope da média (erro padrão): {slope_mean_stderr*365*1000:.3f} mm/ano")
print("==============================\n")

# Título geral
fig.suptitle("Séries temporais de TDA - 1993 a 2023 (12 pontos)",
             fontsize=18, fontweight='bold')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('adt_serie_temporal_12_pontos_final1.png', dpi=300)
plt.show()