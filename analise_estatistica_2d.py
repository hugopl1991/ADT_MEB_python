import numpy as np
import h5py
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os
import sys
from pathlib import Path

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
})

ARQUIVO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "adt_11y_sel.mat"

# Abrir arquivo .mat v7.3
with h5py.File(ARQUIVO, "r") as f:
    print("Variáveis disponíveis:", list(f.keys()))
    adt_raw = np.array(f['topog_sel'])
    lon = np.array(f['lon_sel']).squeeze()
    lat = np.array(f['lat_sel']).squeeze()

# Corrigir ordem das dimensões para (lon, lat, tempo)
if adt_raw.shape[0] == lon.size and adt_raw.shape[1] == lat.size:
    adt = adt_raw
elif adt_raw.shape[-1] == lon.size and adt_raw.shape[-2] == lat.size:
    adt = np.transpose(adt_raw, (2, 1, 0))
else:
    adt = np.transpose(adt_raw, (1, 0, 2))

nulon, nulat, nutime = adt.shape
assert nulon == lon.size and nulat == lat.size

# Grade de coordenadas
LON, LAT = np.meshgrid(lon, lat, indexing='xy')

# Intervalo de tempo
t = np.arange(nutime, dtype=float)

# Pré-alocação
adt_media = np.full((nulon, nulat), np.nan)
adt_despa = np.full((nulon, nulat), np.nan)
adt_coef = np.full((nulon, nulat), np.nan)
adt_intercept = np.full((nulon, nulat), np.nan)
adt_rmse = np.full((nulon, nulat), np.nan)

# Loop por ponto (lon, lat)
for i in range(nulon):
    for j in range(nulat):
        serie = adt[i, j, :]
        mask = ~np.isnan(serie)
        if mask.sum() < 2:
            continue

        adt_media[i, j] = np.nanmean(serie)
        adt_despa[i, j] = np.nanstd(serie)

        try:
            if np.allclose(serie[mask], serie[mask][0]):
                adt_coef[i, j] = 0.0
                adt_intercept[i, j] = serie[mask][0]
                adt_rmse[i, j] = 0.0
            else:
                p = np.polyfit(t[mask], serie[mask], 1)
                y_est = np.polyval(p, t[mask])
                res = serie[mask] - y_est
                rmse = np.sqrt(np.nanmean(res**2))

                adt_coef[i, j] = p[0]
                adt_intercept[i, j] = p[1]
                adt_rmse[i, j] = rmse
        except np.linalg.LinAlgError:
            adt_coef[i, j] = np.nan
            adt_intercept[i, j] = np.nan
            adt_rmse[i, j] = np.nan

# Tendência anual em m/século
td = adt_coef * 365.0 * 100.0
td1 = adt_coef * 365.0 * 1000.0
meantd = np.nanmean(td)
stdtd = np.nanstd(td)
print("Tendência média (m/século):", meantd)
print("Desvio padrão da tendência:", stdtd)

# Função auxiliar para plotar
def plot_map(z_lonlat, levels, titulo, fname, cbar_ticks, clim=None, cmap='viridis', pontos=None,
             ax=None, show_title=True):
    z_latlon = z_lonlat.T
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8), subplot_kw={'projection': ccrs.Mercator()})
    else:
        ax.set_aspect("auto")
    ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())
    cont = ax.contourf(LON, LAT, z_latlon, levels=levels, transform=ccrs.PlateCarree(),
                       cmap=cmap, extend='both')
    if clim is not None:
        cont.set_clim(*clim)
    ax.add_feature(cfeature.LAND, facecolor='0.85', zorder=2)
    ax.coastlines(resolution='10m', linewidth=0.8, color='black', zorder=3)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 9, "weight": "bold"}
    gl.ylabel_style = {"size": 9, "weight": "bold"}
    cb = plt.colorbar(cont, ax=ax, orientation='vertical', ticks=cbar_ticks, shrink=0.82,
                      pad=0.025)
    cb.set_label(titulo, fontsize=11, fontweight='bold')
    cb.ax.tick_params(labelsize=9)
    if show_title:
        ax.set_title(titulo, fontsize=14, fontweight='bold')

    # Adicionar pontos se fornecidos
    if pontos is not None:
        lon_pts, lat_pts = zip(*pontos)
        ax.scatter(lon_pts, lat_pts, color='black', marker='o', s=40,
                   transform=ccrs.PlateCarree(), zorder=4, label='Pontos selecionados')
        ax.legend(loc='lower left')

    if fig is not None:
        plt.savefig(fname, dpi=400, bbox_inches='tight')
        plt.close(fig)
    return cont

# Pasta de saída
os.makedirs("figs_estat", exist_ok=True)

# Mapas (ajuste os níveis conforme sua escala)
plot_map(adt_media, np.arange(0.4, 0.71, 0.01),
         "TDA (m) - média", "figs_estat/adt_93a23_sel_media_dias.png",
         np.arange(0.4, 0.71, 0.05), clim=(0.4, 0.7))

plot_map(adt_despa, np.arange(0.0, 0.151, 0.01),
         "TDA (m) - desvio padrão", "figs_estat/adt_93a23_sel_despa_dias.png",
         np.arange(0.0, 0.151, 0.05), clim=(0.0, 0.15))

plot_map(adt_rmse, np.arange(0.0, 0.151, 0.01),
         "Erro Quadrático Médio da Regressão (m)", "figs_estat/adt_93a23_sel_rmse.png",
         np.arange(0.0, 0.151, 0.05), clim=(0.0, 0.15))

# Tendência com pontos
pontos = [
    (-51.0625, 3.8125),
    (-49.859644,  1.704127), #(-49.9375, 0.6875),
    (-49.510942, 0.420762), #(-48.3125, -0.5625),
    (-46.6875, -0.6875),
    (-45.3125, -1.3125),
    (-44.3125, -2.4375),
    (-41.8125, -2.6875),
    (-41.3125, -2.8125),
    (-40.3125, -2.8125),
    (-38.5625, -3.6875),
    (-37.1875, -4.8125),
    (-35.1875, -5.4375)
]

plot_map(td, np.arange(-0.10, 0.701, 0.05),
         "Tendência da TDA (m/século)", "figs_estat/adt_93a23_sel_tendencia.png",
         np.arange(-0.10, 0.701, 0.20), clim=(-0.10, 0.70), pontos=pontos)

plot_map(td1, np.arange(0.0, 7.01, 0.5),
         "Tendência da TDA (mm/ano)", "figs_estat/adt_93a23_sel_tendencia2.png",
         np.arange(0.0, 7.01, 1.0), clim=(0.0, 7.0), pontos=pontos)

# Figura agrupada na mesma ordem dos mapas apresentados no artigo:
# média, desvio padrão, tendência e RMSE.
fig, axs = plt.subplots(
    2, 2, figsize=(18, 13), subplot_kw={'projection': ccrs.Mercator()},
    constrained_layout=True,
)
fig.suptitle("Análise Estatística da TDA - 1993 a 2023", fontsize=18,
             fontweight="bold")

plot_map(
    adt_media, np.arange(0.4, 0.71, 0.01),
    "TDA (m) - média", None, np.arange(0.4, 0.71, 0.05),
    clim=(0.4, 0.7), ax=axs[0, 0],
)
plot_map(
    adt_despa, np.arange(0.0, 0.151, 0.01),
    "TDA (m) - desvio padrão", None, np.arange(0.0, 0.151, 0.05),
    clim=(0.0, 0.15), ax=axs[0, 1],
)
plot_map(
    td, np.arange(-0.10, 0.701, 0.05),
    "Tendência da TDA (m/século)", None, np.arange(-0.10, 0.701, 0.20),
    clim=(-0.10, 0.70), pontos=pontos, ax=axs[1, 0],
)
plot_map(
    adt_rmse, np.arange(0.0, 0.151, 0.01),
    "Erro Quadrático Médio da Regressão (m)", None,
    np.arange(0.0, 0.151, 0.05), clim=(0.0, 0.15), ax=axs[1, 1],
)

for ax in axs.flat:
    ax.set_title(ax.get_title(), fontsize=14, fontweight="bold")

fig.savefig("figs_estat/adt_93a23_sel_4_estatisticas.png", dpi=400,
            bbox_inches="tight")
plt.close(fig)