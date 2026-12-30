import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
from scipy.special import gammaln
from scipy.stats import linregress
import h5py
import os
import sys
from pathlib import Path

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
})

ARQUIVO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "adt_11y_sel.mat"

DIAS_POR_ANO = 365.25  # Equivalente a 8766 horas/ano (365.25 * 24)
DIAS_POR_SECULO = 365.25 * 100.0
PERIODO_MIN_ANOS = 10**-2.2
PERIODO_MAX_ANOS = 12.0

# -------------------------------------------------------------
# 1. Paleta parula (equivalente ao padrão do MATLAB)
# -------------------------------------------------------------
PARULA_CORES = [
    (0.2422, 0.1504, 0.6603), (0.2504, 0.1650, 0.7076), (0.2578, 0.1818, 0.7511),
    (0.2647, 0.1978, 0.7952), (0.2706, 0.2147, 0.8364), (0.2751, 0.2342, 0.8710),
    (0.2783, 0.2559, 0.8991), (0.2803, 0.2782, 0.9221), (0.2813, 0.3006, 0.9414),
    (0.2810, 0.3228, 0.9579), (0.2795, 0.3447, 0.9717), (0.2760, 0.3667, 0.9829),
    (0.2699, 0.3892, 0.9906), (0.2586, 0.4130, 0.9952), (0.2440, 0.4358, 0.9988),
    (0.2206, 0.4603, 0.9973), (0.1963, 0.4847, 0.9892), (0.1834, 0.5074, 0.9798),
    (0.1786, 0.5289, 0.9682), (0.1764, 0.5499, 0.9520), (0.1687, 0.5703, 0.9359),
    (0.1540, 0.5902, 0.9218), (0.1460, 0.6091, 0.9079), (0.1380, 0.6276, 0.8973),
    (0.1248, 0.6459, 0.8883), (0.1113, 0.6635, 0.8763), (0.0952, 0.6798, 0.8598),
    (0.0689, 0.6948, 0.8394), (0.0297, 0.7082, 0.8163), (0.0036, 0.7203, 0.7917),
    (0.0067, 0.7312, 0.7660), (0.0433, 0.7411, 0.7394), (0.0964, 0.7500, 0.7120),
    (0.1408, 0.7584, 0.6842), (0.1717, 0.7670, 0.6554), (0.1938, 0.7758, 0.6251),
    (0.2161, 0.7843, 0.5923), (0.2470, 0.7918, 0.5567), (0.2906, 0.7973, 0.5188),
    (0.3406, 0.8008, 0.4789), (0.3909, 0.8029, 0.4354), (0.4456, 0.8024, 0.3909),
    (0.5044, 0.7993, 0.3480), (0.5616, 0.7942, 0.3045), (0.6174, 0.7876, 0.2612),
    (0.6720, 0.7793, 0.2227), (0.7242, 0.7698, 0.1910), (0.7738, 0.7598, 0.1646),
    (0.8203, 0.7498, 0.1535), (0.8634, 0.7406, 0.1596), (0.9035, 0.7330, 0.1774),
    (0.9393, 0.7288, 0.2100), (0.9728, 0.7298, 0.2394), (0.9956, 0.7434, 0.2371),
    (0.9970, 0.7659, 0.2199), (0.9952, 0.7893, 0.2028), (0.9892, 0.8136, 0.1885),
    (0.9786, 0.8386, 0.1766), (0.9676, 0.8639, 0.1643), (0.9610, 0.8890, 0.1537),
    (0.9597, 0.9135, 0.1423), (0.9628, 0.9373, 0.1265), (0.9691, 0.9606, 0.1064),
    (0.9769, 0.9839, 0.0805),
]
CMAP_PARULA = LinearSegmentedColormap.from_list("parula", PARULA_CORES)


# -------------------------------------------------------------
# 2. Função da CWT com ondaleta analítica de Morse (equivalente ao MATLAB)
# -------------------------------------------------------------
def cwt_morse(sinal, fs=1.0, gamma=3.0, time_bandwidth=60.0, vozes_por_oitava=10):
    x = np.asarray(sinal, dtype=np.float64)
    nans = np.isnan(x)
    if np.any(nans):
        idx = np.arange(len(x))
        x = x.copy()
        x[nans] = np.interp(idx[nans], idx[~nans], x[~nans])

    n = len(x)
    dt = 1.0 / fs
    x_proc = x - np.mean(x)

    beta = time_bandwidth / gamma
    omega_peak = (beta / gamma) ** (1.0 / gamma)

    # Desvio-padrão temporal exato da ondaleta de Morse (para o COI)
    r0 = (2.0 * beta + 1.0) / gamma
    ln_g0 = gammaln(r0)

    def razao_momento(m):
        rm = (2.0 * beta + m + 1.0) / gamma
        return float(np.exp(-(m / gamma) * np.log(2.0) + gammaln(rm) - ln_g0))

    sigma_t = np.sqrt(
        (beta**2) * razao_momento(-2.0)
        - 2.0 * beta * gamma * razao_momento(gamma - 2.0)
        + (gamma**2) * razao_momento(2.0 * gamma - 2.0)
    )

    # Extensão simétrica nas bordas (equivalente ao ExtendSignal do MATLAB)
    pad = min(n - 1, n // 2)
    x_pad = np.pad(x_proc, pad, mode="reflect")
    n_pad = len(x_pad)

    omega = 2.0 * np.pi * np.fft.fftfreq(n_pad, d=dt)
    pos = omega > 0.0
    omega_pos = omega[pos]
    x_fft = np.fft.fft(x_pad)

    # Grade logarítmica de períodos (da frequência de Nyquist até metade da série)
    periodo_min = 2.0 * dt
    periodo_max = max(PERIODO_MAX_ANOS * DIAS_POR_ANO, 0.5 * n * dt)
    n_oitavas = np.log2(periodo_max / periodo_min)
    n_escalas = int(np.ceil(n_oitavas * vozes_por_oitava)) + 1

    periodos = periodo_min * (2.0 ** (np.arange(n_escalas) / vozes_por_oitava))
    escalas = (omega_peak * periodos) / (2.0 * np.pi)

    # Normalização L1 (amplitude da CWT diretamente em metros)
    log_norm = np.log(2.0) + (beta / gamma) * (1.0 + np.log(gamma / beta))

    coefs = np.empty((n_escalas, n), dtype=np.complex128)
    w_hat = np.zeros(n_pad, dtype=np.complex128)

    for idx, escala in enumerate(escalas):
        sw = escala * omega_pos
        log_psi = log_norm + beta * np.log(sw) - np.power(sw, gamma)
        psi_pos = np.where(log_psi > -700.0, np.exp(np.maximum(log_psi, -700.0)), 0.0)

        w_hat.fill(0.0)
        w_hat[pos] = x_fft[pos] * psi_pos
        w_pad = np.fft.ifft(w_hat)
        coefs[idx, :] = w_pad[pad : pad + n]

    # Cone de influência (COI) em período
    dist_borda = np.minimum(np.arange(n) + 1.0, n - np.arange(n)) * dt
    coi_periodos = (2.0 * np.pi / omega_peak) * dist_borda / (np.sqrt(2.0) * sigma_t)

    return coefs, periodos, coi_periodos


# -------------------------------------------------------------
# 3. Carregar dados
# -------------------------------------------------------------
with h5py.File(ARQUIVO, "r") as f:
    lon = np.array(f['lon_sel']).squeeze()
    lat = np.array(f['lat_sel']).squeeze()
    adt = np.array(f['topog_sel'])

if adt.shape[-1] != 11322:
    adt = np.transpose(adt)

nutime = adt.shape[2]
dias = np.arange(nutime, dtype=np.float64)
datas = pd.date_range(start='1993-01-01', periods=nutime, freq='D')
dias_no_ano = np.where(datas.is_leap_year, 366.0, 365.0)
tempo_anos = np.asarray(
    datas.year.to_numpy() + (datas.dayofyear.to_numpy() - 1.0) / dias_no_ano,
    dtype=np.float64,
)

# -------------------------------------------------------------
# 4. Lista dos 12 pontos (Código, Longitude, Latitude)
# -------------------------------------------------------------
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

# -------------------------------------------------------------
# 5. Calcular CWT e estatísticas para os 12 pontos
# -------------------------------------------------------------
resultados = []
vmax_global = 0.0

for codigo, lonsel, latsel in pontos:
    indlonsel = int(np.floor((lonsel - lonmin) / dlon))
    indlatsel = int(np.floor((latsel - latmin) / dlat))

    altim1d = adt[indlonsel, indlatsel, :].squeeze()

    # Tendência linear e incerteza
    slope, intercept, r_value, p_value, std_err = linregress(dias, altim1d)
    tend_seculo = slope * DIAS_POR_SECULO
    incerteza_seculo = std_err * DIAS_POR_SECULO

    # CWT (fs = 1 dia^-1)
    coefs, periodos_dias, coi_dias = cwt_morse(altim1d, fs=1.0)
    magnitude = np.abs(coefs)
    periodos_anos = periodos_dias / DIAS_POR_ANO
    coi_anos = coi_dias / DIAS_POR_ANO

    vmax_global = max(vmax_global, float(np.percentile(magnitude, 99.5)))

    # Estatísticas por banda dentro do COI
    dentro_coi = periodos_anos[:, None] <= coi_anos[None, :]
    mag_valida = np.where(dentro_coi, magnitude, np.nan)
    escalas_validas = np.any(dentro_coi, axis=1)

    espectro_medio = np.full(len(periodos_anos), np.nan)
    espectro_medio[escalas_validas] = np.nanmean(mag_valida[escalas_validas], axis=1)
    idx_pico = int(np.nanargmax(espectro_medio))

    def media_banda(p_min, p_max):
        mask = (periodos_anos >= p_min) & (periodos_anos <= p_max)
        valores = mag_valida[mask, :]
        validos = valores[~np.isnan(valores)]
        return float(np.mean(validos)) if validos.size > 0 else float("nan")

    hemi_lon = "W" if lonsel < 0 else "E"
    hemi_lat = "S" if latsel < 0 else "N"
    titulo = f"{codigo}" # f"{codigo} ({abs(lonsel):.2f}°{hemi_lon}, {abs(latsel):.2f}°{hemi_lat})"

    resultados.append({
        "codigo": codigo,
        "titulo": titulo,
        "tend_seculo": tend_seculo,
        "incerteza_seculo": incerteza_seculo,
        "magnitude": magnitude,
        "periodos_anos": periodos_anos,
        "coi_anos": coi_anos,
        "t_dom": float(periodos_anos[idx_pico]),
        "amp_pico": float(espectro_medio[idx_pico]),
        "amp_semianual": media_banda(0.4, 0.6),
        "amp_anual": media_banda(0.85, 1.15),
        "amp_interanual": media_banda(2.0, 8.0),
    })

# Imprimir resumo no terminal
print("\n===== RESUMO DA ANÁLISE DE ONDALETAS (CWT - TDA) E TENDÊNCIAS =====")
print(
    f"{'Ponto':<7} | {'Tend ± Inc (m/séc)':>18} | {'T_dom (anos)':>12} | "
    f"{'Amp pico (m)':>12} | {'Semianual (m)':>13} | {'Anual (m)':>10} | {'Interan. 2-8a (m)':>17}"
)
print("-" * 107)
for res in resultados:
    tend_str = f"{res['tend_seculo']:.3f} ± {res['incerteza_seculo']:.3f}"
    print(
        f"{res['codigo']:<7} | {tend_str:>18} | {res['t_dom']:>12.3f} | "
        f"{res['amp_pico']:>12.4f} | {res['amp_semianual']:>13.4f} | "
        f"{res['amp_anual']:>10.4f} | {res['amp_interanual']:>17.4f}"
    )
print("=" * 107 + "\n")

# -------------------------------------------------------------
# 6. Figura consolidada com os 12 pontos (3 linhas x 4 colunas)
# -------------------------------------------------------------
fig, axs = plt.subplots(3, 4, figsize=(24, 14), constrained_layout=True)
axs = axs.flatten()

for res, ax in zip(resultados, axs):
    mesh = ax.pcolormesh(
        tempo_anos,
        res["periodos_anos"],
        res["magnitude"],
        shading='auto',
        cmap=CMAP_PARULA,
        vmin=0.0,
        vmax=vmax_global,
    )
    ax.plot(tempo_anos, res["coi_anos"], 'w--', linewidth=2.0)
    ax.set_yscale('log')
    ax.set_xlim(tempo_anos[0], tempo_anos[-1])
    ax.set_ylim(PERIODO_MIN_ANOS, PERIODO_MAX_ANOS)
    ax.set_ylabel('Período (anos)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Anos', fontsize=13, fontweight='bold')
    ax.set_title(res["titulo"], fontsize=14, fontweight='bold', pad=8)

cbar = fig.colorbar(mesh, ax=axs.tolist(), shrink=0.95, pad=0.015)
cbar.set_label('Amplitude CWT (m)', fontsize=13, fontweight='bold')
cbar.set_ticks(np.linspace(0.0, vmax_global, 5))
cbar.ax.tick_params(labelsize=10)
cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))

fig.suptitle(
    "Análise de Ondaletas (CWT) das Séries de TDA - 12 pontos (1993-2023)",
    fontsize=20,
    fontweight='bold',
)
plt.savefig('cwt_12_pontos_tda.png', dpi=300)

# -------------------------------------------------------------
# 7. Figuras individuais em alta resolução
# -------------------------------------------------------------
os.makedirs("figs_ondaletas", exist_ok=True)

for res in resultados:
    fig_ind, ax_ind = plt.subplots(figsize=(9, 6))
    vmax_ind = float(np.percentile(res["magnitude"], 99.5))

    mesh_ind = ax_ind.pcolormesh(
        tempo_anos,
        res["periodos_anos"],
        res["magnitude"],
        shading='gouraud',
        cmap=CMAP_PARULA,
        vmin=0.0,
        vmax=vmax_ind,
    )
    ax_ind.plot(tempo_anos, res["coi_anos"], 'w--', linewidth=2.0)
    ax_ind.set_yscale('log')
    ax_ind.set_xlim(tempo_anos[0], tempo_anos[-1])
    ax_ind.set_ylim(PERIODO_MIN_ANOS, PERIODO_MAX_ANOS)
    ax_ind.set_ylabel('Período (anos)', fontsize=15, fontweight='bold')
    ax_ind.set_xlabel('Anos', fontsize=15, fontweight='bold')
    ax_ind.set_title(
        f"Análise de Ondaletas (CWT) - TDA - {res['codigo']}",
        fontsize=14,
        fontweight='bold',
    )

    cbar_ind = fig_ind.colorbar(mesh_ind, ax=ax_ind)
    cbar_ind.set_label('Amplitude CWT (m)', fontsize=13, fontweight='bold')
    cbar_ind.set_ticks(np.linspace(0.0, vmax_ind, 5))
    cbar_ind.ax.tick_params(labelsize=9)
    cbar_ind.ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    fig_ind.tight_layout()
    fig_ind.savefig(f"figs_ondaletas/cwt_{res['codigo']}_tda.png", dpi=300)
    plt.close(fig_ind)

plt.show()
