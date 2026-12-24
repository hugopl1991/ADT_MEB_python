import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.special import gammaln
from scipy.stats import linregress
import h5py
import os
import sys
from pathlib import Path

ARQUIVO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "adt_11y_sel.mat"

DIAS_POR_ANO = 365.25  # Equivalente a 8766 horas/ano (365.25 * 24)
DIAS_POR_SECULO = 365.25 * 100.0
PERIODO_MIN_ANOS = 10**-2.2
PERIODO_MAX_ANOS = 12.0


# -------------------------------------------------------------
# 1. Função da CWT com ondaleta analítica de Morse (equivalente ao MATLAB)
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
# 2. Carregar dados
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
# 3. Lista dos 12 pontos (Código, Longitude, Latitude)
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
# 4. Calcular CWT e estatísticas para os 12 pontos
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
    titulo = f"{codigo}: {abs(lonsel):.2f}°{hemi_lon}, {abs(latsel):.2f}°{hemi_lat}"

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
# 5. Figura consolidada com os 12 pontos (versão turbo + COI sombreado)
# -------------------------------------------------------------
fig, axs = plt.subplots(3, 4, figsize=(24, 14), constrained_layout=True)
axs = axs.flatten()

for res, ax in zip(resultados, axs):
    mesh = ax.pcolormesh(
        tempo_anos,
        res["periodos_anos"],
        res["magnitude"],
        shading='auto',
        vmin=0.0,
        vmax=vmax_global,
    )
    ax.plot(tempo_anos, res["coi_anos"], 'w--', linewidth=2.0)
    ax.fill_between(
        tempo_anos,
        res["coi_anos"],
        PERIODO_MAX_ANOS,
        where=res["coi_anos"] < PERIODO_MAX_ANOS,
        color='black',
        alpha=0.25,
        zorder=3,
    )
    ax.set_yscale('log')
    ax.set_xlim(tempo_anos[0], tempo_anos[-1])
    ax.set_ylim(PERIODO_MIN_ANOS, PERIODO_MAX_ANOS)
    ax.set_ylabel('Período (anos)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Anos', fontsize=11, fontweight='bold')
    ax.set_title(res["titulo"], fontsize=12, fontweight='bold', pad=8)
    ax.grid(True, which='major', axis='y', linestyle=':', alpha=0.45, color='white')

cbar = fig.colorbar(mesh, ax=axs.tolist(), shrink=0.95, pad=0.015)
cbar.set_label('Amplitude CWT (m)', fontsize=14, fontweight='bold')

fig.suptitle(
    "Análise diária por CWT das séries de TDA (em metro) - 1993 a 2023 (12 pontos)",
    fontsize=18,
    fontweight='bold',
)
plt.savefig('adt_ondaletas_12_pontos_v1.png', dpi=300)

# -------------------------------------------------------------
# 6. Figuras individuais em alta resolução (versão turbo + COI sombreado)
# -------------------------------------------------------------
os.makedirs("figs_ondaletas_v1", exist_ok=True)

for res in resultados:
    fig_ind, ax_ind = plt.subplots(figsize=(10, 5.5))
    vmax_ind = float(np.percentile(res["magnitude"], 99.5))

    mesh_ind = ax_ind.pcolormesh(
        tempo_anos,
        res["periodos_anos"],
        res["magnitude"],
        shading='gouraud',
        vmin=0.0,
        vmax=vmax_ind,
    )
    ax_ind.plot(tempo_anos, res["coi_anos"], 'w--', linewidth=2.0)
    ax_ind.fill_between(
        tempo_anos,
        res["coi_anos"],
        PERIODO_MAX_ANOS,
        where=res["coi_anos"] < PERIODO_MAX_ANOS,
        color='black',
        alpha=0.25,
        zorder=3,
    )
    ax_ind.set_yscale('log')
    ax_ind.set_xlim(tempo_anos[0], tempo_anos[-1])
    ax_ind.set_ylim(PERIODO_MIN_ANOS, PERIODO_MAX_ANOS)
    ax_ind.set_ylabel('Período (anos)', fontsize=11, fontweight='bold')
    ax_ind.set_xlabel('Anos', fontsize=11, fontweight='bold')
    ax_ind.set_title(
        f"Análise diária por CWT (em metro) - {res['titulo']}",
        fontsize=12,
        fontweight='bold',
        pad=8,
    )
    ax_ind.grid(True, which='major', axis='y', linestyle=':', alpha=0.45, color='white')

    cbar_ind = fig_ind.colorbar(mesh_ind, ax=ax_ind)
    cbar_ind.set_label('Amplitude (m)', fontsize=12, fontweight='bold')
    fig_ind.tight_layout()
    fig_ind.savefig(f"figs_ondaletas_v1/ondaleta_{res['codigo']}.png", dpi=300)
    plt.close(fig_ind)

plt.show()
