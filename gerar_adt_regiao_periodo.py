import argparse
from pathlib import Path

import h5py
import numpy as np


ARQUIVO_ENTRADA_PADRAO = (
    Path(__file__).parent
    / "cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_1746034247974.nc"
)
ARQUIVO_SAIDA_PADRAO = Path(__file__).parent / "adt_11y_sel.mat"


def indice_mais_proximo(valores, alvo):
    return int(np.argmin(np.abs(valores - alvo)))


def main():
    parser = argparse.ArgumentParser(
        description="Seleciona uma região e um período do produto Copernicus ADT."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=ARQUIVO_ENTRADA_PADRAO,
        help="Arquivo NetCDF de origem.",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=ARQUIVO_SAIDA_PADRAO,
        help="Arquivo MATLAB v7.3 de saída.",
    )
    parser.add_argument("--lat-inicial", type=float, default=-6.0)
    parser.add_argument("--lat-final", type=float, default=6.0)
    parser.add_argument("--lon-inicial", type=float, default=-53.0)
    parser.add_argument("--lon-final", type=float, default=-33.0)
    parser.add_argument("--dia-inicial", type=int, default=1)
    parser.add_argument("--dia-final", type=int, default=11322)
    args = parser.parse_args()

    with h5py.File(args.entrada, "r") as entrada:
        lat = np.asarray(entrada["latitude"][:])
        lon = np.asarray(entrada["longitude"][:])

        ind_lat_inicial = indice_mais_proximo(lat, args.lat_inicial)
        ind_lat_final = indice_mais_proximo(lat, args.lat_final)
        ind_lon_inicial = indice_mais_proximo(lon, args.lon_inicial)
        ind_lon_final = indice_mais_proximo(lon, args.lon_final)

        if ind_lat_inicial > ind_lat_final:
            ind_lat_inicial, ind_lat_final = ind_lat_final, ind_lat_inicial
        if ind_lon_inicial > ind_lon_final:
            ind_lon_inicial, ind_lon_final = ind_lon_final, ind_lon_inicial

        dia_inicial = args.dia_inicial - 1
        dia_final = args.dia_final
        if dia_inicial < 0 or dia_final > entrada["adt"].shape[0]:
            raise ValueError("Período fora dos limites do arquivo.")

        lat_sel = lat[ind_lat_inicial : ind_lat_final + 1]
        lon_sel = lon[ind_lon_inicial : ind_lon_final + 1]
        topog_sel = entrada["adt"][
            dia_inicial:dia_final,
            ind_lat_inicial : ind_lat_final + 1,
            ind_lon_inicial : ind_lon_final + 1,
        ]

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.saida, "w") as saida:
        saida.create_dataset("lon_sel", data=lon_sel.reshape(1, -1))
        saida.create_dataset("lat_sel", data=lat_sel.reshape(1, -1))
        saida.create_dataset("topog_sel", data=np.asarray(topog_sel, dtype=np.float64))

    print(f"Arquivo gravado em: {args.saida}")


if __name__ == "__main__":
    main()
