#!/bin/bash
# Builds the bulk-Fe transmission case for the unit-cell route of Quatrex.
# Usage: bash fe_bulk_case.sh FE_HR_DAT STRUCTURE_XYZ [WORKDIR]
#   FE_HR_DAT      Wannier90 Fe_hr.dat
#   STRUCTURE_XYZ  structure_fe.xyz (18 dummy atoms X at the Wannier centers)
#   WORKDIR        default /tmp/fe_bulk
# Environment: NCUT (neighbor cells per direction, default 6), NTC (transport cells, default 4),
#              EF (Fermi energy in eV, default 17.264).
# Run it with PYTHONPATH pointing at the Quatrex source you want to test (for example dev-spin).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
HR=$1; XYZ=$2; OUT=${3:-/tmp/fe_bulk}
NCUT=${NCUT:-6}; NTC=${NTC:-4}; EF=${EF:-17.264}
EMIN=$(python3 -c "print(round($EF - 0.8, 6))"); EMAX=$(python3 -c "print(round($EF + 0.6, 6))")

mkdir -p "$OUT/inputs"
python3 "$HERE/w90_hr_to_quatrex.py" "$HR" "$OUT/inputs/hamiltonian.h5" --fill-grid
cp "$XYZ" "$OUT/inputs/structure.xyz"
# No potential file: it is optional, and a zero file of the wrong size is rejected.
rm -f "$OUT/inputs/potential.npy"

cat > "$OUT/quatrex_config.toml" <<CFG
simulation_dir = "$OUT"
input_dir = "$OUT/inputs"

formalism = "wf"

[device]
construct_from_unit_cell = true
transport_direction = "a"
neighbor_cell_cutoff = [$NCUT, $NCUT, $NCUT]
num_transport_cells = $NTC

    [[device.contacts]]
    name = "left"
    fermi_level = $EF
    mid_gap_energy = $EF

    [[device.contacts]]
    name = "right"
    fermi_level = $EF
    mid_gap_energy = $EF

[electron]
solver.direct_solver = "superlu"
energy_window_min = $EMIN
energy_window_max = $EMAX
energy_window_num = 141

    [electron.obc]
    algorithm = "spectral"
    nevp_solver = "full"
CFG
echo "case built in $OUT: cutoff $NCUT, $NTC transport cells, window $EMIN to $EMAX eV"
ls "$OUT/inputs"
