#!/usr/bin/env bash
# Szybki test wersji MPI: buduje programy i porównuje wynik mc_mpi z referencją sekwencyjną
# (mc_app --impl seq) dla kilku liczb procesów.
# Użycie (w WSL, z katalogu projektu):  bash scripts/test_mpi.sh
set -u
cd "$(dirname "$0")/.." || exit 1

if ! command -v mpicc >/dev/null || ! command -v mpirun >/dev/null; then
    echo "Brak MPI. Zainstaluj:  sudo apt install openmpi-bin libopenmpi-dev"
    exit 1
fi
make -s && make -s mpi || { echo "Błąd kompilacji"; exit 1; }

LOGICAL=$(nproc)
echo "Wątki logiczne: $LOGICAL. Test: estymata MPI musi zgadzać się z seq (tolerancja 1e-9)."
FAILED=0

for args in "--func sin --method classic --samples 10000000 --seed 1" \
            "--func poly --method stratified --samples 10000000 --layers 10 --seed 1"; do
    echo
    echo "== $args"
    ref=$(./src/mc_app $args --impl seq) || { echo "Błąd mc_app"; exit 1; }
    ref_est=$(cut -d, -f1 <<<"$ref")
    printf "  seq       estymata=%s  czas rdzenia=%s s\n" "$ref_est" "$(cut -d, -f6 <<<"$ref")"
    for p in 1 2 4 8 12 16 24; do
        [ "$p" -le "$LOGICAL" ] || continue
        if ! out=$(mpirun --use-hwthread-cpus -np "$p" ./src/mc_mpi $args 2>/tmp/mc_mpi_err.txt); then
            echo "  mpi p=$p   BŁĄD:"; sed 's/^/    /' /tmp/mc_mpi_err.txt | head -5
            FAILED=1; continue
        fi
        est=$(cut -d, -f1 <<<"$out")
        if awk -v a="$est" -v b="$ref_est" \
               'BEGIN { d = a - b; if (d < 0) d = -d; m = (b < 0 ? -b : b); exit !(d <= 1e-9 * m) }'; then
            status="OK"
        else
            status="RÓŻNICA!"; FAILED=1
        fi
        printf "  mpi p=%-3s estymata=%s  czas rdzenia=%s s  komunikacja=%s s  %s\n" \
               "$p" "$est" "$(cut -d, -f6 <<<"$out")" "$(cut -d, -f7 <<<"$out")" "$status"
    done
done

echo
if [ "$FAILED" -eq 0 ]; then echo "WYNIK: wszystkie testy OK"; else echo "WYNIK: są błędy (patrz wyżej)"; fi
exit "$FAILED"
