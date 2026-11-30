#!/usr/bin/env bash
# Szybki test wersji CUDA: buduje programy i porównuje wynik mc_cuda (double i float) z referencją
# sekwencyjną (mc_app --impl seq) dla kilku rozmiarów bloku, potem pokazuje czasy dla dużego N.
# Użycie (w WSL, z katalogu projektu):  bash scripts/test_cuda.sh
set -u
cd "$(dirname "$0")/.." || exit 1

if ! command -v nvcc >/dev/null; then
    echo "Brak nvcc (CUDA Toolkit) w PATH."
    exit 1
fi
make -s && make -s cuda || { echo "Błąd kompilacji"; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/GPU: /'
echo "Test: double musi zgadzać się z seq z tolerancją 1e-9, float z tolerancją 1e-5 (względnie)."
FAILED=0

for args in "--func sin --method classic --samples 10000000 --seed 1" \
            "--func poly --method stratified --samples 10000000 --layers 10 --seed 1"; do
    echo
    echo "== $args"
    ref=$(./src/mc_app $args --impl seq) || { echo "Błąd mc_app"; exit 1; }
    ref_est=$(cut -d, -f1 <<<"$ref")
    printf "  seq                     estymata=%s  czas rdzenia=%s s\n" "$ref_est" "$(cut -d, -f6 <<<"$ref")"
    for precision in double float; do
        [ "$precision" = double ] && tol=1e-9 || tol=1e-5
        for block in 32 256 1024; do
            if ! out=$(./src/mc_cuda $args --precision "$precision" --block "$block" 2>/tmp/mc_cuda_err.txt); then
                echo "  gpu $precision blok=$block BŁĄD:"; sed 's/^/    /' /tmp/mc_cuda_err.txt | head -5
                FAILED=1; continue
            fi
            est=$(cut -d, -f1 <<<"$out")
            if awk -v a="$est" -v b="$ref_est" -v t="$tol" \
                   'BEGIN { d = a - b; if (d < 0) d = -d; m = (b < 0 ? -b : b); exit !(d <= t * m) }'; then
                status="OK"
            else
                status="RÓŻNICA!"; FAILED=1
            fi
            printf "  gpu %-6s blok=%-4s   estymata=%s  kernel=%s s  bloków/warstwę=%s  %s\n" \
                   "$precision" "$block" "$est" "$(cut -d, -f6 <<<"$out")" "$(cut -d, -f9 <<<"$out")" "$status"
        done
    done
done

echo
echo "== Duże N (10^9 próbek, sin, klasyczne, blok 256): czas kernela i próbki/s"
for precision in double float; do
    out=$(./src/mc_cuda --func sin --samples 1000000000 --seed 1 --precision "$precision") || { FAILED=1; continue; }
    awk -F, -v p="$precision" '{ printf "  %-6s estymata=%s  błąd=%s  kernel=%.4f s  %.2e próbek/s\n", p, $1, $2, $6, 1e9 / $6 }' <<<"$out"
done

echo
if [ "$FAILED" -eq 0 ]; then echo "WYNIK: wszystkie testy OK"; else echo "WYNIK: są błędy (patrz wyżej)"; fi
exit "$FAILED"
