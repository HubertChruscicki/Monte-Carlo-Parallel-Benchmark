// mc_app: wersja OpenMP oraz referencja sekwencyjna (--impl seq)
#include "cli.h"
#include "monte_carlo.h"

int main(int argc, char *argv[]) {
    Options options;
    if (parse_options(argc, argv, &options, 0) != 0) {
        return 1;
    }

    const TestFunction *tf = &options.test_function;
    MonteCarloResult result;
    if (options.sequential) {
        result = monte_carlo_sequential(tf, options.samples, options.layer_count, options.batch,
                                        options.seed);
    } else if (options.stratified) {
        result = monte_carlo_stratified(tf, options.samples, options.layer_count, options.batch,
                                        options.seed, options.thread_count, options.timing);
    } else {
        result = monte_carlo_classic(tf, options.samples, options.batch, options.seed,
                                     options.thread_count, options.timing);
    }

    print_result(&options, result);
    return 0;
}
