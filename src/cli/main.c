/* nomnom CLI: pack, verify, run, chat, serve, bench.
 * Subcommands land with their milestones; usage until then. */
#include <stdio.h>
#include <string.h>

#include "nomnom/nomnom.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "nomnom %s - usage: nomnom <pack|verify|run|chat|serve|bench> ...\n",
                NOMNOM_VERSION);
        return 2;
    }
    fprintf(stderr, "nomnom %s: '%s' not implemented yet\n", NOMNOM_VERSION, argv[1]);
    return 2;
}
