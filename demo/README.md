# Demo

`run_demo.sh` demonstrates the single-sample workflow:

1. Generate one SedSimple KVL/KVLP input sample.
2. Run SedSimple if `Simple` or `sedSimple` is available.
3. Build RGT, lithofacies, depositional facies, porosity and permeability volumes.
4. Prepare Java FSM input and call the external Java FSM module to obtain synthetic seismic.
5. Export one section-level sample.
6. Convert the section into the facies-mask diffusion dataset format.
7. Save a preview figure.

The Java FSM source code is not included. Set `FSM_DIR` to the external FSM directory before running the full demo.
