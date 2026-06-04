# Java FSM synthetic seismic module

The synthetic seismic modeling step is intentionally not included in this repository.

Source repository:

https://github.com/huigcig/The-Geologically-informed-AI-workflow

The Python scripts in this repository prepare impedance/velocity volumes and metadata for the Java finite seismic modeling workflow, call the external Java runner, and read the generated seismic volumes back into the section-level dataset.

Expected external directory layout:

```text
<FSM_DIR>/
  build/classes/
  libs/
  ...
```

Example:

```bash
FSM_DIR=/path/to/The-Geologically-informed-AI-workflow/3-GFM/fsm
```

Use `--fsm-dir "$FSM_DIR"` when running `data_postprocessing/build_section_training_dataset.py`.
