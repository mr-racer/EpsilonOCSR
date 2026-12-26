# Epsilon OCSR

Reads a picture of one chemical structure from an article and returns SMILES, a molfile, the 2D graph in picture pixels and
the probability that the answer is right. Covers organic molecules with stereochemistry, metal complexes with dative and η
bonds, Markush templates, cut bonds and repeat brackets. The model has about 54 M parameters and runs on one GPU.

This repository continues [GammaOCSR](https://github.com/mr-racer/GammaOCSR) with its history. Old names `DeltaOCSR` and
`GammaOCSR` still work as aliases, the import name is now `epsilon_ocsr`.

## Install

```bash
pip install .
```

Weights are not in the repository. File: `epsilon_ocsr_v1_1.pt`, sha256 `bf39afd507c947c4f58f359d6ca37a6168d77bb32cbf213859103c647bc70cf8`.

## Use

```python
from epsilon_ocsr import EpsilonOCSR

if __name__ == "__main__":
    model = EpsilonOCSR("epsilon_ocsr_v1_1.pt", device="cuda", max_graph_batch=64)
    for x in model.predict_images(["crop1.png", "crop2.png"], batch_size=64, return_atoms_bonds=True, return_confidence=True):
        print(x["decision"], round(x["confidence"], 2), x["smiles"])
    model.close()
```

A server splits the work into three steps, the first and the last may run in threads:
`preprocess_image()` → `predict_prepared_gpu()` → `postprocess_item()`.

## What comes back

| Field | Meaning |
|---|---|
| `smiles`, `molfile` | the structure; empty when the model refuses |
| `kind` | `molecule`, `markush`, `fragment` (cut bonds), `repeat` (a bracket with a letter), `none` |
| `confidence` | probability that the whole answer is right |
| `confidence_graph`, `confidence_stereo` | the graph is right; the stereo is right given the graph |
| `decision` | `confident` (probability from 0.9, for metal complexes from 0.95), `check` or `none` |
| `cxsmiles` | what was read, also for a refused answer |
| `atoms`, `bonds` | the 2D graph, `px` and `py` are pixels of the crop |

Rules for giving out a structure:

- A bracket with a number is written out. A bracket with a letter (`n`, `x`) gives no structure, because the picture does not fix one molecule.
- A cut bond and an unknown ligand stay a star `*`.
- When the probability of the graph is below `refuse_below` (0.2), `smiles` is empty. `EpsilonOCSR(..., refuse=False)` returns it anyway.
- Ligands are bound by dative or covalent bonds, never as separate ions.

## How it decides

1. The encoder reads the picture and predicts the elements, their counts and charges.
2. A picture without metals gets one fast pass. When it is unsure, and always for metals, a beam search follows. Metals are searched in two orders of writing.
3. Variants that are the same molecule are joined. For metals a small linear rule picks the answer, for the rest the plain score does.
4. Two linear formulas turn the numbers of the search into probabilities.

The rule and the formulas live in `epsilon_ocsr/data/epsilon_calibration.json` and belong to these weights only. For older
weights pass `calibration=None`.

## Speed settings

| Argument | Default | Meaning |
|---|---|---|
| `max_graph_batch` | – | largest batch, the memory is taken at the start |
| `beam_pictures` | 16 | pictures in one pass of the beam search; 8 saves memory, metals become about 10% slower |
| `cpu_workers` | 6 | separate processes for the choice among the variants; 0 keeps it in the main process |
| `per_item_timeout_s` | 5 | time limit per picture, a late picture comes back empty |

## Tests

```bash
python -m pytest tests
```
