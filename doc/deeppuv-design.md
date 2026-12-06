# DeePUV: Hubbard U and V parameters in DeePMD-kit

DeePUV extends the DeePU fork (DFT+U in DeePMD-kit) with the intersite Hubbard V.
Three things are covered: the data format, the models that predict the parameters
(`mlu`, `mluv`), and the energy models that consume them (DP+U, DP+U+V).

Design rules agreed with the project owner (2026-12-06):

1. **No new fitting parameter.** U and V both live in `uparam`.
2. **No configuration key** declares channels or pair classes. They are read from the data,
   the same way `type_map` is.
3. A V pair is identified by its two **channels** = (element, orbital), e.g. Co-3d / O-2p.
   An atom may carry a V channel without carrying a U.
4. **Only listed V pairs are valid. V of every other pair is 0.**
5. In LAMMPS, V is supplied only by an MLUV model or by a compute; there is no
   "constant V" keyword. The frame mode has no V.

---

## 1. Hubbard terms

### 1.1 Legacy layouts (unchanged, U only)

| `uparam.npy` | meaning |
|---|---|
| `(nf, 1)` | frame mode: one U per frame |
| `(nf, natoms)` | atomic mode: one U per atom |

### 1.2 Term-list layout (U and V)

`uparam.npy` is a float array of shape `(nf, nmax, 6)`. Each row is one term:

```
[ code_a , code_b , atom_i , atom_j , distance , value ]
```

An all-zero row is padding. `nmax` is the same for every system of a dataset.
The order of the rows does not matter.

**Channel code** = `x*100 + y*10 + z`

- `x`: 1-based index of the element in the system's `type_map.raw` (0 = none)
- `y`: principal quantum number (3 for 3d, 2 for 2p)
- `z`: orbital index, s=1 p=2 d=3 f=4 g=5

**U term**: `code_b = 0`, `distance = 0`

- `atom_i = 0`: every atom of that channel carries `value`
- `atom_i >= 1`: only atom `atom_i` (1-based) carries it

**V term**: `code_b` is a valid channel code

- `distance = 0`: every pair of the two channels
- `distance > 0`: the pairs of the two channels whose separation is within 0.01 A of `distance`
- `atom_i, atom_j >= 1` (optional): additionally restricted to that pair of atoms
  (atom `i` with any image of atom `j`, and atom `j` with any image of atom `i`)

When several V terms match one pair, the term whose distance is nearest to the pair
distance wins; a term without a distance only when nothing else matches; exact ties are
averaged. The result never depends on the row order. The window is 0.01 A because the
benchmark contains two V shells only 17 mA apart (VO2, 3.505 and 3.522 A).

Every pair that no term matches has V = 0 -- with one exception for the labels of the
`mluv` fitting (section 4): hp.x reports the nearest image of every pair of atoms only,
so a shell of a distorted structure is listed in part, and a pair within 0.25 A of a
listed distance of its channel pair but without a term gets no label.

### 1.3 Human-readable form

Tools convert rows to and from strings; nobody writes numbers by hand.

| string | row |
|---|---|
| `Ni-3d,U,5.3485` | `[133, 0, 0, 0, 0, 5.3485]` |
| `U-5f,U,1,2.18` | `[154, 0, 1, 0, 0, 2.18]` |
| `Ni-3d,Ni-3d,V,-0.8643` | `[133, 133, 0, 0, 0, -0.8643]` |
| `V-3d,V-3d,3.68,V,-0.2798` | `[133, 133, 0, 0, 3.68, -0.2798]` |
| `Fe-3d,Fe-3d,1,3,3.5,V,-0.06` | `[133, 133, 1, 3, 3.5, -0.06]` |

In each row the Hubbard element is the first entry of its system's `type_map`
(x = 1); with `type_map = [O, Ni]` the Ni-3d code would be 233.

The numeric channel code is accepted in place of the element-orbital text:
`1-3-3,2-2-2,V,-0.5` equals `Co-3d,O-2p,V,-0.5` when `type_map = [Co, O]`.

### 1.4 Examples for the calibration benchmark

- NiO (4 atoms Ni Ni O O, hp.x V(Ni-Ni 2.96 A) = -0.8643):
  `Ni-3d,U,5.3485` and `Ni-3d,Ni-3d,2.96,V,-0.8643`
- UO2 (U1 and U2 sites differ): `U-5f,U,1,2.18` and `U-5f,U,2,3.28`, repeated per atom
- V2O3 (V-V at three distances): three V terms with distances 2.73, 2.84, 3.68

---

## 2. Channels

A **channel** is (element, n, l). The model keeps an ordered channel table built from
every term seen in the training data and stores it with the model; nothing has to be
configured. For each atom type the table gives the channel id, or -1 when the element
carries no channel. The same element may appear with several channels.

Term codes use the index in the system's own `type_map`. Batches carry atom types in the
**model's** `type_map`, so the loader converts `x` when the two differ.

---

## 3. Models

Both fittings are fitted on the `pt` backend and on the `pt-expt` backend
(`dp --pt-expt train`). The trainer of the pt-expt backend evaluates the model itself
and hands the prediction to the loss, so it takes the losses of the pt backend behind
its own loss interface (`MLULossExpt`, `MLUVLossExpt`): the mlu loss asks for the label
in the layout of the fitting (one per atom in the atomic mode), and the mluv model
hands the pair geometry of an evaluation to its loss with the prediction. A checkpoint
of the pt-expt backend names its backend in `_extra_state`, so the evaluator is chosen
by it also for a model that mixes the modules of the two backends (the mluv fitting of
the pt backend on a descriptor of pt-expt).

A model with a DPA4C descriptor (the `dpa4c-mini` presets) can also be built on the pt
backend. The modules of that descriptor do not script: the pt evaluator keeps such a
model eager, and its freeze entry point traces a property model (section 7).

### 3.1 `fitting_net.type = "mlu"` (unchanged)

Predicts U from the descriptor and `fparam` (temperature). Frame mode and atomic mode
read the legacy layouts. The term-list layout also works: its U terms give the labels.

The loss of the atomic mode is taken in the output statistics of the atoms' types -- the
mean U of the type and its deviation, which the model computes from the data -- on both
backends: an error counts in units of the deviation of its element. Taken in eV, the
elements with a large deviation take every step and the others keep the mean U of their
element (Au, UO2 and CeO2 of the calibration set stayed at 540 meV; in units of the
deviation the per-atom error of the set fell to 137 meV). An atom that carries no U has
the label 0 and is left out of the loss and of the reported error.

### 3.2 `fitting_net.type = "mluv"` (new)

Predicts U and V. Atomic mode only; `numb_fparam` is the temperature as for `mlu`.

Inputs: descriptor `D` `(nf, nall, M1)`, atom types, the neighbor list
`nlist` `(nf, nloc, nv)` with `nv = sum(sel)`, extended coordinates, `fparam`.

Output `uparam`, shape `(nf, nloc, 1 + nv)`:

```
[ U_i , V_i1 ... V_i,nv ]
```

Slot `k` of atom `i` is nlist slot `k`: V between atom `i` and that neighbor.

- **U head**: the `mlu` network on `(D_i, fparam)`. Atoms without a U channel output 0.
- **V head**: a symmetric pair network

  ```
  V_ik = 1/2 [ h(P D_i, P D_j, g(r_ik), p(c_i, c_j)) + h(P D_j, P D_i, g(r_ik), p(c_j, c_i)) ]
  ```

  with `P` a learned linear projection of the descriptor to `v_dim_proj` (64)
  components, `g` a small radial network on the pair distance and `p` built from
  channel embeddings, `e(c_i) + e(c_j)` and `|e(c_i) - e(c_j)|`, so swapping the
  two ends leaves the value unchanged. The projection keeps the input of `h`
  independent of the embedding width: there is one input per neighbor slot
  (`nv` is the sum of `sel`, several thousand for an 18-element type map), so
  the raw descriptor would not fit in memory. The network is evaluated on the
  slots whose both ends carry a channel only; slots whose neighbor is padding
  or carries no channel output 0.

Under the symbolic trace of `torch.compile` (`training.enable_compile`, which
every DPA4C training uses) the head is evaluated on every slot and masked
instead: the number of the gathered slots is data-dependent, which the trace
can follow neither in the forward nor in the backward. The values are the
same; the model that runs the trace sets `trace_all_slots` on the fitting.

### 3.3 Loss `loss.type = "mluv"`

- **U**: as `mlu`, on atoms with a U label.
- **V**: on the slots where both ends carry a channel. The label is the value of the
  term that matches the pair; a pair that no term matches and that lies away from
  every listed distance of its channel pair has the label 0, which keeps V local; a
  pair within 0.25 A of a listed distance lies in a shell that hp.x listed in part
  and has no label (section 4).

Statistics ignore missing labels: U mean and deviation per channel, V mean and deviation
per channel pair (1 where a pair has no term). An error counts in units of the deviation
of its channel or channel pair. The deviation of a channel pair is that of its terms,
but at least a third of the magnitude of its mean: the network output reaches V = 0
through it, and the pairs of the benchmark that keep one V over the whole lattice scan
would otherwise ask for outputs of a hundred.

`dp test` reports the V error on the pairs of the table; the pairs pulled towards 0
are reported apart.

---

## 4. Labels from terms

For one frame:

1. Channel id `c_i` of every atom from the channel table.
2. **U label** of atom `i`: the value of the U term whose channel is `c_i`, restricted to
   atom `i` when the term names an atom. No matching term: no label.
3. **V label** of slot `k` of atom `i`: the value of the V term nearest in distance
   among those for which `{c_i, c_j}` equals the term's channel pair,
   `|r_ik - distance| <= 0.01` when a distance is given (a term without a distance only
   when no other matches), and the atoms match when atom indices are given. No match:
   0 when no listed distance of the channel pair lies within 0.25 A of `r_ik`, else
   no label. Invalid (not in the loss) when either end carries no channel.

The exception comes from hp.x: it reports the V of the nearest image of every pair of
atoms, one row per pair, so in a distorted structure a shell is listed in part -- VO2
lists 3.505 and 3.520 A of a shell that also holds 3.540 and 3.555 A. The pairs without
a row have the V of their listed neighbours, and the 0 of the rule contradicted them:
no model tells 3.520 A from 3.540 A, so the listed pairs came out at 130--170 meV and
the others were pulled away from their V (owner, 2026-12-07). Where a shell is listed
whole the fit was at the meV level from the start (NiO 2.8, FeO 0.7 meV).

Terms whose distance lies beyond the descriptor cutoff cannot be assigned; the trainer
counts and reports them.

---

## 5. Data pipeline

- A term-list file is recognized by its shape `(nf, nmax, 6)` and is loaded as an
  ordinary frame-level label with `ndof = 6`; batches carry it as `(nf, nmax, 6)`.
- Legacy files keep `ndof = 1`.
- The dataset builder pads every system to the same `nmax` and writes the same
  `type_map.raw` for every system of a dataset.
- `uparam` is a label for `mlu` and `mluv`, an input for the energy fittings, exactly as
  before.

---

## 6. Energy models conditioned on the parameters

- **DP+U**: unchanged. `uparam` is normalized and concatenated to the descriptor.
- **DP+U+V**: per node `uparam` has `1 + nv` columns. The U column is used as before.
  The V columns are arbitrary in order, so they pass through one small network shared by
  all slots and are summed over the slots; the result is concatenated. The energy does not
  change when the slots are permuted.

Exported ABI: the `uparam` tail slot keeps its place and its node-level layout; only its
width changes from 1 to `1 + nv` (`dim_uparam` in the metadata).

---

## 7. Inference, export, LAMMPS

- `dp test` reports U and V errors for `mlu` and `mluv` models.
- `DeepDpUV` runs an `mluv` model and feeds the result to a DP+U(+V) model.
- LAMMPS: `mlu_model` with an `mluv` model fills the per-atom `uparam` buffer
  `(nlocal, 1 + nv)` in neighbor-list slot order; `compute deepmd/u` exposes the same
  columns. V never comes from keywords.
- **Export for the C++ interface and the Kokkos pair styles.** `dp --pt-expt freeze -o
  model.pth` writes a property model as a traced TorchScript module
  (`TorchScriptProperty`): `forward_lower` on the DeePMD-formatted neighbor list and
  the queries the C++ backends make of a frozen model (`get_sel`, `mixed_types`,
  `get_dim_uparam`, `get_uparam_mode`, ...). `dp --pt freeze` traces a model with a
  DPA4C descriptor the same way and scripts the others as before. The example the model
  is traced on lives on the CPU; after tracing, every constant device argument of the
  graph takes the device of an input tensor, so the module also runs on a GPU. The
  Python evaluator takes the checkpoint: the `forward` of the traced module raises.
- **Neighbor list in LAMMPS.** A model that does not mix types gets its slots grouped
  by the neighbor type. A model that mixes types (DPA4C) takes the list as DeePMD
  formats it: the neighbors within the cutoff, sorted by distance, in the nearest
  `sel[0]` slots, `-1` padding; the MLU backend of the C++ interface formats the list
  of LAMMPS that way and hands the extended-to-local mapping with it.

---

## 8. Evaluation protocol for the calibration benchmark

- Data: the 26-system set, the lattice scan, and the V of 8 systems (221 runs).
  `fparam` = 0 (static crystals). Every system carries the same `type_map` of 18
  elements; the term lists need `nmax = 16`. The 8 V runs give 22 V terms; the farthest
  lies at 8.44 A (Fe3O4).
- Descriptor cutoff 8.5 A, so that every term lies inside it. This round only measures
  how well the parameters are fitted, so a large cutoff is acceptable; the cutoff of a
  production MD is chosen per case later.
- Models: `mlu` atomic, `mlu` frame, `mluv`.
- The training set is the test set. Three parity plots: per-atom U, per-frame U
  (mean over the atoms with a U label), per-pair V on the pairs of the table. One
  total RMSE per plot in meV, no grouping.
- One parity figure per system as well, in the format of the `plot_dptest` cell of the
  project owner's MSST_diamond notebook (owner, 2026-12-07): a row of panels, scatter
  points with black edges, the dashed diagonal, a legend that carries the RMSE, the MAE
  and the number of points, and the inset histogram of |DFT - ML|; no further panel
  next to the inset.

---

## 9. Tests

- Terms: codec, strings, layout detection, channel table, type-map conversion,
  label assignment (U all / U atom / V all / V distance / V atom pair / zero rule).
- Models: `mluv` forward shapes and symmetry (`V_ik = V_ji`), legacy `mlu` unchanged,
  loss masking, serialization round trip, `dp test`.
- Data: term-list files through the trainer's loader; legacy files unchanged.
- Energy fittings: conditioning with `1 + nv` columns; slot permutation invariance.
- The October acceptance scripts must reproduce their recorded numbers.
- Backends: the mluv model on the pt-expt backend (training on the term-list layout,
  checkpoint, traced export on the CPU and on a GPU); the mlu fitting in both legacy
  layouts on pt-expt; a pt model with a DPA4C descriptor (training, eager evaluation,
  traced export).
