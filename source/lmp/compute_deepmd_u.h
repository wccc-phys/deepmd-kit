// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(deepmd/u, ComputeDeepmdU)
// clang-format on
#else

#ifndef LMP_COMPUTE_DEEPMD_U_H
#define LMP_COMPUTE_DEEPMD_U_H

#include "compute.h"
#include "pair_deepmd.h"

namespace LAMMPS_NS {

/// Exposes the Hubbard parameters predicted by the pair style's mlu_model.
/// A one-column model (dim_uparam == 1) reports the scalar U as before. A
/// model with dim_uparam > 1 (MLUV: one U followed by dim_uparam - 1 V
/// entries per atom) also reports a per-atom array of dim_uparam columns,
/// read from the row-major (nlocal, dim_uparam) per-atom uparam buffer; the
/// columns read as zero before the pair style has produced a prediction on
/// this rank (or when it carries no per-atom buffer).
class ComputeDeepmdU : public Compute {
 public:
  ComputeDeepmdU(class LAMMPS*, int, char**);
  ~ComputeDeepmdU() override;
  void init() override;
  double compute_scalar() override;
  void compute_peratom() override;

 private:
  PairDeepMD* pair;
  /// Width of the exposed per-atom rows; 1 (scalar only) unless the pair
  /// style runs a model with dim_uparam > 1.
  int dim_uparam;
  // Grown in compute_peratom to atom->nmax rows and exposed as array_atom.
  int nmax;
  double** tensor;
};

}  // namespace LAMMPS_NS

#endif
#endif
