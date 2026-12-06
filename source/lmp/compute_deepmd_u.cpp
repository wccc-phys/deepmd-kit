// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compute_deepmd_u.h"

#include <cstring>

#include "atom.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "update.h"

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

ComputeDeepmdU::ComputeDeepmdU(LAMMPS* lmp, int narg, char** arg)
    : Compute(lmp, narg, arg),
      pair(nullptr),
      dim_uparam(1),
      nmax(0),
      tensor(nullptr) {
  if (narg != 3) {
    error->all(FLERR, "Illegal compute deepmd/u command");
  }
  // A fix or dump that uses the per-atom columns is checked when it is
  // defined, before this compute is initialized; the width of an MLUV
  // prediction is known as soon as the pair style is set.
  auto* pair_at_construction = dynamic_cast<PairDeepMD*>(lmp->force->pair);
  if (pair_at_construction != nullptr &&
      (pair_at_construction->get_mlu_dim_uparam() > 1 ||
       pair_at_construction->mlu_predicts_peratom())) {
    peratom_flag = 1;
    size_peratom_cols = pair_at_construction->get_mlu_dim_uparam();
  }
  scalar_flag = 1;
  extscalar = 1;
  timeflag = 1;
}

/* ---------------------------------------------------------------------- */

ComputeDeepmdU::~ComputeDeepmdU() { memory->destroy(tensor); }

/* ---------------------------------------------------------------------- */

void ComputeDeepmdU::init() {
  pair = dynamic_cast<PairDeepMD*>(force->pair);
  if (!pair) {
    error->all(FLERR, "compute deepmd/u requires pair_style deepmd");
  }
  // A model with dim_uparam > 1 (MLUV) also exposes the per-atom columns
  // of the mlu_model prediction. The flags are (re)set here, where the
  // pair style is guaranteed to exist; every consumer reads them after
  // the computes are initialized.
  dim_uparam = pair->get_dim_uparam();
  if (pair->get_mlu_dim_uparam() > dim_uparam) {
    // an MLUV model whose energy model reads the U only
    dim_uparam = pair->get_mlu_dim_uparam();
  }
  if (dim_uparam < 1) {
    dim_uparam = 1;
  }
  if (dim_uparam > 1) {
    peratom_flag = 1;
    size_peratom_cols = dim_uparam;
  }
}

/* ---------------------------------------------------------------------- */

double ComputeDeepmdU::compute_scalar() {
  invoked_scalar = update->ntimestep;
  int dim = 0;
  double* u_ptr = (double*)pair->extract("u", dim);
  if (u_ptr) {
    scalar = *u_ptr;
  } else {
    scalar = 0.0;
  }
  return scalar;
}

/* ---------------------------------------------------------------------- */

void ComputeDeepmdU::compute_peratom() {
  invoked_peratom = update->ntimestep;
  if (!peratom_flag) {
    return;
  }

  // grow the per-atom array if necessary, sized to atom->nmax
  if (atom->nmax > nmax) {
    memory->destroy(tensor);
    nmax = atom->nmax;
    memory->create(tensor, nmax, dim_uparam, "deepmd/u:tensor");
    array_atom = tensor;
  }

  int nlocal = atom->nlocal;
  int dim = 0;
  // The pair exposes the row-major (nlocal, dim_uparam) mlu_model
  // prediction; without one the columns read as zero.
  double* u_ptr = (double*)pair->extract("uparam", dim);
  bool have_uparam = u_ptr && dim == dim_uparam;
  if (!have_uparam) {
    // the attached property model keeps its own prediction in "mlu_uparam"
    u_ptr = (double*)pair->extract("mlu_uparam", dim);
    have_uparam = u_ptr && dim == dim_uparam;
  }
  for (int ii = 0; ii < nlocal; ++ii) {
    for (int jj = 0; jj < dim_uparam; ++jj) {
      array_atom[ii][jj] = have_uparam ? u_ptr[ii * dim_uparam + jj] : 0.0;
    }
  }
}
