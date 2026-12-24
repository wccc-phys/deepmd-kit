// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef LAMMPS_VERSION_NUMBER
#error Please define LAMMPS_VERSION_NUMBER to yyyymmdd
#endif

#ifdef PAIR_CLASS

PairStyle(deepmd, PairDeepMD)

#else

#ifndef LMP_PAIR_NNP_H
#define LMP_PAIR_NNP_H

#ifdef DP_USE_CXX_API
#ifdef LMPPLUGIN
#include "DeepMLU.h"
#include "DeepPot.h"
#else
#include "deepmd/DeepMLU.h"
#include "deepmd/DeepPot.h"
#endif
#define DEEPMD_HAS_MLU_MODEL 1
namespace deepmd_compat = deepmd;
#else
#define DEEPMD_HAS_MLU_MODEL 0
#ifdef LMPPLUGIN
#include "deepmd.hpp"
#else
#include "deepmd/deepmd.hpp"
#endif
namespace deepmd_compat = deepmd::hpp;
#endif

#include <deque>
#include <iostream>
#include <map>

#include "pair_base.h"
#define FLOAT_PREC double

namespace LAMMPS_NS {
class PairDeepMD : public PairDeepBaseModel {
 public:
  PairDeepMD(class LAMMPS*);
  ~PairDeepMD() override;
  void settings(int, char**) override;
  void coeff(int, char**) override;
  void init_style() override;
  void compute(int, int) override;
  int pack_reverse_comm(int, int, double*) override;
  void unpack_reverse_comm(int, int*, double*) override;
  double eval_energy_with_fparam(const std::vector<double>& fparam_override);
  double eval_energy_with_uparam(const std::vector<double>& uparam_override);

 protected:
  virtual int model_device() { return get_node_rank(); }
  // The first model of the ensemble, which drives the dynamics, and the
  // others, evaluated at the steps that write the model deviation.
  deepmd_compat::DeepPot deep_pot;
  std::deque<deepmd_compat::DeepPot> ensemble;
  // Assemble the send/recv swap metadata (a comm-only neighbor list; its
  // geometry fields are unused) for the device-resident message-passing path,
  // where ghost features are exchanged across ranks inside the forward pass.
  deepmd_compat::InputNlist make_comm_nlist();

#if DEEPMD_HAS_MLU_MODEL
  deepmd_compat::DeepMLU mlu_model;
  /**
   * @brief Evaluate the mlu_model on the current atoms and derive the uparam
   * handed to the energy model.
   *
   * Shared by the host pair style and the Kokkos one.  The atoms (coordinates,
   * types and tags) must be up to date on the host.
   *
   * @param mlu_lmp_list Full neighbor list of the local atoms, carrying the
   *                    extended-to-local mapping when there is one.
   * @param ago Number of steps since the neighbor list was built.
   */
  void compute_mlu_model(const deepmd_compat::InputNlist& mlu_lmp_list,
                         const int ago, const std::vector<double>& x_flat,
                         const std::vector<int>& atype_lmp);
#endif

  // The model carries a long-range module, which reads the cell of a
  // periodic system and no cell for a non-periodic one.
  bool long_range = false;
};

}  // namespace LAMMPS_NS

#endif
#endif
