// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <stdexcept>

#include "c_api.h"
#include "c_api_internal.h"

// The ModelDevi compute helpers below are defined and explicitly instantiated
// (for double and float) in api_c/src/c_api.cc, but they are not declared in
// any header. They are re-declared here because they host the DeePUV uparam
// multi-frame guard itself: every extern "C" entry point validates the frame
// count first (see validate_model_devi_nframes in c_api.cc), so an unsupported
// nframes never reaches that guard through the public C surface. Calling the
// templates directly is the only way to exercise the guard.
template <typename VALUETYPE>
void DP_DeepPotModelDeviCompute_variant(
    DP_DeepPotModelDevi* dp,
    const int nframes,
    const int natoms,
    const VALUETYPE* coord,
    const int* atype,
    const VALUETYPE* cell,
    const VALUETYPE* fparam,
    const VALUETYPE* aparam,
    const VALUETYPE* uparam,
    double* energy,
    VALUETYPE* force,
    VALUETYPE* virial,
    VALUETYPE* atomic_energy,
    VALUETYPE* atomic_virial,
    const VALUETYPE* charge_spin);

template <typename VALUETYPE>
void DP_DeepPotModelDeviComputeNList_variant(
    DP_DeepPotModelDevi* dp,
    const int nframes,
    const int natoms,
    const VALUETYPE* coord,
    const int* atype,
    const VALUETYPE* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const VALUETYPE* fparam,
    const VALUETYPE* aparam,
    const VALUETYPE* uparam,
    double* energy,
    VALUETYPE* force,
    VALUETYPE* virial,
    VALUETYPE* atomic_energy,
    VALUETYPE* atomic_virial,
    const VALUETYPE* charge_spin);

namespace {

constexpr char model_devi_nframes_error[] =
    "DeePMD-kit Error: Model-deviation C APIs support exactly one frame.";

template <typename MODEL, typename INVOKE, typename CHECK_OK>
void expect_model_devi_frame_error(const INVOKE& invoke,
                                   const CHECK_OK& check_ok) {
  // Same discipline as test_deepmd_exception.cc: a fresh error carrier for
  // every invoke, so a stale exception can never mask a wrapper that forgot
  // to validate its own frame count.
  MODEL model;
  ASSERT_NO_THROW(invoke(&model));

  const char* error = check_ok(&model);
  ASSERT_NE(error, nullptr);
  EXPECT_STREQ(error, model_devi_nframes_error);
  DP_DeleteChar(error);
}

template <typename INVOKE>
void expect_model_devi_no_error(const INVOKE& invoke) {
  DP_DeepPotModelDevi model;
  ASSERT_NO_THROW(invoke(&model));

  const char* error = DP_DeepPotModelDeviCheckOK(&model);
  ASSERT_NE(error, nullptr);
  // The backend-less default model turns the compute into a no-op
  // (DeepPotModelDevi::compute returns immediately while numb_models == 0),
  // so the single-frame uparam input is accepted without leaving an error.
  EXPECT_STREQ(error, "");
  DP_DeleteChar(error);
}

}  // namespace

// The uparam-capable ModelDevi entries all begin with
// `if (!validate_model_devi_nframes(dp, nframes)) return;` (verified by grep
// over DP_DeepPotModelDeviCompute2/Computef2/Compute3/Computef3 and the
// ComputeNList2/NListf2/NList3/NListf3 relatives in c_api.cc). Because that
// validation runs first, an unsupported frame count is always reported
// through DP_*CheckOK, and the variant-level
// `throw std::runtime_error("nframes > 1 with uparam is not supported yet")`
// stays unreachable from the public C surface; it is covered directly in
// TestUparamMultiFrameGuard below.

class TestUparamFrameGuardCompute2 : public ::testing::TestWithParam<int> {};

TEST_P(TestUparamFrameGuardCompute2, rejects_non_single_frame_uparam) {
  constexpr int natoms = 1;
  const double coord[natoms * 3] = {0.0, 0.0, 0.0};
  const int atype[natoms] = {0};
  // Non-null but otherwise unused: only the guards read this pointer.
  double uparam = 3.0;

  expect_model_devi_frame_error<DP_DeepPotModelDevi>(
      [&](DP_DeepPotModelDevi* model) {
        DP_DeepPotModelDeviCompute2(model, GetParam(), natoms, coord, atype,
                                    /*cell=*/nullptr, /*fparam=*/nullptr,
                                    /*aparam=*/nullptr, /*uparam=*/&uparam,
                                    /*energy=*/nullptr, /*force=*/nullptr,
                                    /*virial=*/nullptr,
                                    /*atomic_energy=*/nullptr,
                                    /*atomic_virial=*/nullptr);
      },
      [](DP_DeepPotModelDevi* model) {
        return DP_DeepPotModelDeviCheckOK(model);
      });
}

INSTANTIATE_TEST_SUITE_P(UnsupportedFrameCounts,
                         TestUparamFrameGuardCompute2,
                         ::testing::Values(2, 3, 0, -1));

class TestUparamFrameGuardComputef2 : public ::testing::TestWithParam<int> {};

TEST_P(TestUparamFrameGuardComputef2, rejects_non_single_frame_uparam) {
  constexpr int natoms = 1;
  const float coordf[natoms * 3] = {0.0F, 0.0F, 0.0F};
  const int atype[natoms] = {0};
  float uparam = 3.0F;

  expect_model_devi_frame_error<DP_DeepPotModelDevi>(
      [&](DP_DeepPotModelDevi* model) {
        DP_DeepPotModelDeviComputef2(model, GetParam(), natoms, coordf, atype,
                                     /*cell=*/nullptr, /*fparam=*/nullptr,
                                     /*aparam=*/nullptr, /*uparam=*/&uparam,
                                     /*energy=*/nullptr, /*force=*/nullptr,
                                     /*virial=*/nullptr,
                                     /*atomic_energy=*/nullptr,
                                     /*atomic_virial=*/nullptr);
      },
      [](DP_DeepPotModelDevi* model) {
        return DP_DeepPotModelDeviCheckOK(model);
      });
}

INSTANTIATE_TEST_SUITE_P(UnsupportedFrameCounts,
                         TestUparamFrameGuardComputef2,
                         ::testing::Values(2, 3, 0, -1));

class TestUparamFrameGuardComputeNList3 : public ::testing::TestWithParam<int> {
};

TEST_P(TestUparamFrameGuardComputeNList3, rejects_non_single_frame_uparam) {
  constexpr int natoms = 1;
  const double coord[natoms * 3] = {0.0, 0.0, 0.0};
  const int atype[natoms] = {0};
  double uparam = 3.0;
  DP_Nlist nlist;

  expect_model_devi_frame_error<DP_DeepPotModelDevi>(
      [&](DP_DeepPotModelDevi* model) {
        DP_DeepPotModelDeviComputeNList3(
            model, GetParam(), natoms, coord, atype,
            /*cell=*/nullptr, /*nghost=*/0, /*nlist=*/&nlist, /*ago=*/0,
            /*fparam=*/nullptr, /*aparam=*/nullptr, /*uparam=*/&uparam,
            /*charge_spin=*/nullptr, /*energy=*/nullptr, /*force=*/nullptr,
            /*virial=*/nullptr, /*atomic_energy=*/nullptr,
            /*atomic_virial=*/nullptr);
      },
      [](DP_DeepPotModelDevi* model) {
        return DP_DeepPotModelDeviCheckOK(model);
      });
}

INSTANTIATE_TEST_SUITE_P(UnsupportedFrameCounts,
                         TestUparamFrameGuardComputeNList3,
                         ::testing::Values(2, 3, 0, -1));

class TestUparamFrameGuardComputeNListf3
    : public ::testing::TestWithParam<int> {};

TEST_P(TestUparamFrameGuardComputeNListf3, rejects_non_single_frame_uparam) {
  constexpr int natoms = 1;
  const float coordf[natoms * 3] = {0.0F, 0.0F, 0.0F};
  const int atype[natoms] = {0};
  float uparam = 3.0F;
  DP_Nlist nlist;

  expect_model_devi_frame_error<DP_DeepPotModelDevi>(
      [&](DP_DeepPotModelDevi* model) {
        DP_DeepPotModelDeviComputeNListf3(
            model, GetParam(), natoms, coordf, atype,
            /*cell=*/nullptr, /*nghost=*/0, /*nlist=*/&nlist, /*ago=*/0,
            /*fparam=*/nullptr, /*aparam=*/nullptr, /*uparam=*/&uparam,
            /*charge_spin=*/nullptr, /*energy=*/nullptr, /*force=*/nullptr,
            /*virial=*/nullptr, /*atomic_energy=*/nullptr,
            /*atomic_virial=*/nullptr);
      },
      [](DP_DeepPotModelDevi* model) {
        return DP_DeepPotModelDeviCheckOK(model);
      });
}

INSTANTIATE_TEST_SUITE_P(UnsupportedFrameCounts,
                         TestUparamFrameGuardComputeNListf3,
                         ::testing::Values(2, 3, 0, -1));

TEST(TestUparamSingleFrameAccepted, one_frame_uparam_passes_every_entry) {
  // nframes == 1 passes validate_model_devi_nframes and deactivates the
  // uparam multi-frame guard, so the uparam pointer is carried down to the
  // model access layer (a default-constructed model makes that layer a
  // no-op; see expect_model_devi_no_error).
  constexpr int natoms = 1;
  const double coord[natoms * 3] = {0.0, 0.0, 0.0};
  const float coordf[natoms * 3] = {0.0F, 0.0F, 0.0F};
  const int atype[natoms] = {0};
  double uparam = 3.0;
  float uparamf = 3.0F;
  DP_Nlist nlist;

  expect_model_devi_no_error([&](DP_DeepPotModelDevi* model) {
    DP_DeepPotModelDeviCompute2(model, 1, natoms, coord, atype,
                                /*cell=*/nullptr, /*fparam=*/nullptr,
                                /*aparam=*/nullptr, /*uparam=*/&uparam,
                                /*energy=*/nullptr, /*force=*/nullptr,
                                /*virial=*/nullptr, /*atomic_energy=*/nullptr,
                                /*atomic_virial=*/nullptr);
  });
  expect_model_devi_no_error([&](DP_DeepPotModelDevi* model) {
    DP_DeepPotModelDeviComputef2(model, 1, natoms, coordf, atype,
                                 /*cell=*/nullptr, /*fparam=*/nullptr,
                                 /*aparam=*/nullptr, /*uparam=*/&uparamf,
                                 /*energy=*/nullptr, /*force=*/nullptr,
                                 /*virial=*/nullptr, /*atomic_energy=*/nullptr,
                                 /*atomic_virial=*/nullptr);
  });
  expect_model_devi_no_error([&](DP_DeepPotModelDevi* model) {
    DP_DeepPotModelDeviComputeNList3(model, 1, natoms, coord, atype,
                                     /*cell=*/nullptr, /*nghost=*/0,
                                     /*nlist=*/&nlist, /*ago=*/0,
                                     /*fparam=*/nullptr, /*aparam=*/nullptr,
                                     /*uparam=*/&uparam,
                                     /*charge_spin=*/nullptr,
                                     /*energy=*/nullptr, /*force=*/nullptr,
                                     /*virial=*/nullptr,
                                     /*atomic_energy=*/nullptr,
                                     /*atomic_virial=*/nullptr);
  });
  expect_model_devi_no_error([&](DP_DeepPotModelDevi* model) {
    DP_DeepPotModelDeviComputeNListf3(model, 1, natoms, coordf, atype,
                                      /*cell=*/nullptr, /*nghost=*/0,
                                      /*nlist=*/&nlist, /*ago=*/0,
                                      /*fparam=*/nullptr, /*aparam=*/nullptr,
                                      /*uparam=*/&uparamf,
                                      /*charge_spin=*/nullptr,
                                      /*energy=*/nullptr, /*force=*/nullptr,
                                      /*virial=*/nullptr,
                                      /*atomic_energy=*/nullptr,
                                      /*atomic_virial=*/nullptr);
  });
}

TEST(TestUparamMultiFrameGuard, compute_variant_throws_runtime_error) {
  // The DeePUV guard lives in DP_DeepPotModelDeviCompute_variant and reports
  // through a C++ exception instead of dp->exception, unlike the entry-level
  // frame validation. It fires before any pointer range is constructed, so
  // the dummy arrays below are never read.
  constexpr int natoms = 1;
  const double coord[natoms * 3] = {0.0, 0.0, 0.0};
  const float coordf[natoms * 3] = {0.0F, 0.0F, 0.0F};
  const int atype[natoms] = {0};
  double uparam = 3.0;
  float uparamf = 3.0F;

  DP_DeepPotModelDevi model;
  EXPECT_THROW(DP_DeepPotModelDeviCompute_variant<double>(
                   &model, 2, natoms, coord, atype,
                   /*cell=*/nullptr, /*fparam=*/nullptr, /*aparam=*/nullptr,
                   /*uparam=*/&uparam, /*energy=*/nullptr, /*force=*/nullptr,
                   /*virial=*/nullptr, /*atomic_energy=*/nullptr,
                   /*atomic_virial=*/nullptr, /*charge_spin=*/nullptr),
               std::runtime_error);
  EXPECT_THROW(DP_DeepPotModelDeviCompute_variant<float>(
                   &model, 3, natoms, coordf, atype,
                   /*cell=*/nullptr, /*fparam=*/nullptr, /*aparam=*/nullptr,
                   /*uparam=*/&uparamf, /*energy=*/nullptr, /*force=*/nullptr,
                   /*virial=*/nullptr, /*atomic_energy=*/nullptr,
                   /*atomic_virial=*/nullptr, /*charge_spin=*/nullptr),
               std::runtime_error);
  // The guard throws instead of recording an error on the handle.
  const char* error = DP_DeepPotModelDeviCheckOK(&model);
  ASSERT_NE(error, nullptr);
  EXPECT_STREQ(error, "");
  DP_DeleteChar(error);
}

TEST(TestUparamMultiFrameGuard,
     nlist_variant_reports_frame_error_before_uparam_guard) {
  // DP_DeepPotModelDeviComputeNList_variant runs the exactly-one-frame
  // validation before its uparam guard, so a multi-frame uparam request is
  // still reported through DP_*CheckOK even on this direct path -- and the
  // variant's runtime_error branch is unreachable for every frame count.
  constexpr int natoms = 1;
  const double coord[natoms * 3] = {0.0, 0.0, 0.0};
  const int atype[natoms] = {0};
  double uparam = 3.0;
  DP_Nlist nlist;

  DP_DeepPotModelDevi model;
  EXPECT_NO_THROW(DP_DeepPotModelDeviComputeNList_variant<double>(
      &model, 2, natoms, coord, atype, /*cell=*/nullptr, /*nghost=*/0,
      /*nlist=*/&nlist, /*ago=*/0, /*fparam=*/nullptr, /*aparam=*/nullptr,
      /*uparam=*/&uparam, /*energy=*/nullptr, /*force=*/nullptr,
      /*virial=*/nullptr, /*atomic_energy=*/nullptr,
      /*atomic_virial=*/nullptr, /*charge_spin=*/nullptr));
  const char* error = DP_DeepPotModelDeviCheckOK(&model);
  ASSERT_NE(error, nullptr);
  EXPECT_STREQ(error, model_devi_nframes_error);
  DP_DeleteChar(error);
}

TEST(TestUparamMultiFrameGuard, compute_variant_defers_frames_to_callers) {
  // DP_DeepPotModelDeviCompute_variant carries only the uparam guard: for
  // frame counts it never validates, nframes <= 1 leaves the guard inactive
  // and the call proceeds to the (no-op) model access layer. The extern "C"
  // entries own the exactly-one-frame validation for this helper.
  constexpr int natoms = 1;
  const double coord[natoms * 3] = {0.0, 0.0, 0.0};
  const float coordf[natoms * 3] = {0.0F, 0.0F, 0.0F};
  const int atype[natoms] = {0};
  double uparam = 3.0;
  float uparamf = 3.0F;

  DP_DeepPotModelDevi model;
  EXPECT_NO_THROW(DP_DeepPotModelDeviCompute_variant<double>(
      &model, 0, natoms, coord, atype, /*cell=*/nullptr, /*fparam=*/nullptr,
      /*aparam=*/nullptr, /*uparam=*/&uparam, /*energy=*/nullptr,
      /*force=*/nullptr, /*virial=*/nullptr, /*atomic_energy=*/nullptr,
      /*atomic_virial=*/nullptr, /*charge_spin=*/nullptr));
  EXPECT_NO_THROW(DP_DeepPotModelDeviCompute_variant<float>(
      &model, -1, natoms, coordf, atype, /*cell=*/nullptr, /*fparam=*/nullptr,
      /*aparam=*/nullptr, /*uparam=*/&uparamf, /*energy=*/nullptr,
      /*force=*/nullptr, /*virial=*/nullptr, /*atomic_energy=*/nullptr,
      /*atomic_virial=*/nullptr, /*charge_spin=*/nullptr));
  const char* error = DP_DeepPotModelDeviCheckOK(&model);
  ASSERT_NE(error, nullptr);
  EXPECT_STREQ(error, "");
  DP_DeleteChar(error);
}

TEST(TestDeepPotUparamNoGuard, single_model_c_api_has_no_uparam_frame_limit) {
  // The single-model DeepPot C API has no uparam frame restriction:
  // DP_DeepPotCompute2/Computef2 (and the ComputeNList relatives) forward
  // nframes straight into DP_DeepPotCompute_variant, which sizes uparam_ as
  // nframes * dim_uparam() and lets the backend evaluate the frames
  // natively. There is neither validate_model_devi_nframes nor an uparam
  // guard on this path.
  //
  // A non-throwing smoke call with nframes=2 and a uparam input would need a
  // real model fixture: a default-constructed DP_DeepPot carries a null
  // backend (std::shared_ptr<DeepPotBackend>), and deepmd::DeepPot::compute
  // dereferences that pointer before any validation, so the smoke call would
  // segfault instead of reporting anything. Skipped until such a fixture is
  // wired into this unit test.
  GTEST_SKIP() << "needs a real model backend; a default DP_DeepPot would "
                  "segfault in DeepPot::compute before reporting anything";
}
