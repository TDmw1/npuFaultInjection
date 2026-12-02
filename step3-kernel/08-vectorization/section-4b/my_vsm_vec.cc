//===- vector_scaler_mul.cc -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>
#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"

extern "C" {

void vector_scalar_mul_aie_scalar(int32_t *a, int32_t *c, int32_t *factor,
                                  int32_t N) {
  event0(); // event to mark start of function
  for (int i = 0; i < N; i++) {
    c[i] = *factor * a[i];
  }
  event1(); // event to mark end of function
}

void vector_scalar_mul_vector(int32_t *a, int32_t *c, int32_t *factor, int32_t N) {
  event0();
  constexpr int vec_factor = 16;
  int32_t *__restrict pA = a;
  int32_t *__restrict pC = c;
  const int F = N / vec_factor;
  int32_t f = *factor;
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(16)

  for (int i = 0; i < F; i++) {
    aie::vector<int32_t, vec_factor> A0 = aie::load_v<vec_factor>(pA);
    pA += vec_factor;
    aie::accum<acc64, vec_factor> acc = aie::mul(A0, f);
    aie::store_v(pC, acc.template to_vector<int32_t>(0));
    pC += vec_factor;
  }
  event1();

}

} // extern "C"


