-- SPDX-License-Identifier: Apache-2.0
import Lake
open Lake DSL

package amdcverify where

@[default_target]
lean_lib AMDGPU where
  moreLeanArgs := #["-s512000"]
  globs := #[
    .submodules `Core,
    .submodules `Assumption,
    .submodules `Lemmas,
    .submodules `Tactics,
    .submodules `Kernels,
    .submodules `Tests
  ]
