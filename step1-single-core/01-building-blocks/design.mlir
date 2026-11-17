module {
  aie.device(npu1_1col) {
    %logical_core = aie.logical_tile<CoreTile>(0, 2)
    %buff = aie.buffer(%logical_core) {sym_name = "buff"} : memref<48xi32> 
    %core_0_2 = aie.core(%logical_core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1_0 = arith.constant 1 : index
      scf.for %arg0 = %c0 to %c1 step %c1_0 {
        %c0_1 = arith.constant 0 : index
        %c48 = arith.constant 48 : index
        %c1_2 = arith.constant 1 : index
        scf.for %arg1 = %c0_1 to %c48 step %c1_2 {
          %c0_i32 = arith.constant 0 : i32
          memref.store %c0_i32, %buff[%arg1] : memref<48xi32>
        }
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<48xi32>) {
    }
  }
}

