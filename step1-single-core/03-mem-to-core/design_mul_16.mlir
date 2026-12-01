module {
  aie.device(npu1_1col) {
    %logical_core = aie.logical_tile<CoreTile>(?, ?)
    %logical_shim_noc = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_shim_noc_0 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in(%logical_shim_noc, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>  
    aie.objectfifo @out(%logical_core, {%logical_shim_noc_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>  
    %0 = aie.core(%logical_core) {
      %c0 = arith.constant 0 : index
      %c9223372036854775807 = arith.constant 9223372036854775807 : index
      %c1 = arith.constant 1 : index
      scf.for %arg0 = %c0 to %c9223372036854775807 step %c1 {
        %1 = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        %2 = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
        %c0_1 = arith.constant 0 : index
        %c16 = arith.constant 16 : index
        %c1_2 = arith.constant 1 : index
        scf.for %arg1 = %c0_1 to %c16 step %c1_2 {
          %3 = memref.load %1[%arg1] : memref<16xi32>
          %c3_i32 = arith.constant 3 : i32
          %4 = arith.muli %3, %c3_i32 : i32
          memref.store %4, %2[%arg1] : memref<16xi32>
        }
        aie.objectfifo.release @in(Consume, 1)
        aie.objectfifo.release @out(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<48xi32>, %arg1: memref<48xi32>) {
      %1 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%arg0 : memref<48xi32> offset = 0 len = 48 sizes = [1, 1, 1, 48] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%1)
      %2 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%arg1 : memref<48xi32> offset = 0 len = 48 sizes = [1, 1, 1, 48] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%2)
      aiex.dma_await_task(%2)
      aiex.dma_free_task(%1)
      aiex.dma_free_task(%2)
    }
  }
}

