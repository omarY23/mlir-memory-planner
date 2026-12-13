// One input row, two features, and two 2x2 weight matrices.
func.func @mlp(%x: memref<1x2xf32>, %w1: memref<2x2xf32>,
               %w2: memref<2x2xf32>, %out: memref<1x2xf32>) {
  %zero = arith.constant 0.0 : f32

  // A = x * w1. Matmul adds to its destination, so initialize it first.
  %a = memref.alloc() : memref<1x2xf32>
  linalg.fill ins(%zero : f32) outs(%a : memref<1x2xf32>)
  linalg.matmul ins(%x, %w1 : memref<1x2xf32>, memref<2x2xf32>)
                outs(%a : memref<1x2xf32>)

  // B = ReLU(A). Both maps use the same row and column.
  %b = memref.alloc() : memref<1x2xf32>
  linalg.generic {
    indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%a : memref<1x2xf32>) outs(%b : memref<1x2xf32>) {
  ^bb0(%value: f32, %old: f32):
    %positive = arith.maximumf %value, %zero : f32
    linalg.yield %positive : f32
  }

  // C = B * w2. A is now dead, so its storage could hold C.
  %c = memref.alloc() : memref<1x2xf32>
  linalg.fill ins(%zero : f32) outs(%c : memref<1x2xf32>)
  linalg.matmul ins(%b, %w2 : memref<1x2xf32>, memref<2x2xf32>)
                outs(%c : memref<1x2xf32>)
  memref.copy %c, %out : memref<1x2xf32> to memref<1x2xf32>

  memref.dealloc %c : memref<1x2xf32>
  memref.dealloc %b : memref<1x2xf32>
  memref.dealloc %a : memref<1x2xf32>
  return
}
