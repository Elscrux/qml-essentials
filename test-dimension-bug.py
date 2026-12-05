import numpy as np

# Simulating what happens when accessing dimensions on different rank tensors
class MockShape:
    def __init__(self, dims):
        self.dims = dims
    def dimensions(self, i):
        if i < len(self.dims):
            return self.dims[i]
        return 0  # XLA likely returns 0 for out-of-bounds dimension access

# Test cases
print("Testing dimension access:")
print()

# 2D matrix [2, 2]
shape_2d = MockShape([2, 2])
print(f"2D shape [2,2]:")
print(f"  dim(0)={shape_2d.dimensions(0)}, dim(1)={shape_2d.dimensions(1)}")
print(f"  m={shape_2d.dimensions(0)}, k={shape_2d.dimensions(1)}, n would be from RHS")
print()

# 1D vector [2]
shape_1d = MockShape([2])
print(f"1D shape [2]:")
print(f"  dim(0)={shape_1d.dimensions(0)}, dim(1)={shape_1d.dimensions(1)}")
print(f"  If we try m=dim(0), k=dim(1): m={shape_1d.dimensions(0)}, k={shape_1d.dimensions(1)}")
print(f"  ** BUG: k becomes 0 for 1D tensors! **")
print()

# What about [2,2,2,2]?
shape_4d = MockShape([2, 2, 2, 2])
print(f"4D shape [2,2,2,2]:")
print(f"  dim(0)={shape_4d.dimensions(0)}, dim(1)={shape_4d.dimensions(1)}")
print(f"  m=dim(0)={shape_4d.dimensions(0)}, k=dim(1)={shape_4d.dimensions(1)}")
