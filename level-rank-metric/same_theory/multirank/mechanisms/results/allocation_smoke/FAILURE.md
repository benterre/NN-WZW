Initial smoke failed before optimization because the legacy SciPy seed argument only accepts32-bit seeds. Repaired by passing an explicit NumPy Generator. No scientific selection was made.
