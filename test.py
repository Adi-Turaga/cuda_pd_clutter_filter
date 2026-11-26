import numpy as np
from clutter_filter import ClutterFilterContext

A = np.array([
    [1 + 1j,  2 + 2j],
    [1 - 1j, -2 + 2j],
    [0,       3 + 4j],
], dtype=np.complex128, order="F")

ctx = ClutterFilterContext()
ctx.init(A)
ctx.process()

weak = ctx.filter(tissue_modes=1, noise_modes=0)
strong = ctx.filter(tissue_modes=0, noise_modes=1)

np.testing.assert_allclose(weak, [2, 2, 0], atol=1e-10)
np.testing.assert_allclose(strong, [8, 8, 25], atol=1e-10)

ctx.destroy()
print("PASS")