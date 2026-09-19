From some Claude code sessions looking at finite width. 

Quick update on the WZW/duality project. We have been reframing the paper around a more pointed physics-for-AI question: what does an exact duality actually buy us when the same physics is represented by different neural/CFT frames? In particular, we are now looking at representation geometry, transfer, compression, finite-width effects, and computational efficiency under level-rank duality.

A few new results have come together:

Finite width: for the finite-feature realizations we can now derive the correlators analytically as exact polynomials in \(1/W\), rather than relying on noisy Monte Carlo fits. For the Cartan two-point function the bias is exactly \(a/W\), with the two equivalent realizations having the same asymptotic exponent but a factor-9 difference in the leading coefficient. We have extended the exact calculation to \(JJJ\), \(JJJJ\), connected \(JJJJ\), and \(TJJ\). The polynomial degree is the same in the two frames, but the coefficients are generally frame dependent. This is nice evidence that exact physical equivalence does not imply identical finite-width convergence. We also found that regulator effects can dominate finite-width effects, so we are separating those two limits explicitly rather than treating all deviation from the CFT as “finite-width error.”
Compression: we reran the finite-rank CAR comparison with both \(SU(2)_3\) and \(SU(3)_2\) treated at the same descendant cutoff and scored against the same physical bilinear invariant. At tolerance \(0.30\), the \(SU(2)_3\) frame reaches the target at rank \(m=12\), whereas the \(SU(3)_2\) frame does not reach it anywhere on the tested grid. Interestingly, the \(SU(3)_2\) approximation actually worsens with increasing rank even on training data, so this is not just held-out overfitting. At looser tolerances the two frames are comparable. So the current evidence is not “duality implies compression,” but rather that finite-resource efficiency can depend strongly on the chosen duality frame and on the task/tolerance.

New level-rank block family: we found and hardened a uniform \((F,F,\bar F,\bar F)\) four-point sector for all four tested pairs

$$ SU(2)_3\leftrightarrow SU(3)_2,\quad SU(2)_4\leftrightarrow SU(4)_2,\quad SU(2)_5\leftrightarrow SU(5)_2,\quad SU(3)_4\leftrightarrow SU(4)_3. $$

The pairing is nondegenerate and fixed by monodromy, with independent KZ construction, simultaneous \(R_0/R_1\) horizontality, \(M_0/M_1/M_\infty\) checks, a second algebraic solver, and basis-covariance tests all passing. The uniform \(U(1)\) factor is

$$ f(x)=x^{1/(NK)}(1-x)^{-1/(NK)}, $$

and the \(s\)-channel pairing is

$$ \mathrm{Sym}^2_N\leftrightarrow \Lambda^2_K,\qquad \Lambda^2_N\leftrightarrow \mathrm{Sym}^2_K. $$

This gives us a much better basis for asking whether compression behavior is systematic across multiple dual pairs, rather than relying only on the original \(SU(2)_3/SU(3)_2\) example.

Transfer-learning framing: I think we should now present the old transfer experiment as evidence for a broader hypothesis rather than as a standalone finite statement: namely, that exact physical correspondences can act as externally supplied representation maps and reduce the target-side calibration needed to align dual models. We should still be careful not to claim that dualities universally improve transfer learning.