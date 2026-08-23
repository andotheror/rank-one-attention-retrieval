# Nearest Neighbor at Every Length: Rank-One Softmax and Hardmax Transformers

## Abstract

Can a fixed low-rank Transformer retrieve the nearest token at every context length? A recent one-layer lower bound conjectures that the answer is no. We separate three versions of this question and settle each one. First, for standard softmax attention and iid spherical tokens, a two-block rank-one Transformer attains arbitrarily small expected squared error uniformly over every context length. Its width and head count are independent of length and accuracy. The construction extracts the exact code $N/(N+1)$ with uniform attention, retrieves on a finite prefix, and switches to the query itself in the statistically consistent tail. Second, two hardmax blocks retrieve exactly on every input with a unique nearest neighbor. Gated MLPs compile coordinate broadcasts into exact dot products, and every query, key, value, and output projection remains rank one. A new adversarial lower bound shows that one hardmax block in the same unpositioned model cannot be exact at all lengths at any rank below the data dimension, even with arbitrarily many heads and arbitrary pointwise postprocessing. Third, no fixed continuous softmax Transformer, even at full rank, has worst-case error below one uniformly over all contexts. The proof compares same-length unmasked self-attention inputs whose empirical measures converge while their targets remain antipodal. Thus low rank is not the all-length obstruction. The decisive boundaries are depth, the error quantifier, and whether attention can make a discontinuous selection.

## Main results

**Theorem.** For every $d\geq3$ and $\epsilon\in(0,1)$, there is a two-block unmasked softmax Transformer such that:

- every query, key, value, and output projection has rank at most one
- the residual width is $3d+4$
- the two blocks have respectively $d+1$ and $d$ heads
- each ReGLU MLP has width $2d$.

Its architecture and weights are independent of $N$, and it satisfies the uniform expected-squared-error bound stated in the paper.

**Theorem.** For every $d$, a two-block unmasked hardmax Transformer retrieves the nearest-neighbor target exactly for every $N$ and every input with a unique maximizer. Every attention projection has rank at most one. Its residual width is $2d+3$, each attention layer has $d$ heads, and its scoring MLP has width $2d$.

**Theorem.** Fix $d\geq2$ and $r<d$. Consider any one-block unpositioned hardmax Transformer with finitely many heads, effective query-key rank at most $r$ in every head, residual connections, and an arbitrary pointwise postprocessor. There is a context with a unique nearest neighbor on which it fails to retrieve exactly. This remains true with full-rank value and output maps and average-over-maximizers hardmax.

**Theorem.** Let $d\geq2$, and let $T$ be any fixed finite unmasked softmax Transformer with continuous pointwise maps and bounded inputs. If 

$$
 \sup_{N,X,y}\\|T_N(X,y)-f_N(X,y)\\|_2\leq\delta 
$$

 over contexts with a unique nearest neighbor, then $\delta\geq1$. The result is independent of attention rank, width, and depth.

## Keywords

transformers, attention, softmax, hardmax, nearest-neighbor retrieval, low-rank, expressivity, context length

## Files

- `main_old_2026-07-29.pdf`, the paper as first published, with its OpenTimestamps proof `main_old_2026-07-29.pdf.ots`.
- `main.pdf`, the current version.
- source: `iclr2026_conference.bst`, `iclr2026_conference.sty`, `main.tex`, `math_commands.tex`, `references.bib`.
- also: `artifact.zip`.
