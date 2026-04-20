# NeuronBlade
NeuronBlade implements 19 abliteration techniques (including 5 novel approaches) to remove common elements that LLMs generate repetitively, with minimal damage to the underlying model's reasoning, perplexity, and general capabilities. Built for Qwen3.5-4B's hybrid linear/full-attention architecture.
---

**Winning technique**: Embedding Surgery (0.8) + Harmonic Dampening + Orthogonal Projection (top 4 layers)

---

### Key Discoveries

1. **Embedding Surgery is near-lossless**: Modifying <0.01% of embedding parameters achieves 89-100% name bias reduction with zero measurable quality impact.

2. **Harmonic Dampening improves perplexity**: Novel FFT-based technique actually *improved* model quality while reducing bias — the first technique to show this property.

3. **The PPL Cliff**: There is a sharp phase transition between gentle techniques (PPL ≈ 13.2) and aggressive full-layer orthogonal projection (PPL ≈ 27.7). No technique occupies the middle ground.

4. **Layer 31 dominance**: Name generation decisions are encoded primarily in the final transformer layer (signal strength 10.84 vs 7.95 for layer 30).

5. **Last-token activations**: Name bias is encoded at the last token position, not distributed across the sequence. Mean-pooled probing produces negligible signal (~1.0001).

---

## Techniques

### Tier 1 (Required)
- **Norm-Preserving Biprojection**: Projects out concept direction while preserving weight matrix norms
- **Single-Pass Deterministic**: Rank-constrained perturbation in a single deterministic pass

### Tier 2 (Proven)
- **Orthogonal Projection**: Projects weight matrices onto the orthogonal complement of the concept direction. Best traditional technique.
- **Embedding Surgery**: Directly modifies token embeddings by blending toward generic reference. **Best overall** — near-zero model damage.
- **Directional Ablation**: Subtracts scaled concept component from weights
- **Activation Steering**: Modifies weights to steer activations away from concept
- **Rank-1 Perturbation**: Minimal rank-1 update to reduce concept alignment
- **Spectral Filtering**: SVD-based removal of concept-aligned singular vectors

### Novel Techniques (Discovered in this research)
- **Harmonic Resonance Dampening**: FFT-based technique that identifies and attenuates dominant frequency components along the concept direction. **First technique to improve PPL.**
- **Phase Rotation**: Rotates weight components in the concept subspace
- **Gradient Echo**: Approximates gradient-based unlearning without backpropagation
- **Synaptic Rerouting**: SVD-based pathway modification to redirect concept flow
- **Spectral Antibody**: Creates "antibody" vectors in spectral space to neutralize concept

---

## License
MIT License — Copyright (c) 2025 g023 (github.com/g023)
