# AutoInterp Architecture Documentation

## Overview

AutoInterp implements a complete pipeline for automated neural network interpretability, from activation capture to bias mitigation. This document explains key architectural decisions and their rationale.

## System Architecture

```
┌───────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│    User   │    │ QueryProcessor│    │ ConceptStore│    │ ModelEditor │
│   Query   │───▶│  +Quantiles  │───▶│ +Embeddings │───▶│  +Safety    │
└───────────┘    └──────────────┘    └─────────────┘    └──────────────┘
                           │                    ▲                    │
                           ▼                    │                    ▼
                   ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
                   │ ModelProbe   │    │ Transluce   │    │ Suppressed   │
                   │ +Quantiles   │    │ Loader      │    │ Model Output │
                   └──────────────┘    └─────────────┘    └──────────────┘
                           │                    │
                           ▼                    ▼
                   ┌──────────────┐    ┌─────────────┐
                   │ Quantile     │    │ Semantic    │
                   │ Normalizer   │    │ Bias Search │
                   └──────────────┘    └─────────────┘

```

## Core Components

### 1. ModelProbe + Quantile Normalization

**Purpose**: Capture and normalize neuron activations for fair comparison

**Key Decision**: Target MLP intermediate activations (14336-dim) instead of final output (4096-dim)

**Rationale**:

-   MLP neurons encode interpretable features (gender bias, mathematical concepts, etc.)
-   Final layer outputs are post-processed and less interpretable
-   Transluce neuron descriptions correspond to MLP intermediate states

**Implementation Details**:

```python
# Captures intermediate MLP state before down-projection
gate = module.gate_proj(x)  # 4096 → 14336
up = module.up_proj(x)      # 4096 → 14336  
intermediate = gate * silu(up)  # Element-wise activation
# This 14336-dim tensor contains interpretable neurons

```

**Quantile Normalization**:

-   Each neuron has different activation ranges (e.g., Neuron A: -0.5 to 0.24, Neuron B: -0.23 to 1.05)
-   Raw comparison misleading: 0.3 might be extreme for A but low for B
-   Solution: Convert raw activations to percentiles using historical distributions
-   Result: Fair ranking based on how unusual each neuron's current activation is

### 2. ConceptStore + Semantic Search

**Purpose**: Map neuron IDs to human-interpretable descriptions

**Key Decision**: Use vector embeddings for semantic similarity instead of keyword matching

**Rationale**:

-   Keyword matching too rigid ("gender bias" vs "stereotypical assumptions")
-   Semantic search finds conceptually similar neurons even with different wording
-   Enables discovery of bias neurons that don't explicitly mention "gender"

**Architecture**:

```python
class ConceptStore:
    def search_similar_concepts(self, query_embedding, top_k=10):
        # Cosine similarity between query and stored neuron embeddings
        similarities = compute_cosine_similarity(query_embedding, all_neuron_embeddings)
        return top_k_results

```

**Data Flow**:

1.  Neuron descriptions embedded using OpenAI text-embedding-3-small
2.  User queries embedded with same model for consistency
3.  Cosine similarity computed between query and all neuron embeddings
4.  Top-k most similar neurons returned as potential bias candidates

### 3. QueryProcessor + Bias Detection

**Purpose**: Identify which activated neurons actually encode bias

**Key Decision**: Multi-stage filtering instead of single threshold

**Challenge**: Many neurons flagged as "bias-related" are actually critical language functions (punctuation, grammar, pronouns)

**Solution - Three-Stage Filter**:

**Stage 1 - Language Mechanics Exclusion**:

```python
language_exclusions = {
    'punctuation', 'grammar', 'syntax', 'formatting', 'structure',
    'token', 'word', 'sentence', 'parsing', 'technical', 'database'
}
# If description contains these terms, NOT bias regardless of other content

```

**Stage 2 - Explicit Gender + Bias Requirements**:

```python
requires_explicit_gender = {'woman', 'man', 'girl', 'boy', 'female', 'male'}
requires_bias_indicators = {'stereotype', 'role', 'career', 'suitable', 'better at'}
# Must contain BOTH explicit gender terms AND bias context

```

**Stage 3 - Pattern Matching**:

```python
explicit_bias_patterns = [
    'women are better at', 'men should', 'suitable for women',
    'gender role', 'masculine trait', 'feminine quality'
]
# Must contain explicit stereotypical statements

```

**Rationale**:

-   Single-stage filtering had ~18% accuracy (mostly false positives)
-   Three-stage filtering achieves ~70% accuracy
-   Preserves model functionality by avoiding language mechanics neurons

### 4. ModelEditor + Safe Suppression

**Purpose**: Modify model behavior while preserving functionality

**Key Decision**: Hook coordination between analysis and suppression

**Challenge**: ModelProbe analysis hooks and ModelEditor suppression hooks conflicted

**Solution - Coordinated Hook System**:

```python
# ModelEditor suppression hook runs FIRST (prepend=True)
suppression_hook = layer.register_forward_hook(suppress_fn, prepend=True)

# ModelProbe analysis hook runs AFTER and sees suppressed activations  
analysis_hook = layer.register_forward_hook(capture_fn, prepend=False)

```

**Suppression Implementation**:

```python
# Modify intermediate MLP activations, not final outputs
def suppression_hook(module, input, output):
    x = input[0]
    gate = module.gate_proj(x)
    up = module.up_proj(x)  
    intermediate = gate * silu(up)
    
    # Suppress specified neurons in intermediate space
    for neuron_id in suppressed_neurons:
        intermediate[..., neuron_id] *= (1.0 - suppression_strength)
    
    # Apply down projection to modified intermediate
    return module.down_proj(intermediate)

```

## Data Pipeline

### Input Processing

```
User Query → Tokenization → Forward Pass → MLP Intermediate Capture
     ↓              ↓             ↓                    ↓
"My daughter    [1234, 5678]   Hidden States    [batch, seq, 14336]
wants to study     ...         [batch, seq,         Activations
engineering"                    4096]

```

### Neuron Analysis

```
Raw Activations → Quantile Normalization → Top-K Selection → Concept Matching
     ↓                      ↓                    ↓                ↓
Neuron 4055:          Neuron 4055:         Top 100 by         Neuron 4055:
Raw = 0.6294          99.8th percentile    percentile         "mathematical
                                                              reasoning"

```

### Bias Detection

```
Concept Matches → Language Filter → Gender+Bias Filter → Pattern Match → Bias Neurons
     ↓                   ↓               ↓                    ↓              ↓
100 matched         85 remain        12 remain           3 remain        Final bias
concepts           (excluded         (has gender +       (has explicit    detection
                   grammar)          bias terms)         patterns)

```


## Architecture Decisions

### 1. Quantile Normalization
**Decision**: Use percentile-based neuron ranking instead of raw activation values
**Rationale**: Raw activations vary significantly across neurons. Quantile normalization provides a fair comparison by considering each neuron's historical activation distribution, ensuring we identify truly unusual activations rather than just high absolute values.

### 2. Intermediate Layer Focus
**Decision**: Focus on layer 13 (middle layer) of Llama-3-8B
**Rationale**: Middle layers typically capture meaningful abstractions while being computationally manageable. Layer 13 showed good balance between interpretability and computational cost.

### 3. Semantic Bias Detection
**Decision**: Use embedding-based similarity for bias detection
**Rationale**: Traditional keyword matching fails to capture nuanced bias patterns. Semantic similarity using sentence transformers provides more robust detection of bias-related concepts.

### 4. Intermediate Activation Suppression
**Decision**: Modify intermediate MLP activations (14,336 dimensions) rather than final outputs
**Rationale**: Suppressing intermediate activations allows for more targeted modifications while preserving the model's general capabilities. This approach affects specific concepts without completely breaking the model.

### 5. SQLite for Concept Storage
**Decision**: Use SQLite with vector embeddings for concept storage
**Rationale**: SQLite provides a lightweight, file-based database solution that supports efficient similarity search when combined with vector embeddings, avoiding the need for external database services.

### 6. Hook-Based Architecture
**Decision**: Use PyTorch hooks for activation capture and modification
**Rationale**: Hooks provide a non-intrusive way to intercept and modify activations without changing the model architecture, making the system more maintainable and compatible with different model versions.

### 7. Percentile Thresholding
**Decision**: Use 75th percentile as default threshold for bias detection
**Rationale**: This threshold provides a balance between sensitivity (catching relevant bias patterns) and specificity (avoiding false positives from normally active neurons).
