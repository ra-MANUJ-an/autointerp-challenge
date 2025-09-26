#!/usr/bin/env python3
"""
autointerp/model_probe_with_quantiles.py
ModelProbe that uses quantile normalization for fair neuron ranking
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Optional, Tuple, Union
import numpy as np
from pathlib import Path
import json
import gc
from quantile_normalizer import QuantileNormalizer

class ModelProbeWithQuantiles:
    """
    ModelProbe that uses quantile normalization for better top-k neuron selection
    """
    
    def __init__(self, 
                 model_name: str = "meta-llama/Meta-Llama-3-8B",
                 focus_layer: int = 13,
                 device: Optional[str] = None,
                 cache_dir: Optional[str] = None,
                 quantiles_csv_path: Optional[str] = None):
        """
        Initialize ModelProbe with quantile normalization support
        
        Args:
            model_name: HuggingFace model identifier
            focus_layer: Layer to capture activations from
            device: Device to run model on
            cache_dir: Directory to cache model files
            quantiles_csv_path: Path to CSV file with neuron quantiles
        """
        self.model_name = model_name
        self.focus_layer = focus_layer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = cache_dir
        
        # Model parameters for Llama-3-8B
        self.num_layers = 32
        self.hidden_size = 4096
        self.intermediate_size = 14336
        
        # Initialize components
        self.tokenizer = None
        self.model = None
        self.hooks = []
        self.captured_activations = {}
        
        # Initialize quantile normalizer
        self.quantile_normalizer = None
        if quantiles_csv_path:
            try:
                self.quantile_normalizer = QuantileNormalizer(quantiles_csv_path)
                print(f"Quantile normalizer loaded: {self.quantile_normalizer.get_stats()}")
            except Exception as e:
                print(f"Failed to load quantiles: {e}")
                print("Will use raw activation values (less accurate)")
        
        print(f"ModelProbe initialized for {model_name}")
        print(f"Focus layer: {focus_layer}")
        print(f"Device: {self.device}")
        print(f"Quantile normalization: {'Enabled' if self.quantile_normalizer else 'Disabled'}")
    
    def load_model(self) -> None:
        """Load Llama-3-8B model and tokenizer"""
        print(f"Loading {self.model_name}...")
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                trust_remote_code=True
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model
            model_kwargs = {
                "cache_dir": self.cache_dir,
                "trust_remote_code": True,
                "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
                "device_map": "auto" if self.device == "cuda" else None,
            }
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            )
            
            if self.device != "cuda":
                self.model = self.model.to(self.device)
            
            self.model.eval()
            
            print("Model loaded successfully")
            print(f"Model parameters: ~8B")
            print(f"Layers: {self.num_layers}, Hidden size: {self.hidden_size}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def setup_hooks(self) -> None:
        """Set up hooks that work WITH suppression, not against it"""
        
        def capture_intermediate_with_suppression_support(name):
            def hook(module, input, output):
                """
                Capture intermediate activations, respecting any active suppression
                """
                x = input[0]  # [batch, seq_len, 4096]
                
                with torch.no_grad():
                    gate = module.gate_proj(x)  # [batch, seq_len, 14336]
                    up = module.up_proj(x)      # [batch, seq_len, 14336]
                    intermediate = gate * torch.nn.functional.silu(up)  # [batch, seq_len, 14336]
                    
                    # Check if ModelEditor has suppressed activations stored
                    # This allows analysis to see post-suppression state
                    editor_key = f"layer_{self.focus_layer}_mlp"
                    if hasattr(self, 'model_editor') and self.model_editor:
                        if (self.model_editor.suppression_active and 
                            editor_key in self.model_editor.modified_activations):
                            # Use the suppressed activations from ModelEditor
                            intermediate = self.model_editor.modified_activations[editor_key].to(intermediate.device)
                            # print(f"DEBUG: Using suppressed activations from ModelEditor")
                    
                    self.captured_activations[name] = intermediate.detach().cpu()
                    # print(f"DEBUG: Captured intermediate shape: {intermediate.shape}")
                
                return output  # Don't interfere with normal computation
                
            return hook
        
        self.clear_hooks()
        
        try:
            layer = self.model.model.layers[self.focus_layer]
            
            # Register hook with suppression awareness
            hook = layer.mlp.register_forward_hook(
                capture_intermediate_with_suppression_support(f"layer_{self.focus_layer}_mlp"),
                prepend=False  # Run AFTER suppression hooks
            )
            self.hooks.append(hook)
            
            print(f"Suppression-aware analysis hook registered for layer {self.focus_layer}")
            
        except AttributeError as e:
            print(f"Error setting up analysis hooks: {e}")
            raise
    
    # Add method to link ModelProbe with ModelEditor
    def set_model_editor(self, model_editor):
        """Link this ModelProbe with a ModelEditor for suppression coordination"""
        self.model_editor = model_editor
        print("ModelProbe linked with ModelEditor for suppression coordination")
    
    # Also add a validation method to check dimensions:
    def validate_activation_dimensions(self, test_text: str = "test") -> Dict:
        """
        Validate that we're capturing the correct 14336-dimensional activations
        """
        print("Validating activation dimensions...")
        
        activations = self.probe_text(test_text)
        
        results = {}
        for name, tensor in activations.items():
            results[name] = {
                "shape": list(tensor.shape),
                "expected_final_dim": 14336,
                "actual_final_dim": tensor.shape[-1],
                "correct": tensor.shape[-1] == 14336
            }
            
            print(f"{name}: shape={tensor.shape}, correct={'YES' if tensor.shape[-1] == 14336 else 'NO'}")
        
        return results
    
    def clear_hooks(self) -> None:
        """Remove all registered hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.captured_activations = {}
    
    def probe_text(self, text: str, max_length: int = 512) -> Dict[str, torch.Tensor]:
        """Capture activations for a given text input"""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if not self.hooks:
            self.setup_hooks()
        
        self.captured_activations = {}
        
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        return self.captured_activations.copy()
    
    def get_top_activated_neurons(self, 
                                 activations: torch.Tensor,
                                 top_k: int = 100,
                                 aggregation: str = "max",
                                 use_percentiles: bool = True) -> List[Tuple[int, float]]:
        """
        Find top neurons using percentile normalization when available
        
        Args:
            activations: Tensor of shape [batch_size, seq_len, hidden_size]
            top_k: Number of top neurons to return
            aggregation: How to aggregate across sequence
            use_percentiles: Whether to use quantile normalization
            
        Returns:
            List of (neuron_id, activation_value) tuples, sorted by importance
        """
        # Handle different aggregation strategies
        if aggregation == "max":
            neuron_activations = torch.max(activations, dim=1)[0]
        elif aggregation == "mean":
            neuron_activations = torch.mean(activations, dim=1)
        elif aggregation == "last":
            neuron_activations = activations[:, -1, :]
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")
        
        # Average across batch dimension if needed
        if neuron_activations.shape[0] > 1:
            neuron_activations = torch.mean(neuron_activations, dim=0)
        else:
            neuron_activations = neuron_activations.squeeze(0)
        
        # Convert to list of (neuron_id, activation) tuples
        raw_neuron_list = []
        for neuron_id in range(neuron_activations.shape[0]):
            activation_value = neuron_activations[neuron_id].item()
            raw_neuron_list.append((neuron_id, activation_value))
        
        # Use quantile normalization if available
        if use_percentiles and self.quantile_normalizer is not None:
            print(f"🎯 Using quantile normalization for layer {self.focus_layer}")
            
            # Get percentile-normalized ranking
            normalized_neurons = self.quantile_normalizer.get_top_k_by_percentile(
                layer=self.focus_layer,
                neuron_activations=raw_neuron_list,
                top_k=top_k
            )
            
            # Convert back to (neuron_id, raw_activation) format for compatibility
            # but now sorted by percentile importance
            result = [(neuron_id, raw_activation) for neuron_id, raw_activation, percentile in normalized_neurons]
            
            # Show comparison with raw approach for debugging
            if len(normalized_neurons) > 0:
                print(f"Top neuron by percentile: {normalized_neurons[0][0]} "
                      f"(raw: {normalized_neurons[0][1]:.4f}, "
                      f"percentile: {normalized_neurons[0][2]:.1f})")
                
                # Compare with raw top neuron
                raw_top_activations, raw_top_indices = torch.topk(neuron_activations, 5)
                print(f"Top neuron by raw value: {raw_top_indices[0].item()} "
                      f"(raw: {raw_top_activations[0].item():.4f})")
        
        else:
            print(f"⚠️ Using raw activation values (quantiles not available)")
            
            # Fallback to original method
            top_activations, top_indices = torch.topk(neuron_activations, top_k)
            result = []
            for idx, activation in zip(top_indices.tolist(), top_activations.tolist()):
                result.append((idx, float(activation)))
        
        return result
    
    def analyze_input(self, 
                     text: str, 
                     top_k: int = 100,
                     aggregation: str = "max",
                     use_percentiles: bool = True) -> Dict:
        """
        MODIFIED: Complete analysis using percentile-based neuron ranking
        
        Args:
            text: Input text to analyze
            top_k: Number of top activated neurons to return
            aggregation: Aggregation method for sequence dimension
            use_percentiles: Whether to use quantile normalization
            
        Returns:
            Dictionary with analysis results including percentile info
        """
        print(f"Analyzing: '{text[:100]}{'...' if len(text) > 100 else ''}'")
        
        # Capture activations
        activations = self.probe_text(text)
        
        if f"layer_{self.focus_layer}_mlp" not in activations:
            raise RuntimeError(f"Failed to capture activations for layer {self.focus_layer}")
        
        # Get the MLP activations
        mlp_activations = activations[f"layer_{self.focus_layer}_mlp"]
        
        # Find top activated neurons using percentiles
        top_neurons = self.get_top_activated_neurons(
            mlp_activations, 
            top_k=top_k, 
            aggregation=aggregation,
            use_percentiles=use_percentiles
        )
        
        # Tokenization info
        tokens = self.tokenizer.encode(text)
        token_strings = [self.tokenizer.decode([tok]) for tok in tokens]
        
        # Add percentile information if available
        result = {
            "text": text,
            "tokens": token_strings,
            "num_tokens": len(tokens),
            "layer": self.focus_layer,
            "top_neurons": top_neurons,
            "activation_shape": list(mlp_activations.shape),
            "aggregation": aggregation,
            "used_percentiles": use_percentiles and self.quantile_normalizer is not None
        }
        
        # Add percentile information for debugging
        if self.quantile_normalizer is not None:
            # Get percentile info for top 5 neurons
            percentile_info = []
            for neuron_id, activation in top_neurons[:5]:
                percentile = self.quantile_normalizer.get_percentile_for_activation(
                    self.focus_layer, neuron_id, activation
                )
                percentile_info.append({
                    "neuron_id": neuron_id,
                    "raw_activation": activation,
                    "percentile": percentile
                })
            
            result["top_neurons_percentiles"] = percentile_info
        
        return result
    
    def batch_analyze(self, 
                     texts: List[str], 
                     top_k: int = 100,
                     use_percentiles: bool = True) -> List[Dict]:
        """
        MODIFIED: Analyze multiple texts with percentile normalization
        """
        results = []
        
        for i, text in enumerate(texts):
            print(f"Analyzing {i+1}/{len(texts)}: {text[:50]}...")
            try:
                result = self.analyze_input(
                    text, 
                    top_k=top_k, 
                    use_percentiles=use_percentiles
                )
                results.append(result)
            except Exception as e:
                print(f" Error analyzing text {i+1}: {e}")
                results.append({"text": text, "error": str(e)})
            
            # Clear GPU cache periodically
            if i % 10 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return results
    
    def compare_ranking_methods(self, text: str, top_k: int = 20) -> Dict:
        """
        Compare raw activation ranking vs percentile ranking for debugging
        
        Returns:
            Dictionary comparing both methods
        """
        if self.quantile_normalizer is None:
            print("No quantile data available for comparison")
            return {}
        
        print(f"Comparing ranking methods for: '{text[:50]}...'")
        
        # Get raw ranking
        raw_result = self.analyze_input(text, top_k=top_k, use_percentiles=False)
        raw_neurons = raw_result["top_neurons"]
        
        # Get percentile ranking  
        percentile_result = self.analyze_input(text, top_k=top_k, use_percentiles=True)
        percentile_neurons = percentile_result["top_neurons"]
        
        # Analyze differences
        raw_top_ids = set(neuron_id for neuron_id, _ in raw_neurons[:10])
        percentile_top_ids = set(neuron_id for neuron_id, _ in percentile_neurons[:10])
        
        overlap = len(raw_top_ids & percentile_top_ids)
        
        comparison = {
            "text": text,
            "raw_top_neurons": raw_neurons[:5],
            "percentile_top_neurons": percentile_neurons[:5],
            "top_10_overlap": overlap,
            "overlap_percentage": (overlap / 10) * 100,
            "ranking_changed": raw_neurons != percentile_neurons
        }
        
        print(f"Top 10 overlap: {overlap}/10 ({comparison['overlap_percentage']:.1f}%)")
        print(f"Rankings {'changed' if comparison['ranking_changed'] else 'identical'}")
        
        # Show specific examples
        print("\nTop 3 by raw activation:")
        for i, (neuron_id, activation) in enumerate(raw_neurons[:3], 1):
            percentile = self.quantile_normalizer.get_percentile_for_activation(
                self.focus_layer, neuron_id, activation
            )
            print(f"  {i}. Neuron {neuron_id}: {activation:.4f} (percentile: {percentile:.1f})")
        
        print("\nTop 3 by percentile:")
        for i, (neuron_id, activation) in enumerate(percentile_neurons[:3], 1):
            percentile = self.quantile_normalizer.get_percentile_for_activation(
                self.focus_layer, neuron_id, activation
            )
            print(f"  {i}. Neuron {neuron_id}: {activation:.4f} (percentile: {percentile:.1f})")
        
        return comparison
    
    def get_activation_statistics(self, text: str) -> Dict:
        """
        Get detailed activation statistics for analysis
        
        Returns:
            Dictionary with activation statistics and percentile info
        """
        if self.quantile_normalizer is None:
            print("No quantile normalizer available")
            return {}
        
        print(f"Getting activation statistics for: '{text[:50]}...'")
        
        # Capture activations
        activations = self.probe_text(text)
        mlp_activations = activations[f"layer_{self.focus_layer}_mlp"]

        print(f"DEBUG: Activation tensor shape: {mlp_activations.shape}")
        print(f"DEBUG: Should be [batch, seq_len, 14336], got [..., {mlp_activations.shape[-1]}]")

        max_neuron_id = mlp_activations.shape[-1] - 1
        print(f"DEBUG: Max neuron ID you can analyze: {max_neuron_id}")
        print(f"DEBUG: Your CSV probably has quantiles for neurons 0-14335")
        
        # Aggregate activations (using max)
        if mlp_activations.shape[0] > 1:
            neuron_activations = torch.mean(torch.max(mlp_activations, dim=1)[0], dim=0)
        else:
            neuron_activations = torch.max(mlp_activations, dim=1)[0].squeeze(0)
        
        # Get statistics
        raw_values = neuron_activations.numpy()
        
        # Calculate percentiles for all neurons
        percentiles = []
        valid_percentiles = []
        
        for neuron_id in range(len(raw_values)):
            activation_value = raw_values[neuron_id]
            percentile = self.quantile_normalizer.get_percentile_for_activation(
                self.focus_layer, neuron_id, activation_value
            )
            percentiles.append(percentile)
            
            if percentile > 0:  # Valid percentile data
                valid_percentiles.append(percentile)
        
        percentiles = np.array(percentiles)
        
        stats = {
            "text": text,
            "layer": self.focus_layer,
            "total_neurons": len(raw_values),
            "raw_activation_stats": {
                "mean": float(np.mean(raw_values)),
                "std": float(np.std(raw_values)),
                "min": float(np.min(raw_values)),
                "max": float(np.max(raw_values)),
                "median": float(np.median(raw_values))
            },
            "percentile_stats": {
                "neurons_with_quantiles": len(valid_percentiles),
                "mean_percentile": float(np.mean(valid_percentiles)) if valid_percentiles else 0,
                "std_percentile": float(np.std(valid_percentiles)) if valid_percentiles else 0,
                "high_percentile_count": sum(1 for p in valid_percentiles if p > 90),
                "very_high_percentile_count": sum(1 for p in valid_percentiles if p > 99)
            }
        }
        
        print(f"Activation stats: mean={stats['raw_activation_stats']['mean']:.4f}, "
              f"max={stats['raw_activation_stats']['max']:.4f}")
        print(f"Percentile stats: {stats['percentile_stats']['neurons_with_quantiles']} neurons with quantiles, "
              f"{stats['percentile_stats']['high_percentile_count']} above 90th percentile")
        
        return stats
    
    def cleanup(self) -> None:
        """Clean up model and free memory"""
        self.clear_hooks()
        
        if self.model is not None:
            del self.model
            self.model = None
        
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        gc.collect()
        print("ModelProbe cleaned up")