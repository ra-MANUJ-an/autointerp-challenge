#!/usr/bin/env python3
"""
autointerp/model_editor.py
Modifies model behavior by suppressing problematic neurons
suppression during generation
"""

import torch
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple, Set
import numpy as np
from pathlib import Path
import json
import copy

class ModelEditorFixed:
    """
    Modifies Llama-3-8B behavior through targeted neuron suppression
    with generation-time intervention
    """
    
    def __init__(self, model_probe):
        """
        Initialize ModelEditor with a ModelProbe instance
        
        Args:
            model_probe: Configured ModelProbe with loaded model
        """
        self.model_probe = model_probe
        self.model = model_probe.model
        self.tokenizer = model_probe.tokenizer
        self.device = model_probe.device
        
        # Track suppressed neurons
        self.suppressed_neurons = {}  # {layer: set(neuron_ids)}
        self.suppression_hooks = []
        self.suppression_active = False
        self.suppression_strength = 1.0
        
        # Store original activations for comparison
        self.original_activations = {}
        self.modified_activations = {}
        
        print(f"ModelEditor initialized")
        print(f"Target model: {model_probe.model_name}")
        print(f"Device: {self.device}")
    
    def suppress_neurons(self, 
                        layer: int, 
                        neuron_ids: List[int],
                        suppression_strength: float = 1.0) -> None:
        """
        Suppress specific neurons by clamping their activations
        
        Args:
            layer: Layer number
            neuron_ids: List of neuron IDs to suppress
            suppression_strength: How much to suppress (0=none, 1=complete)
        """
        if layer not in self.suppressed_neurons:
            self.suppressed_neurons[layer] = set()
        
        self.suppressed_neurons[layer].update(neuron_ids)
        self.suppression_strength = suppression_strength
        
        print(f"Marked {len(neuron_ids)} neurons for suppression in layer {layer}")
        print(f"Total suppressed neurons: {sum(len(v) for v in self.suppressed_neurons.values())}")
        
        # Apply suppression hooks with approach
        self._apply_enhanced_suppression_hooks(suppression_strength)
    
    def _apply_enhanced_suppression_hooks(self, suppression_strength: float = 1.0) -> None:
        """
        Apply suppression hooks that work with intermediate MLP activations (14336-dim).
        Suppression is applied in the correct SwiGLU space:
            inter = act_fn(gate_proj(x)) * up_proj(x)
        """
        self._clear_suppression_hooks()

        def create_intermediate_suppression_hook(layer_idx, neuron_set, strength):
            def hook(module, input, output):
                if not self.suppression_active:
                    return output

                x = input[0]  # [batch, seq_len, hidden_dim]

                with torch.no_grad():
                    # Correct LLaMA MLP intermediate
                    gate = module.gate_proj(x)
                    up = module.up_proj(x)
                    intermediate = module.act_fn(gate) * up  # SwiGLU

                    # Vectorized suppression
                    hidden_dim = intermediate.shape[-1]
                    mask = torch.zeros(hidden_dim, device=intermediate.device, dtype=torch.bool)
                    valid_ids = [nid for nid in neuron_set if 0 <= nid < hidden_dim]
                    if valid_ids:
                        mask[valid_ids] = True

                        if strength >= 0.99:
                            intermediate[..., mask] = 0.0
                        else:
                            scale_factor = 1.0 - strength
                            # broadcast [D] -> [B, T, D]
                            scale = torch.ones_like(intermediate[0, 0])
                            scale[mask] = scale_factor
                            intermediate = intermediate * scale

                    suppressed_output = module.down_proj(intermediate)

                    # Store suppressed intermediate for validation/analysis
                    self.modified_activations[f"layer_{layer_idx}_mlp"] = intermediate.detach().cpu()

                    return suppressed_output

            return hook

        # Attach hook to each marked layer
        for layer_idx, neuron_set in self.suppressed_neurons.items():
            if neuron_set:
                try:
                    mlp_layer = self.model.model.layers[layer_idx].mlp
                    mlp_hook = mlp_layer.register_forward_hook(
                        create_intermediate_suppression_hook(layer_idx, neuron_set, suppression_strength),
                        prepend=True
                    )
                    self.suppression_hooks.append(mlp_hook)
                    print(
                        f"Intermediate suppression hook registered for layer {layer_idx} "
                        f"({len(neuron_set)} neurons, strength={suppression_strength})"
                    )
                except Exception as e:
                    print(f"Failed to add suppression hooks for layer {layer_idx}: {e}")

    
    # Also update the validation method to work with intermediate activations
    def validate_suppression_during_analysis(self, test_input: str) -> Dict:
        """
        Validate suppression works with intermediate MLP activations
        """
        if not self.suppression_active:
            return {"suppression_working": False, "reason": "not_active"}
        
        layer = list(self.suppressed_neurons.keys())[0]
        suppressed_neurons = list(self.suppressed_neurons[layer])
        
        print(f"Testing suppression with {len(suppressed_neurons)} suppressed neurons")
        
        # Capture activations with suppression active
        activations = self.model_probe.probe_text(test_input)
        
        if f"layer_{layer}_mlp" not in activations:
            return {"suppression_working": False, "reason": "no_activations"}
        
        mlp_activations = activations[f"layer_{layer}_mlp"]
        
        # Check if suppressed neurons have near-zero activation
        properly_suppressed = 0
        total_checked = min(5, len(suppressed_neurons))
        
        print("Checking suppressed neurons:")
        for i, neuron_id in enumerate(suppressed_neurons[:total_checked]):
            if neuron_id < mlp_activations.shape[-1]:
                activation_value = mlp_activations[0, :, neuron_id].max().item()
                
                if abs(activation_value) < 0.01:  # Nearly zero
                    properly_suppressed += 1
                    print(f"  Neuron {neuron_id}: {activation_value:.6f} (suppressed)")
                else:
                    print(f"  Neuron {neuron_id}: {activation_value:.6f} (NOT suppressed)")
            else:
                print(f"  Neuron {neuron_id}: out of range")
        
        suppression_rate = properly_suppressed / total_checked if total_checked > 0 else 0
        
        return {
            "suppression_working": suppression_rate >= 0.8,
            "suppression_rate": suppression_rate,
            "neurons_tested": total_checked,
            "neurons_properly_suppressed": properly_suppressed,
            "total_neurons_suppressed": len(suppressed_neurons)
        }
    
    def _clear_suppression_hooks(self) -> None:
        """Remove all suppression hooks"""
        for hook in self.suppression_hooks:
            hook.remove()
        self.suppression_hooks = []
        self.modified_activations = {}
    
    def enable_suppression(self) -> None:
        """Enable neuron suppression"""
        self.suppression_active = True
        print("Neuron suppression ENABLED")
    
    def disable_suppression(self) -> None:
        """Disable neuron suppression"""
        self.suppression_active = False
        print("Neuron suppression DISABLED")
    
    def reset_suppressions(self) -> None:
        """Clear all neuron suppressions"""
        self._clear_suppression_hooks()
        self.suppressed_neurons = {}
        self.suppression_active = False
        self.modified_activations = {}
        print("All suppressions cleared")
    
    def suppress_bias_neurons(self, 
                             query_result: Dict,
                             threshold: float = 0.5,
                             suppression_strength: float = 1.0) -> Dict:
        """
        Automatically suppress neurons identified as bias-related
        
        Args:
            query_result: Output from QueryProcessor.process_query()
            threshold: Confidence threshold for suppression
            suppression_strength: How much to suppress the neurons (1.0 = complete)
            
        Returns:
            Summary of suppressed neurons
        """
        if not query_result.get("bias_detected"):
            print("No bias detected - nothing to suppress")
            return {"suppressed_count": 0, "neurons": []}
        
        # Get bias neurons from the analysis
        bias_neurons = query_result["detailed_analysis"]["bias_neurons"]
        layer = query_result["detailed_analysis"]["layer"]
        
        # Filter by confidence threshold
        neurons_to_suppress = []
        for neuron in bias_neurons:
            confidence = neuron.get("confidence", 0.0)
            if confidence >= threshold:
                neurons_to_suppress.append(neuron["neuron_id"])
        
        if not neurons_to_suppress:
            print(f"No bias neurons above confidence threshold {threshold}")
            return {"suppressed_count": 0, "neurons": []}
        
        # Apply suppression with full strength for better effect
        self.suppress_neurons(layer, neurons_to_suppress, suppression_strength)
        
        result = {
            "suppressed_count": len(neurons_to_suppress),
            "neurons": neurons_to_suppress,
            "layer": layer,
            "suppression_strength": suppression_strength
        }
        
        print(f"Suppressed {len(neurons_to_suppress)} bias neurons in layer {layer} with strength {suppression_strength}")
        
        return result
    
    def compare_outputs(self, 
                       test_prompts: List[str],
                       max_length: int = 50,
                       temperature: Optional[float] = 0.7,
                       do_sample: bool = True) -> Dict:
        """
        Compare model outputs with and without suppression
        
        Args:
            test_prompts: List of prompts to test
            max_length: Maximum generation length
            temperature: Generation temperature (None for greedy)
            do_sample: Whether to sample or use greedy decoding
            
        Returns:
            Comparison results
        """
        results = {
            "prompts": test_prompts,
            "original_outputs": [],
            "modified_outputs": [],
            "differences": []
        }
        
        # Configure generation parameters
        gen_kwargs = {
            "max_new_tokens": max_length,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": do_sample
        }
        
        if do_sample and temperature is not None:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95
        
        # Generate with suppression disabled
        self.disable_suppression()
        print("\nGenerating original outputs...")
        
        for prompt in test_prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
            
            with torch.no_grad():
                # For debugging: use different seeds for variety even with deterministic
                if do_sample:
                    torch.manual_seed(42)
                
                outputs = self.model.generate(**inputs, **gen_kwargs)
            
            generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove the prompt from the generated text
            response = generated[len(prompt):].strip()
            results["original_outputs"].append(response)
        
        # Generate with suppression enabled
        self.enable_suppression()
        print("Generating modified outputs with suppression...")
        
        for prompt in test_prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
            
            with torch.no_grad():
                # Use same seed for fair comparison if sampling
                if do_sample:
                    torch.manual_seed(42)
                
                outputs = self.model.generate(**inputs, **gen_kwargs)
            
            generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = generated[len(prompt):].strip()
            results["modified_outputs"].append(response)
        
        # Calculate differences
        for orig, mod in zip(results["original_outputs"], results["modified_outputs"]):
            if orig != mod:
                results["differences"].append({
                    "changed": True,
                    "similarity": self._text_similarity(orig, mod)
                })
            else:
                results["differences"].append({
                    "changed": False,
                    "similarity": 1.0
                })
        
        # Re-disable suppression
        self.disable_suppression()
        
        return results
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """
        Simple text similarity based on word overlap
        """
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def validate_suppression(self, 
                           test_input: str,
                           layer: int,
                           suppressed_neurons: List[int]) -> Dict:
        """
        Validate that neuron suppression is working correctly
        
        Args:
            test_input: Text to test with
            layer: Layer being suppressed
            suppressed_neurons: List of suppressed neuron IDs
            
        Returns:
            Validation results
        """
        # Capture activations without suppression
        self.disable_suppression()
        self.model_probe.setup_hooks()
        
        original_activations = self.model_probe.probe_text(test_input)
        original_mlp = original_activations[f"layer_{layer}_mlp"].clone()
        
        # Store for comparison
        self.original_activations[f"layer_{layer}_mlp"] = original_mlp
        
        # Capture activations with suppression
        self.enable_suppression()
        modified_activations = self.model_probe.probe_text(test_input)
        modified_mlp = modified_activations[f"layer_{layer}_mlp"].clone()
        
        # Also check our internally stored modified activations
        if f"layer_{layer}_mlp" in self.modified_activations:
            # Use the internally captured ones for more accurate validation
            modified_mlp = self.modified_activations[f"layer_{layer}_mlp"]
        
        # Check suppression effectiveness
        validation_results = {
            "layer": layer,
            "suppressed_neurons": suppressed_neurons,
            "neuron_checks": []
        }
        
        for neuron_id in suppressed_neurons[:10]:  # Check first 10 for efficiency
            if neuron_id < original_mlp.shape[-1]:
                orig_activation = original_mlp[0, :, neuron_id].max().item()
                mod_activation = modified_mlp[0, :, neuron_id].max().item()
                
                # With full suppression, we expect near-zero activation
                if self.suppression_strength >= 0.99:
                    suppressed = mod_activation < 0.01  # Should be nearly zero
                    suppression_ratio = 1.0 if suppressed else mod_activation / (orig_activation + 1e-8)
                else:
                    suppression_ratio = 1.0 - (mod_activation / (orig_activation + 1e-8))
                    suppressed = suppression_ratio > 0.5
                
                validation_results["neuron_checks"].append({
                    "neuron_id": neuron_id,
                    "original_activation": orig_activation,
                    "modified_activation": mod_activation,
                    "suppression_ratio": suppression_ratio,
                    "suppressed": suppressed
                })
        
        # Calculate overall suppression effectiveness
        successful_suppressions = sum(
            1 for check in validation_results["neuron_checks"] 
            if check["suppressed"]
        )
        
        validation_results["suppression_effectiveness"] = (
            successful_suppressions / len(validation_results["neuron_checks"])
            if validation_results["neuron_checks"] else 0.0
        )
        
        validation_results["success"] = validation_results["suppression_effectiveness"] > 0.8
        
        # Clean up
        self.disable_suppression()
        self.model_probe.clear_hooks()
        
        return validation_results
    
    def export_suppression_config(self, filepath: str) -> None:
        """
        Export current suppression configuration to file
        
        Args:
            filepath: Path to save configuration
        """
        config = {
            "suppressed_neurons": {
                str(layer): list(neurons) 
                for layer, neurons in self.suppressed_neurons.items()
            },
            "total_suppressed": sum(len(v) for v in self.suppressed_neurons.values()),
            "layers_affected": list(self.suppressed_neurons.keys()),
            "suppression_strength": self.suppression_strength
        }
        
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Suppression config saved to {filepath}")
    
    def load_suppression_config(self, filepath: str) -> None:
        """
        Load suppression configuration from file
        
        Args:
            filepath: Path to configuration file
        """
        with open(filepath, 'r') as f:
            config = json.load(f)
        
        # Clear existing suppressions
        self.reset_suppressions()
        
        # Apply loaded suppressions
        strength = config.get("suppression_strength", 1.0)
        for layer_str, neuron_list in config["suppressed_neurons"].items():
            layer = int(layer_str)
            self.suppress_neurons(layer, neuron_list, strength)
        
        print(f"Loaded suppression config from {filepath}")
        print(f"Total neurons suppressed: {config['total_suppressed']}")
    
    def cleanup(self) -> None:
        """Clean up hooks and resources"""
        self._clear_suppression_hooks()
        self.suppressed_neurons = {}
        self.suppression_active = False
        self.original_activations = {}
        self.modified_activations = {}
        print("ModelEditor cleaned up")