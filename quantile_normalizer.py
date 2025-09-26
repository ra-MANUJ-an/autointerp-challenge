#!/usr/bin/env python3
"""
autointerp/quantile_normalizer.py
Normalizes neuron activations using pre-computed quantile statistics
"""

import pandas as pd
import numpy as np
import json
import ast
from typing import Dict, List, Tuple, Optional
from pathlib import Path

class QuantileNormalizer:
    """
    Normalizes neuron activations using their historical activation distributions
    """
    
    def __init__(self, quantiles_csv_path: str):
        """
        Initialize with quantiles data from CSV
        
        Args:
            quantiles_csv_path: Path to CSV file containing neuron quantiles
        """
        self.quantiles_path = Path(quantiles_csv_path)
        self.neuron_quantiles = {}
        self.load_quantiles()
    
    def load_quantiles(self):
        """Load and parse quantiles from CSV file"""
        if not self.quantiles_path.exists():
            raise FileNotFoundError(f"Quantiles CSV not found: {self.quantiles_path}")
        
        print(f"Loading neuron quantiles from {self.quantiles_path}...")
        df = pd.read_csv(self.quantiles_path)
        print(f"Loaded quantiles for {len(df)} neurons")
        
        # Parse neuron IDs and quantiles
        for _, row in df.iterrows():
            neuron_id = row['neuron_id']
            quantiles_str = row['quantiles']
            
            # Parse neuron ID to extract layer and neuron_index
            layer, neuron_idx = self._parse_neuron_id(neuron_id)
            
            if layer is not None and neuron_idx is not None:
                # Parse quantiles dictionary
                try:
                    if isinstance(quantiles_str, str):
                        quantiles_dict = ast.literal_eval(quantiles_str)
                    else:
                        quantiles_dict = quantiles_str
                    
                    # Store quantiles with (layer, neuron_idx) as key
                    key = (layer, neuron_idx)
                    self.neuron_quantiles[key] = quantiles_dict
                    
                except (ValueError, SyntaxError) as e:
                    print(f"Error parsing quantiles for {neuron_id}: {e}")
        
        print(f"Successfully parsed quantiles for {len(self.neuron_quantiles)} neurons")
        
        # Show some statistics
        layers = set(key[0] for key in self.neuron_quantiles.keys())
        print(f"Layers with quantile data: {sorted(layers)}")
    
    def _parse_neuron_id(self, neuron_id: str) -> Tuple[Optional[int], Optional[int]]:
        """
        Parse layer and neuron index from neuron_id string
        
        Args:
            neuron_id: String like "meta-llama/Meta-Llama-3.1-8B-Instruct_13_410_None"
            
        Returns:
            Tuple of (layer, neuron_index) or (None, None) if parsing fails
        """
        import re
        
        # Extract layer and neuron_id using regex
        # Pattern: ends with _{layer}_{neuron_id}_None
        match = re.search(r'_(\d+)_(\d+)_None$', neuron_id)
        if match:
            try:
                layer = int(match.group(1))
                neuron_idx = int(match.group(2))
                return layer, neuron_idx
            except (ValueError, IndexError):
                return None, None
        
        return None, None
    
    def get_percentile_for_activation(self, layer: int, neuron_id: int, activation_value: float) -> float:
        """
        Convert raw activation to percentile based on neuron's historical distribution
        
        Args:
            layer: Layer number
            neuron_id: Neuron index
            activation_value: Raw activation value
            
        Returns:
            Percentile score (0-100) or -1 if no quantile data available
        """
        key = (layer, neuron_id)
        
        if key not in self.neuron_quantiles:
            return -1.0  # No quantile data available
        
        quantiles = self.neuron_quantiles[key]
        
        # Convert percentile strings to float values
        # quantiles dict has keys like '1e-05', '0.9999', etc.
        percentile_points = []
        values = []
        
        for percentile_str, value in quantiles.items():
            try:
                # Ensure value is float
                value = float(value)
                
                # Convert scientific notation and decimal strings to percentiles
                percentile_float = float(percentile_str)
                if percentile_float < 1.0:
                    percentile = percentile_float * 100  # Convert 0.9999 to 99.99
                else:
                    percentile = percentile_float  # Already in percentage form
                
                percentile_points.append(percentile)
                values.append(value)
            except (ValueError, TypeError):
                continue
        
        if len(percentile_points) == 0:
            return -1.0
        
        # Sort by percentile for interpolation
        sorted_data = sorted(zip(percentile_points, values))
        percentiles, threshold_values = zip(*sorted_data)
        
        # Ensure all values are comparable
        threshold_values = [float(v) for v in threshold_values]
        percentiles = [float(p) for p in percentiles]
        activation_value = float(activation_value)
        
        # Interpolate to find percentile for given activation
        if activation_value <= threshold_values[0]:
            return percentiles[0]
        elif activation_value >= threshold_values[-1]:
            return percentiles[-1]
        else:
            # Linear interpolation
            return float(np.interp(activation_value, threshold_values, percentiles))
    
    def normalize_activations(self, 
                             layer: int, 
                             neuron_activations: List[Tuple[int, float]]) -> List[Tuple[int, float, float]]:
        """
        Normalize a list of (neuron_id, activation) tuples to percentiles
        
        Args:
            layer: Layer number
            neuron_activations: List of (neuron_id, raw_activation) tuples
            
        Returns:
            List of (neuron_id, raw_activation, percentile) tuples sorted by percentile
        """
        normalized = []
        
        for neuron_id, raw_activation in neuron_activations:
            percentile = self.get_percentile_for_activation(layer, neuron_id, raw_activation)
            normalized.append((neuron_id, raw_activation, percentile))
        
        # Sort by percentile (highest first), using raw activation as tiebreaker
        normalized.sort(key=lambda x: (x[2], x[1]), reverse=True)
        
        return normalized
    
    def get_top_k_by_percentile(self, 
                               layer: int,
                               neuron_activations: List[Tuple[int, float]],
                               top_k: int = 100) -> List[Tuple[int, float, float]]:
        """
        Get top-k neurons based on their activation percentiles
        
        Args:
            layer: Layer number
            neuron_activations: List of (neuron_id, activation) tuples
            top_k: Number of top neurons to return
            
        Returns:
            List of (neuron_id, raw_activation, percentile) tuples
        """
        normalized = self.normalize_activations(layer, neuron_activations)
        return normalized[:top_k]
    
    def get_stats(self) -> Dict:
        """Get statistics about loaded quantiles"""
        if not self.neuron_quantiles:
            return {"total_neurons": 0, "layers": []}
        
        layers = set(key[0] for key in self.neuron_quantiles.keys())
        neurons_per_layer = {}
        
        for layer in layers:
            neurons_per_layer[layer] = sum(1 for key in self.neuron_quantiles.keys() if key[0] == layer)
        
        return {
            "total_neurons": len(self.neuron_quantiles),
            "layers": sorted(layers),
            "neurons_per_layer": neurons_per_layer
        }
    
    def validate_quantiles_data(self, layer: int, neuron_id: int) -> Dict:
        """
        Validate quantiles data for a specific neuron (debugging helper)
        
        Returns:
            Dictionary with quantiles info and validation results
        """
        key = (layer, neuron_id)
        
        if key not in self.neuron_quantiles:
            return {"exists": False, "neuron_key": key}
        
        quantiles = self.neuron_quantiles[key]
        
        # Extract values for analysis
        values = list(quantiles.values())
        percentiles = []
        
        for p_str in quantiles.keys():
            try:
                p_float = float(p_str)
                percentiles.append(p_float * 100 if p_float < 1.0 else p_float)
            except ValueError:
                pass
        
        return {
            "exists": True,
            "neuron_key": key,
            "quantiles": quantiles,
            "value_range": (min(values), max(values)),
            "percentiles_covered": sorted(percentiles),
            "is_monotonic": values == sorted(values)  # Should be true for valid quantiles
        }