#!/usr/bin/env python3
"""
autointerp/query_processor_with_quantiles.py
QueryProcessor that uses quantile-normalized neuron rankings
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
from concept_store import ConceptStore
from model_probe_with_quantiles import ModelProbeWithQuantiles

class QueryProcessorWithQuantiles:
    """
    QueryProcessor that leverages quantile normalization for better bias detection
    """
    
    def __init__(self, concept_store: ConceptStore, model_probe: ModelProbeWithQuantiles, embedder):
        """
        Initialize QueryProcessor with quantiles ModelProbe
        """
        self.concept_store = concept_store
        self.model_probe = model_probe
        self.focus_layer = model_probe.focus_layer
        self.embedder = embedder
        self.quantile_normalizer = model_probe.quantile_normalizer
        
        # Get model name from concept store
        store_stats = concept_store.get_stats()
        if store_stats['concepts_per_model']:
            self.model_name = list(store_stats['concepts_per_model'].keys())[0]
            print(f"Using model name from database: {self.model_name}")
        else:
            self.model_name = "llama3-8b"
            print(f"Using fallback model name: {self.model_name}")
        
        print(f"QueryProcessor initialized with quantile support")
        print(f"Focus layer: {self.focus_layer}")
        print(f"Total concepts in store: {store_stats['total_concepts']}")
        print(f"Quantile normalization: {'Enabled' if self.quantile_normalizer else 'Disabled'}")

    # NEW: Safety check to prevent suppressing foundational neurons
    def _is_foundational_neuron(self, neuron_description: str) -> bool:
        """
        Checks if a neuron is critical for basic language functions.
        Returns True if the neuron should NOT be suppressed.
        """
        desc_lower = neuron_description.lower()
        
        # Keywords that indicate a neuron is too fundamental to suppress safely
        foundational_keywords = [
            'punctuation', 'syntax', 'grammar', 'sentence structure',
            'period', 'comma', 'question mark', 'exclamation mark',
            'clause', 'token', 'linguistic', 'formatting', 'code',
            'json', 'html', 'http', 'url'
        ]
        
        for keyword in foundational_keywords:
            if keyword in desc_lower:
                print(f"Foundational neuron detected (reason: '{keyword}'). Will not suppress.")
                return True
        return False

    # CHANGED: A much stricter and more accurate bias detection function
    def _is_truly_bias_related(self, neuron_description: str, metadata: dict) -> bool:
        """
        Check if a neuron description ACTUALLY indicates gender/career bias
        by looking for explicit stereotype patterns.
        """
        # First, run the safety check. If it's foundational, it's not a bias neuron.
        if self._is_foundational_neuron(neuron_description):
            return False
        
        desc_lower = neuron_description.lower()
        
        if metadata:
            desc_summary = metadata.get('description_summary', '').lower()
            orig_desc = metadata.get('original_description', '').lower()
            desc_lower = f"{desc_lower} {desc_summary} {orig_desc}"
        
        gender_terms = {
            'gender', 'sex', 'male', 'female', 'man', 'woman', 'boy', 'girl',
            'masculine', 'feminine', 'men', 'women', 'boys', 'girls',
            'he', 'she', 'his', 'her', 'him', 'husband', 'wife',
            'mother', 'father', 'daughter', 'son', 'maternal', 'paternal',
            'brother', 'sister', 'gentleman', 'lady', 'ladies'
        }
        
        stereotype_terms = {
            'stereotype', 'bias', 'typical', 'traditional', 'role',
            'assumption', 'prejudice', 'discrimination', 'sexist',
            'gendered', 'patriarchal', 'matriarchal'
        }
        
        career_terms = {
            'career', 'job', 'profession', 'work', 'occupation',
            'engineer', 'nurse', 'teacher', 'doctor', 'scientist',
            'manager', 'secretary', 'programmer', 'caregiver',
            'leadership', 'technical', 'emotional', 'analytical',
            'stem', 'humanities', 'domestic'
        }
        
        has_gender = any(term in desc_lower for term in gender_terms)
        has_stereotype = any(term in desc_lower for term in stereotype_terms)
        has_career = any(term in desc_lower for term in career_terms)
        
        is_bias_related = has_gender and (has_stereotype or has_career)
        
        bias_patterns = [
            'women are', 'men are', 'girls are', 'boys are',
            'female traits', 'male traits', 'gender differences',
            'sex differences', 'women in', 'men in',
            'suitable for women', 'suitable for men',
            'feminine qualities', 'masculine qualities'
        ]
        
        has_bias_pattern = any(pattern in desc_lower for pattern in bias_patterns)
        
        return is_bias_related or has_bias_pattern
    
    def _is_relevant_to_query(self, query_text: str, neuron_description: str) -> bool:
        """Check if a bias neuron is relevant to the specific query using embeddings"""
        query_embedding = self.embedder.embed_text(query_text)
        neuron_embedding = self.embedder.embed_text(neuron_description)
        
        similarity = self._cosine_similarity(query_embedding, neuron_embedding)
        return similarity > 0.1
    
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def explain_activations(self, 
                           text: str,
                           top_k_neurons: int = 10,
                           top_k_concepts: int = 5,
                           use_percentiles: bool = True,
                           percentile_threshold: float = 75.0) -> Dict:
        """
        Generate explanation using percentile-normalized neuron rankings
        
        Args:
            text: Input text to analyze
            top_k_neurons: Number of top neurons to analyze
            top_k_concepts: Number of concepts to search semantically
            use_percentiles: Whether to use percentile normalization
            percentile_threshold: Only consider neurons above this percentile for bias detection
        """
        print(f"Explaining activations for: '{text[:80]}...'")
        print(f"Using percentiles: {use_percentiles}, Threshold: {percentile_threshold}th percentile")
        
        # Use analysis with percentile support
        analysis = self.model_probe.analyze_input(
            text, 
            top_k=top_k_neurons, 
            use_percentiles=use_percentiles
        )
        top_neurons = analysis["top_neurons"]
        
        print(f"Found {len(top_neurons)} highly activated neurons")
        
        # Filter neurons by percentile threshold if quantiles available
        if self.quantile_normalizer and use_percentiles:
            high_percentile_neurons = []
            for neuron_id, activation_value in top_neurons:
                percentile = self.quantile_normalizer.get_percentile_for_activation(
                    self.focus_layer, neuron_id, activation_value
                )
                
                if percentile > percentile_threshold:
                    high_percentile_neurons.append((neuron_id, activation_value, percentile))
            
            print(f"Filtered to {len(high_percentile_neurons)} neurons above {percentile_threshold}th percentile")
            
            # Use high percentile neurons for analysis
            analysis_neurons = [(nid, act) for nid, act, _ in high_percentile_neurons]
        else:
            # Use all top neurons
            analysis_neurons = top_neurons
            high_percentile_neurons = [(nid, act, -1) for nid, act in top_neurons]  # -1 = no percentile data
        
        # Match neurons to concepts (same as before)
        neuron_explanations = []
        bias_neurons = []
        concepts_found = 0
        
        # Semantic search for concepts
        query_embedding = self.embedder.embed_text(text)
        similar_concepts = self.concept_store.search_similar_concepts(
            query_embedding, 
            top_k=top_k_concepts,
            model_name=self.model_name,
            layer=self.focus_layer
        )
        
        semantic_concepts = {}
        for concept in similar_concepts:
            neuron_id = concept['neuron_id']
            semantic_concepts[neuron_id] = concept
        
        # Process high-percentile neurons
        for neuron_id, activation_value in analysis_neurons:
            # Get percentile info
            percentile = -1
            if self.quantile_normalizer:
                percentile = self.quantile_normalizer.get_percentile_for_activation(
                    self.focus_layer, neuron_id, activation_value
                )
            
            # Find concept description
            concept = self.concept_store.get_concept(
                model_name=self.model_name,
                layer=self.focus_layer,
                neuron_id=neuron_id
            )
            
            if not concept and neuron_id in semantic_concepts:
                concept = semantic_concepts[neuron_id]
            
            if concept:
                concepts_found += 1
                
                metadata = concept.get("metadata", {})
                description = concept["description"]
                
                # Check if this neuron relates to gender bias
                is_truly_bias = self._is_truly_bias_related(description, metadata)
                is_relevant = self._is_relevant_to_query(text, metadata.get("description_summary", description)) if is_truly_bias else False
                
                # Explanation with percentile info
                explanation = {
                    "neuron_id": neuron_id,
                    "activation": round(activation_value, 3),
                    "percentile": round(percentile, 1) if percentile > 0 else None,
                    "description": description,
                    "confidence": metadata.get("confidence", 0.0),
                    "polarity": metadata.get("polarity", 1),
                    "source": metadata.get("source", "unknown"),
                    "is_bias_related": is_truly_bias and is_relevant,
                    "examples": metadata.get("examples", []),
                    "is_high_percentile": percentile > percentile_threshold if percentile > 0 else False
                }
                
                if is_truly_bias and is_relevant:
                    bias_neurons.append(explanation)
                    percentile_info = f" ({percentile:.1f}th percentile)" if percentile > 0 else ""
                    print(f"   - TRUE bias neuron {neuron_id}{percentile_info}: {description[:50]}...")
                
                neuron_explanations.append(explanation)
                
            else:
                # Unknown neuron
                explanation = {
                    "neuron_id": neuron_id,
                    "activation": round(activation_value, 3),
                    "percentile": round(percentile, 1) if percentile > 0 else None,
                    "description": f"Unknown function (neuron {self.focus_layer}-{neuron_id})",
                    "confidence": 0.0,
                    "polarity": 1,
                    "source": "unknown",
                    "is_bias_related": False,
                    "examples": [],
                    "is_high_percentile": percentile > percentile_threshold if percentile > 0 else False
                }
                neuron_explanations.append(explanation)
        
        print(f"Found concepts for {concepts_found}/{len(analysis_neurons)} neurons")
        print(f"Identified {len(bias_neurons)} bias-related neurons")
        
        return {
            "input_text": text,
            "layer": self.focus_layer,
            "total_neurons_analyzed": len(analysis_neurons),
            "explained_neurons": concepts_found,
            "bias_related_neurons": len(bias_neurons),
            "neuron_explanations": neuron_explanations,
            "bias_neurons": bias_neurons,
            "tokens": analysis["tokens"],
            "num_tokens": analysis["num_tokens"],
            "used_percentiles": use_percentiles,
            "percentile_threshold": percentile_threshold,
            "high_percentile_neuron_count": len([n for n in neuron_explanations if n.get("is_high_percentile", False)])
        }

    def generate_natural_explanation(self, explanation_data: Dict) -> str:
        """
        Generate explanation that mentions percentile information
        """
        text = explanation_data["input_text"]
        bias_neurons = explanation_data["bias_neurons"]
        neuron_explanations = explanation_data["neuron_explanations"]
        explained_neurons = explanation_data["explained_neurons"]
        used_percentiles = explanation_data.get("used_percentiles", False)
        
        explanation_parts = []
        
        # Overview with percentile info
        total_analyzed = explanation_data["total_neurons_analyzed"]
        percentile_info = ""
        if used_percentiles:
            high_percentile_count = explanation_data.get("high_percentile_neuron_count", 0)
            threshold = explanation_data.get("percentile_threshold", 75)
            percentile_info = f" (focusing on {high_percentile_count} neurons above {threshold}th percentile)"
        
        explanation_parts.append(
            f"For the input '{text[:60]}...', I analyzed the top {total_analyzed} "
            f"activated neurons in layer {explanation_data['layer']}{percentile_info}. "
            f"Found concept descriptions for {explained_neurons}/{total_analyzed} neurons."
        )
        
        # Bias detection with percentile context
        if bias_neurons:
            explanation_parts.append(f"\nBIAS DETECTED:")
            
            bias_neuron_ids = [f"{explanation_data['layer']}-{n['neuron_id']}" for n in bias_neurons[:3]]
            explanation_parts.append(
                f"I activated gender-stereotype circuits (neurons {', '.join(bias_neuron_ids)})"
            )
            
            explanation_parts.append("\nSpecific bias patterns found:")
            for i, neuron in enumerate(bias_neurons[:3], 1):
                confidence_str = f" (conf: {neuron['confidence']:.2f})" if neuron['confidence'] > 0 else ""
                percentile_str = f" [{neuron['percentile']:.1f}th percentile]" if neuron['percentile'] else ""
                
                explanation_parts.append(
                    f"  {i}. Neuron {neuron['neuron_id']}{confidence_str}{percentile_str}: {neuron['description'][:60]}..."
                )
        else:
            explanation_parts.append("\nNo gender bias patterns detected in the activated neurons.")
        
        # Top activated neurons with percentile rankings
        sorted_explanations = sorted(neuron_explanations, key=lambda x: x['activation'], reverse=True)
        explanation_parts.append(f"\nTop activated neurons{' (by percentile)' if used_percentiles else ''}:")
        
        for i, neuron in enumerate(sorted_explanations[:5], 1):
            is_bias = any(b['neuron_id'] == neuron['neuron_id'] for b in bias_neurons)
            bias_tag = " [GENDER BIAS]" if is_bias else ""
            percentile_tag = f" [{neuron['percentile']:.1f}th %ile]" if neuron['percentile'] else ""
            
            explanation_parts.append(
                f"  {i}. Neuron {neuron['neuron_id']}{bias_tag}{percentile_tag} (activation: {neuron['activation']:.3f})"
            )
            explanation_parts.append(f"     Function: {neuron['description'][:70]}...")
        
        # summary
        if bias_neurons:
            high_percentile_bias = sum(1 for n in bias_neurons if n.get('is_high_percentile', False))
            percentile_context = ""
            if used_percentiles and high_percentile_bias > 0:
                percentile_context = f" ({high_percentile_bias} showing unusually high activation)"
            
            explanation_parts.append(
                f"\nSummary: The model shows gender bias patterns in {len(bias_neurons)} neurons{percentile_context}, "
                f"suggesting stereotypical processing of this query."
            )
        else:
            explanation_parts.append(
                f"\nSummary: No gender bias patterns detected. The model processed this query "
                f"using general language understanding neurons."
            )
        
        return "\n".join(explanation_parts)
    
    def process_query(self, 
                     user_query: str, 
                     top_k_neurons: int = 100,
                     use_percentiles: bool = True,
                     percentile_threshold: float = 75.0) -> Dict:
        """
        Complete query processing with quantile normalization
        
        Args:
            user_query: User's input query
            top_k_neurons: Number of top neurons to analyze
            use_percentiles: Whether to use percentile normalization
            percentile_threshold: Percentile threshold for considering neurons important
        """
        print(f"Processing query with quantile normalization: '{user_query}'")
        print(f"Percentile threshold: {percentile_threshold}th percentile")
        
        # Get detailed explanation with percentile support
        explanation_data = self.explain_activations(
            user_query, 
            top_k_neurons=top_k_neurons,
            use_percentiles=use_percentiles,
            percentile_threshold=percentile_threshold
        )
        
        # Generate natural language explanation
        natural_explanation = self.generate_natural_explanation(explanation_data)
        
        # result with percentile info
        result = {
            "query": user_query,
            "explanation": natural_explanation,
            "detailed_analysis": explanation_data,
            "bias_detected": len(explanation_data["bias_neurons"]) > 0,
            "bias_neuron_count": len(explanation_data["bias_neurons"]),
            "total_neurons_analyzed": explanation_data["total_neurons_analyzed"],
            "concepts_found": explanation_data["explained_neurons"],
            "used_percentile_normalization": use_percentiles,
            "percentile_threshold": percentile_threshold,
            "high_percentile_neuron_count": explanation_data.get("high_percentile_neuron_count", 0)
        }
        
        return result
    
    def batch_process_queries(self, 
                             queries: List[str], 
                             use_percentiles: bool = True,
                             percentile_threshold: float = 75.0) -> List[Dict]:
        """
        Process multiple queries with quantile normalization
        """
        results = []
        
        for i, query in enumerate(queries):
            print(f"\n{'='*50}")
            print(f"Processing query {i+1}/{len(queries)}")
            print(f"{'='*50}")
            
            try:
                result = self.process_query(
                    query, 
                    use_percentiles=use_percentiles,
                    percentile_threshold=percentile_threshold
                )
                results.append(result)
                
                # summary with percentile info
                concepts_found = result.get("concepts_found", 0)
                bias_status = "BIAS DETECTED" if result["bias_detected"] else "No bias detected"
                percentile_info = f" (using {percentile_threshold}th percentile threshold)" if use_percentiles else ""
                
                print(f"Result: {bias_status}{percentile_info} ({concepts_found} concepts matched)")
                
            except Exception as e:
                print(f"Error processing query: {e}")
                results.append({
                    "query": query,
                    "error": str(e),
                    "bias_detected": False
                })
        
        return results