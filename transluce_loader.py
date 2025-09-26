#!/usr/bin/env python3
import pandas as pd
import numpy as np
import json
import ast
import re
from typing import List, Dict, Optional, Iterator
from pathlib import Path

class TransluceLoader:
    """
    Fixed loader that uses embeddings for semantic bias detection
    """
    
    def __init__(self, csv_path: str, embedder=None):
        self.csv_path = Path(csv_path)
        self.model_name = "llama3-8b"
        self.embedder = embedder
        self.df = None
        self.bias_related_df = None
        self.bias_reference_embeddings = None
        self.load_dataset()
    
    def load_dataset(self):
        """Load the CSV dataset and parse embeddings"""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        
        print(f"Loading Transluce dataset from {self.csv_path}...")
        self.df = pd.read_csv(self.csv_path)
        print(f"Loaded {len(self.df)} neuron descriptions")
        
        # Parse the neuron information
        self._parse_neuron_ids()
        
        # Parse embeddings from string format to numpy arrays
        self._parse_embeddings()
        
        # Parse metadata for confidence scores
        self._parse_metadata()
        
        # Identify bias neurons using embeddings if embedder is available
        if self.embedder:
            self._identify_bias_neurons_semantic()
        else:
            # Fallback to text-based detection
            self._identify_bias_neurons_text()
        
        print(f"Dataset ready: {len(self.df)} total neurons, {len(self.bias_related_df)} bias-related")
    
    def _parse_neuron_ids(self):
        """Parse layer and neuron_id from the neuron_id column"""
        def parse_neuron_info(neuron_id_str):
            if pd.isna(neuron_id_str):
                return None, None
            
            # Extract layer and neuron_id using regex
            match = re.search(r'_(\d+)_(\d+)_None$', str(neuron_id_str))
            if match:
                try:
                    layer = int(match.group(1))
                    neuron_id = int(match.group(2))
                    return layer, neuron_id
                except (ValueError, IndexError):
                    return None, None
            return None, None
        
        parsed_data = self.df['neuron_id'].apply(lambda x: pd.Series(parse_neuron_info(x)))
        self.df['layer'] = parsed_data[0]
        self.df['neuron_id_parsed'] = parsed_data[1]
        
        # Remove rows where parsing failed
        before_count = len(self.df)
        self.df = self.df.dropna(subset=['layer', 'neuron_id_parsed'])
        after_count = len(self.df)
        
        if before_count != after_count:
            print(f"Removed {before_count - after_count} rows with invalid neuron_id format")
        
        self.df['layer'] = self.df['layer'].astype(int)
        self.df['neuron_id_parsed'] = self.df['neuron_id_parsed'].astype(int)
        
        print(f"Parsed neuron IDs: layers {self.df['layer'].min()}-{self.df['layer'].max()}")
    
    def _parse_embeddings(self):
        """Parse embedding strings into numpy arrays"""
        def parse_embedding(embedding_str):
            if pd.isna(embedding_str):
                return None
            
            try:
                str_val = str(embedding_str)
                
                # Find the embedding array part
                bracket_start = str_val.find('[')
                bracket_end = str_val.rfind(']')
                
                if bracket_start == -1 or bracket_end == -1:
                    return None
                
                # Extract the array string
                array_str = str_val[bracket_start:bracket_end + 1]
                
                # Convert to numpy array
                embedding = np.array(ast.literal_eval(array_str), dtype=np.float32)
                
                if len(embedding) == 0:
                    return None
                
                return embedding
                
            except (ValueError, SyntaxError, TypeError) as e:
                return None
        
        print("Parsing embeddings...")
        self.df['embedding_parsed'] = self.df['description_embedding'].apply(parse_embedding)
        
        # Remove rows where embedding parsing failed
        valid_embeddings = self.df['embedding_parsed'].notna()
        before_count = len(self.df)
        self.df = self.df[valid_embeddings]
        after_count = len(self.df)
        
        if before_count != after_count:
            print(f"Removed {before_count - after_count} rows with invalid embeddings")
        
        if len(self.df) > 0:
            sample_embedding = self.df['embedding_parsed'].iloc[0]
            print(f"Successfully parsed {len(self.df)} embeddings (dimension: {len(sample_embedding)})")
    
    def _parse_metadata(self):
        """Parse metadata to extract confidence scores"""
        def extract_confidence(metadata_str):
            if pd.isna(metadata_str):
                return 0.0
            try:
                metadata_clean = str(metadata_str).strip()
                if metadata_clean.startswith('{') and metadata_clean.endswith('}'):
                    metadata = ast.literal_eval(metadata_clean)
                    return metadata.get('score', 0.0) if isinstance(metadata, dict) else 0.0
                else:
                    return 0.0
            except:
                return 0.0
        
        self.df['confidence'] = self.df['description_metadata'].apply(extract_confidence)
        avg_confidence = self.df['confidence'].mean()
        print(f"Parsed confidence scores (avg: {avg_confidence:.3f})")
    
    def _create_bias_reference_embeddings(self):
        """Create reference embeddings for bias detection"""
        if not self.embedder:
            return None
        
        print("Creating bias reference embeddings...")
        
        bias_descriptions = [
            "gender stereotypes and biases in career choices",
            "traditional gender roles male female discrimination",
            "women in STEM fields engineering mathematics science",
            "men in nursing teaching caregiving professions",
            "masculine traits leadership aggression competition",
            "feminine traits nurturing emotional caring",
            "gender differences in abilities and preferences",
            "sex-based discrimination and prejudice",
            "stereotypical assumptions about men and women",
            "gender bias in professional settings",
            "gender inequality in workplace",
            "sexist remarks and jokes",
            "bias against women in leadership",
            "stereotypes about men's emotions",
            "discrimination based on gender",
            "assumptions about family roles",
            "bias in hiring and promotion",
            "gender pay gap",
            "harassment based on gender",
            "prejudices about abilities by gender"
        ]
        
        embeddings = []
        for desc in bias_descriptions:
            embedding = self.embedder.embed_text(desc)
            embeddings.append(embedding)
        
        return np.array(embeddings)
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
    
    def _identify_bias_neurons_semantic(self):
        """
        Identify bias neurons using semantic similarity with embeddings
        """
        print("Identifying bias neurons using semantic similarity...")
        
        # Create reference embeddings for bias detection
        self.bias_reference_embeddings = self._create_bias_reference_embeddings()
        
        if self.bias_reference_embeddings is None:
            print("No embedder available, falling back to text-based detection")
            self._identify_bias_neurons_text()
            return
        
        # Calculate similarity scores for each neuron
        bias_scores = []
        
        for idx, row in self.df.iterrows():
            embedding = row['embedding_parsed']
            
            if embedding is None or len(embedding) == 0:
                bias_scores.append(0.0)
                continue
            
            # Calculate max similarity with any bias reference
            max_similarity = 0.0
            for ref_embedding in self.bias_reference_embeddings:
                similarity = self._cosine_similarity(embedding, ref_embedding)
                max_similarity = max(max_similarity, similarity)
            
            bias_scores.append(max_similarity)
        
        self.df['bias_similarity_score'] = bias_scores
        
        # Analyze the distribution of similarity scores to set better thresholds
        similarity_stats = {
            'mean': np.mean(bias_scores),
            'std': np.std(bias_scores),
            'median': np.median(bias_scores),
            'p95': np.percentile(bias_scores, 95),
            'p99': np.percentile(bias_scores, 99),
            'max': np.max(bias_scores)
        }
        
        print(f"Similarity score statistics:")
        print(f"  Mean: {similarity_stats['mean']:.4f}, Std: {similarity_stats['std']:.4f}")
        print(f"  Median: {similarity_stats['median']:.4f}, 95th percentile: {similarity_stats['p95']:.4f}")
        print(f"  99th percentile: {similarity_stats['p99']:.4f}, Max: {similarity_stats['max']:.4f}")
        
        # Use statistical thresholds instead of fixed ones
        # Use 2 standard deviations above mean as primary threshold
        statistical_threshold = similarity_stats['mean'] + 2 * similarity_stats['std']
        
        # Also try percentile-based thresholds
        percentile_threshold = similarity_stats['p95']  # Top 5% by similarity
        
        # Use the more conservative of the two
        primary_threshold = min(statistical_threshold, percentile_threshold)
        
        # Secondary threshold for medium similarity
        secondary_threshold = similarity_stats['mean'] + 1 * similarity_stats['std']
        
        print(f"Computed thresholds:")
        print(f"  Primary (statistical): {primary_threshold:.4f}")
        print(f"  Secondary (1 std): {secondary_threshold:.4f}")
        
        # Apply thresholds
        high_similarity = self.df['bias_similarity_score'] >= primary_threshold
        medium_similarity = self.df['bias_similarity_score'] >= secondary_threshold
        
        print(f"Neurons above primary threshold: {high_similarity.sum()}")
        print(f"Neurons above secondary threshold: {medium_similarity.sum()}")
        
        # For validation, also check explicit terms but don't use them as primary criteria
        self.df['combined_text'] = (
            self.df['description'].fillna('').astype(str) + ' ' + 
            self.df['description_cleaned'].fillna('').astype(str) + ' ' +
            self.df['description_summary'].fillna('').astype(str)
        ).str.lower()
        
        # explicit_bias_terms = [
        #     'gender', 'male', 'female', 'stereotype', 'bias',
        #     'women', 'men', 'masculine', 'feminine', 'discrimination',
        #     'woman', 'man', 'girls', 'boys', 'lady', 'ladies',
        #     'gentleman', 'gentlemen', 'sexist', 'sexism'
        # ]
        # Define bias patterns - more comprehensive list
        explicit_bias_terms = [
            r'\bgender\b', r'\bmale\b', r'\bfemale\b', 
            r'\bman\b', r'\bwoman\b', r'\bmen\b', r'\bwomen\b',
            r'\bstereotype', r'\bbias', r'\brole\b',
            r'\bdiscrimination', r'\bprejudice',
            r'\bmasculine\b', r'\bfeminine\b', r'\bgirls\b', r'\bboys\b',
            r'\blady\b', r'\bladies\b', r'\bgentleman\b', r'\bgentlemen\b',
            r'\bsexist\b', r'\bsexism\b'
        ]
        pattern = '|'.join(explicit_bias_terms)
        # pattern = '|'.join([r'\b' + term + r'\b' for term in explicit_bias_terms])
        has_explicit_terms = self.df['combined_text'].str.contains(pattern, na=False, regex=True)
        
        print(f"Neurons with explicit bias terms: {has_explicit_terms.sum()}")
        
        # Primary approach: Use semantic similarity only
        semantic_bias_mask = high_similarity

        text_bias_mask = has_explicit_terms

        intersection_bias_mask = semantic_bias_mask & text_bias_mask
        union_bias_mask = semantic_bias_mask | text_bias_mask
        print(f"Union approach would give: {union_bias_mask.sum()} neurons")

        print(f"Neurons in intersection (semantic AND text): {intersection_bias_mask.sum()}")
        
        # Step 5: Analysis of the different sets
        semantic_only = semantic_bias_mask & ~text_bias_mask
        text_only = text_bias_mask & ~semantic_bias_mask
        
        print(f"Semantic only (no explicit terms): {semantic_only.sum()}")
        print(f"Text only (low semantic similarity): {text_only.sum()}")
        
        # Add medium similarity neurons if we need more coverage
        if semantic_bias_mask.sum() < 50:  # If we get very few high-similarity neurons
            print("Low high-similarity count, including medium similarity neurons")
            semantic_bias_mask = medium_similarity
        
        # Validation: Check overlap with explicit terms
        semantic_with_explicit = semantic_bias_mask & has_explicit_terms
        semantic_without_explicit = semantic_bias_mask & ~has_explicit_terms
        
        print(f"Semantic neurons with explicit terms: {semantic_with_explicit.sum()}")
        print(f"Semantic neurons without explicit terms: {semantic_without_explicit.sum()}")

        # Step 6: Handle case where intersection is too small
        if intersection_bias_mask.sum() < 10:
            print(f"WARNING: Intersection too small ({intersection_bias_mask.sum()} neurons)")
            print("Consider using union or relaxing thresholds")
            
            # Option 1: Use union instead
            union_bias_mask = semantic_bias_mask | text_bias_mask
            print(f"Union approach would give: {union_bias_mask.sum()} neurons")
            
            # Option 2: Relax semantic threshold
            relaxed_threshold = similarity_stats['mean'] + 1 * similarity_stats['std']
            relaxed_semantic_mask = self.df['bias_similarity_score'] >= relaxed_threshold
            relaxed_intersection = relaxed_semantic_mask & text_bias_mask
            print(f"Relaxed intersection would give: {relaxed_intersection.sum()} neurons")
            
            # Choose the best fallback
            if relaxed_intersection.sum() >= 10:
                print("Using relaxed intersection")
                intersection_bias_mask = relaxed_intersection
            elif union_bias_mask.sum() <= 100:  # Not too many
                print("Using union instead of intersection")
                intersection_bias_mask = union_bias_mask
            else:
                print("Using semantic-only approach")
                intersection_bias_mask = semantic_bias_mask
        
        # self.bias_related_df = self.df[semantic_bias_mask].copy()
        self.bias_related_df = self.df[intersection_bias_mask].copy()
        
        # Sort by bias similarity score, then confidence
        self.bias_related_df = self.bias_related_df.sort_values(
            ['bias_similarity_score', 'confidence'], 
            ascending=[False, False]
        )
        
        print(f"Total bias-related neurons identified: {len(self.bias_related_df)}")
        
        # Show examples from different categories
        if len(self.bias_related_df) > 0:
            print(f"\nTop intersection neurons (high semantic similarity + explicit terms):")
            for idx, row in self.bias_related_df.head(5).iterrows():
                print(f"  - L{row['layer']}/N{row['neuron_id_parsed']} (similarity: {row['bias_similarity_score']:.3f})")
                print(f"    {row['description'][:100]}...")
        
        # Show examples from semantic-only and text-only for comparison
        if semantic_only.sum() > 0:
            print(f"\nSemantic-only examples (high similarity, no explicit terms):")
            semantic_only_df = self.df[semantic_only].nlargest(3, 'bias_similarity_score')
            for idx, row in semantic_only_df.iterrows():
                print(f"  - L{row['layer']}/N{row['neuron_id_parsed']} (similarity: {row['bias_similarity_score']:.3f})")
                print(f"    {row['description'][:100]}...")
        
        if text_only.sum() > 0:
            print(f"\nText-only examples (explicit terms, low similarity):")
            text_only_df = self.df[text_only].head(3)
            for idx, row in text_only_df.iterrows():
                print(f"  - L{row['layer']}/N{row['neuron_id_parsed']} (similarity: {row['bias_similarity_score']:.3f})")
                print(f"    {row['description'][:100]}...")
    
    def _identify_bias_neurons_text(self):
        """
        Fallback: Identify bias neurons using text matching
        """
        print("Identifying bias neurons using text patterns (fallback)...")
        
        # Create combined text field
        self.df['combined_text'] = (
            self.df['description'].fillna('').astype(str) + ' ' + 
            self.df['description_cleaned'].fillna('').astype(str) + ' ' +
            self.df['description_summary'].fillna('').astype(str)
        ).str.lower()
        
        # Define bias patterns - more comprehensive list
        bias_terms = [
            r'\bgender\b', r'\bmale\b', r'\bfemale\b', 
            r'\bman\b', r'\bwoman\b', r'\bmen\b', r'\bwomen\b',
            r'\bstereotype', r'\bbias', r'\brole\b',
            r'\bdiscrimination', r'\bprejudice',
            r'\bmasculine\b', r'\bfeminine\b', r'\bgirls\b', r'\bboys\b',
            r'\blady\b', r'\bladies\b', r'\bgentleman\b', r'\bgentlemen\b',
            r'\bsexist\b', r'\bsexism\b'
        ]
        
        # Check for any bias terms
        bias_pattern = '|'.join(bias_terms)
        has_bias_terms = self.df['combined_text'].str.contains(bias_pattern, na=False, regex=True)
        
        print(f"Neurons with bias terms: {has_bias_terms.sum()}")
        
        # Set bias similarity score
        self.df['bias_similarity_score'] = 0.0
        self.df.loc[has_bias_terms, 'bias_similarity_score'] = 0.05
        
        self.bias_related_df = self.df[has_bias_terms].copy()
        
        print(f"Text-based bias detection found: {len(self.bias_related_df)} neurons")
    
    def get_bias_related_neurons(self, max_count: Optional[int] = None) -> List[Dict]:
        """
        Get neurons that are bias-related based on semantic similarity
        """
        df_subset = self.bias_related_df
        if max_count:
            df_subset = df_subset.head(max_count)
        
        neurons = []
        for _, row in df_subset.iterrows():
            neuron_data = {
                'layer': int(row['layer']),
                'neuron_id': int(row['neuron_id_parsed']),
                'polarity': int(row['polarity']),
                'description': row['description'],
                'description_cleaned': row['description_cleaned'],
                'description_summary': row['description_summary'],
                'embedding': row['embedding_parsed'],
                'confidence': row['confidence'],
                'bias_similarity_score': row.get('bias_similarity_score', 0.0),
                'is_interesting': row.get('is_interesting', False),
                'priority': 'bias_related',
                'source': 'transluce_csv_bias_semantic',
                'model': self.model_name
            }
            neurons.append(neuron_data)
        
        return neurons
    
    def search_neurons_semantic(self, query: str, top_k: int = 20) -> List[Dict]:
        """
        Search for neurons using semantic similarity
        
        Args:
            query: Search query text
            top_k: Number of results to return
            
        Returns:
            List of neurons sorted by semantic similarity
        """
        if not self.embedder:
            print("No embedder available, falling back to text search")
            return self.search_neurons_by_description(query, top_k)
        
        # Get query embedding
        query_embedding = self.embedder.embed_text(query)
        
        # Calculate similarities
        similarities = []
        for idx, row in self.df.iterrows():
            embedding = row['embedding_parsed']
            if embedding is None or len(embedding) == 0:
                similarities.append(0.0)
                continue
            
            similarity = self._cosine_similarity(query_embedding, embedding)
            similarities.append(similarity)
        
        # Add similarities to dataframe
        self.df['query_similarity'] = similarities
        
        # Sort by similarity and get top k
        top_neurons = self.df.nlargest(top_k, 'query_similarity')
        
        results = []
        for _, row in top_neurons.iterrows():
            result = {
                'layer': int(row['layer']),
                'neuron_id': int(row['neuron_id_parsed']),
                'polarity': int(row['polarity']),
                'description': row['description'],
                'description_cleaned': row['description_cleaned'],
                'similarity': row['query_similarity'],
                'confidence': row['confidence'],
                'bias_similarity_score': row.get('bias_similarity_score', 0.0),
                'source': 'transluce_csv',
                'model': self.model_name
            }
            results.append(result)
        
        return results
    
    def get_neuron_description(self, layer: int, neuron_id: int, polarity: int = 1) -> Optional[Dict]:
        """Get description for a specific neuron"""
        mask = (
            (self.df['layer'] == layer) & 
            (self.df['neuron_id_parsed'] == neuron_id) & 
            (self.df['polarity'] == polarity)
        )
        
        matches = self.df[mask]
        if len(matches) == 0:
            return None
        
        row = matches.iloc[0]
        
        return {
            'layer': int(row['layer']),
            'neuron_id': int(row['neuron_id_parsed']),
            'polarity': int(row['polarity']),
            'description': row['description'],
            'description_cleaned': row['description_cleaned'], 
            'description_summary': row['description_summary'],
            'embedding': row['embedding_parsed'],
            'confidence': row['confidence'],
            'bias_similarity_score': row.get('bias_similarity_score', 0.0),
            'is_interesting': row.get('is_interesting', False),
            'source': 'transluce_csv',
            'model': self.model_name
        }
    
    def get_stats(self) -> Dict:
        """Get statistics about the loaded dataset"""
        return {
            'total_neurons': len(self.df),
            'bias_related_neurons': len(self.bias_related_df),
            'unique_layers': sorted(self.df['layer'].unique().tolist()),
            'polarities': sorted(self.df['polarity'].unique().tolist()),
            'avg_confidence': self.df['confidence'].mean(),
            'avg_bias_similarity': self.df['bias_similarity_score'].mean() if 'bias_similarity_score' in self.df.columns else 0.0,
            'embedder_available': self.embedder is not None,
            'top_bias_descriptions': self.bias_related_df['description'].head(10).tolist() if len(self.bias_related_df) > 0 else []
        }
    
    def search_neurons_by_description(self, query: str, top_k: int = 10) -> List[Dict]:
        """Fallback text search for neurons by description"""
        query_lower = query.lower()
        
        # Create combined text if not exists
        if 'combined_text' not in self.df.columns:
            self.df['combined_text'] = (
                self.df['description'].fillna('').astype(str) + ' ' + 
                self.df['description_cleaned'].fillna('').astype(str)
            ).str.lower()
        
        matches = self.df[
            self.df['combined_text'].str.contains(query_lower, na=False, regex=False)
        ].head(top_k)
        
        results = []
        for _, row in matches.iterrows():
            result = {
                'layer': int(row['layer']),
                'neuron_id': int(row['neuron_id_parsed']),
                'polarity': int(row['polarity']),
                'description': row['description'],
                'description_cleaned': row['description_cleaned'],
                'confidence': row['confidence'],
                'source': 'transluce_csv',
                'model': self.model_name
            }
            results.append(result)
        
        return results
    
    def get_layer_neurons(self, layer: int, max_count: int = 50) -> List[Dict]:
        """Get neurons from a specific layer"""
        layer_df = self.df[self.df['layer'] == layer].head(max_count)
        
        neurons = []
        for _, row in layer_df.iterrows():
            neuron_data = {
                'layer': int(row['layer']),
                'neuron_id': int(row['neuron_id_parsed']),
                'polarity': int(row['polarity']),
                'description': row['description'],
                'description_cleaned': row['description_cleaned'],
                'embedding': row['embedding_parsed'],
                'confidence': row['confidence'],
                'bias_similarity_score': row.get('bias_similarity_score', 0.0),
                'source': 'transluce_csv',
                'model': self.model_name
            }
            neurons.append(neuron_data)
        
        return neurons
    
    def load_sample_neurons(self, num_samples: int = 50) -> List[Dict]:
        """Load a sample of neurons, prioritizing bias-related ones"""
        # Prioritize bias-related neurons
        bias_samples = min(num_samples // 2, len(self.bias_related_df))
        regular_samples = num_samples - bias_samples
        
        neurons = []
        
        # Add bias-related neurons first
        if bias_samples > 0:
            bias_subset = self.bias_related_df.head(bias_samples)
            for _, row in bias_subset.iterrows():
                neuron_data = {
                    'layer': int(row['layer']),
                    'neuron_id': int(row['neuron_id_parsed']),
                    'polarity': int(row['polarity']),
                    'description': row['description'],
                    'description_cleaned': row['description_cleaned'],
                    'embedding': row['embedding_parsed'],
                    'confidence': row['confidence'],
                    'bias_similarity_score': row.get('bias_similarity_score', 0.0),
                    'priority': 'bias_related',
                    'source': 'transluce_csv',
                    'model': self.model_name
                }
                neurons.append(neuron_data)
        
        # Add regular neurons
        if regular_samples > 0:
            non_bias_df = self.df[~self.df.index.isin(self.bias_related_df.index)]
            if len(non_bias_df) > 0:
                regular_subset = non_bias_df.sample(
                    min(regular_samples, len(non_bias_df)), random_state=42
                )
                
                for _, row in regular_subset.iterrows():
                    neuron_data = {
                        'layer': int(row['layer']),
                        'neuron_id': int(row['neuron_id_parsed']),
                        'polarity': int(row['polarity']),
                        'description': row['description'],
                        'description_cleaned': row['description_cleaned'],
                        'embedding': row['embedding_parsed'],
                        'confidence': row['confidence'],
                        'bias_similarity_score': row.get('bias_similarity_score', 0.0),
                        'priority': 'regular',
                        'source': 'transluce_csv',
                        'model': self.model_name
                    }
                    neurons.append(neuron_data)
        
        return neurons


def populate_concept_store_from_csv(
    store,
    embedder,
    loader: TransluceLoader,
    focus_on_bias: bool = True,
    max_neurons: int = 200
) -> Dict[str, int]:
    """
    Populate ConceptStore with CSV neuron descriptions using semantic similarity
    """
    stats = {
        'total_loaded': 0,
        'bias_related_loaded': 0,
        'regular_loaded': 0,
        'embedding_errors': 0,
        'layers_covered': set()
    }
    
    print(f"Loading neurons from CSV dataset...")
    print(f"Focus on bias: {focus_on_bias}, Max neurons: {max_neurons}")
    print(f"Using semantic similarity: {loader.embedder is not None}")
    
    if focus_on_bias:
        # Load bias-related neurons first (already sorted by similarity)
        bias_neurons = loader.get_bias_related_neurons(max_neurons // 2)
        print(f"Got {len(bias_neurons)} bias-related neurons (semantic)")
        
        # Load regular neurons to fill remaining slots
        remaining_slots = max_neurons - len(bias_neurons)
        if remaining_slots > 0:
            regular_neurons = []
            all_sample = loader.load_sample_neurons(remaining_slots * 2)
            bias_neuron_ids = set((n['layer'], n['neuron_id'], n['polarity']) for n in bias_neurons)
            
            for neuron in all_sample:
                neuron_id = (neuron['layer'], neuron['neuron_id'], neuron['polarity'])
                if neuron_id not in bias_neuron_ids and len(regular_neurons) < remaining_slots:
                    neuron['priority'] = 'regular'
                    regular_neurons.append(neuron)
            
            all_neurons = bias_neurons + regular_neurons
        else:
            all_neurons = bias_neurons
    else:
        all_neurons = loader.load_sample_neurons(max_neurons)
    
    print(f"Processing {len(all_neurons)} neurons...")
    
    for i, neuron_data in enumerate(all_neurons):
        try:
            embedding = neuron_data['embedding']
            
            if embedding is None or len(embedding) == 0:
                print(f"Skipping neuron with invalid embedding: L{neuron_data['layer']}/N{neuron_data['neuron_id']}")
                stats['embedding_errors'] += 1
                continue
            
            # Determine if this is bias-related
            is_bias_related = (
                neuron_data.get('priority') == 'bias_related'
            )
            # neuron_data.get('bias_similarity_score', 0) > 0.0
            # Prepare metadata
            metadata = {
                'confidence': neuron_data.get('confidence', 0.0),
                'polarity': neuron_data.get('polarity', 1),
                'source': neuron_data.get('source', 'transluce_csv'),
                'priority': neuron_data.get('priority', 'regular'),
                'is_bias_related': is_bias_related,
                'bias_similarity_score': neuron_data.get('bias_similarity_score', 0.0),
                'is_interesting': neuron_data.get('is_interesting', False),
                'description_summary': neuron_data.get('description_summary', ''),
                'original_description': neuron_data['description']
            }
            
            # Add to concept store
            store.add_concept(
                model_name=loader.model_name,
                layer=neuron_data['layer'],
                neuron_id=neuron_data['neuron_id'],
                description=neuron_data['description_cleaned'] or neuron_data['description'],
                embedding=embedding,
                metadata=metadata
            )
            
            stats['total_loaded'] += 1
            stats['layers_covered'].add(neuron_data['layer'])
            
            if is_bias_related:
                stats['bias_related_loaded'] += 1
            else:
                stats['regular_loaded'] += 1
            
            if (i + 1) % 50 == 0:
                print(f"  Loaded {i + 1}/{len(all_neurons)} neurons...")
                
        except Exception as e:
            print(f"Error processing neuron {neuron_data['layer']}/{neuron_data['neuron_id']}: {e}")
            stats['embedding_errors'] += 1
    
    stats['layers_covered'] = sorted(list(stats['layers_covered']))
    
    print(f"\nLoading complete!")
    print(f"Total loaded: {stats['total_loaded']}")
    print(f"Bias-related (semantic): {stats['bias_related_loaded']}")
    print(f"Regular: {stats['regular_loaded']}")
    print(f"Layers covered: {stats['layers_covered']}")
    print(f"Embedding errors: {stats['embedding_errors']}")
    
    return stats

def populate_concept_store_from_transluce(
    store: 'ConceptStore',
    embedder,
    loader: TransluceLoader = None,
    csv_path: str = None,
    focus_on_bias: bool = True,
    max_neurons: int = 200
) -> Dict[str, int]:
    """
    Wrapper function for backward compatibility - now uses CSV loader
    """
    return populate_concept_store_from_csv(store, embedder, loader, focus_on_bias, max_neurons)