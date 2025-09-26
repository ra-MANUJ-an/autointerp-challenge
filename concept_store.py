#!/usr/bin/env python3
import sqlite3
import numpy as np
import pickle
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import json

class ConceptStore:
    """
    A database for storing and searching neural network concept descriptions
    using vector embeddings for semantic similarity search.
    """
    
    def __init__(self, db_path: str = "concepts.db"):
        self.db_path = db_path
        self.conn = None
        self._init_database()
    
    def _init_database(self):
        """Initialize the SQLite database with required tables"""
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS concepts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                layer INTEGER NOT NULL,
                neuron_id INTEGER NOT NULL,
                description TEXT NOT NULL,
                embedding BLOB NOT NULL,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(model_name, layer, neuron_id)
            )
        """)
        
        # Create index for faster searches
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_model_layer 
            ON concepts(model_name, layer)
        """)
        self.conn.commit()
    
    def add_concept(self, 
                   model_name: str,
                   layer: int, 
                   neuron_id: int,
                   description: str,
                   embedding: np.ndarray,
                   metadata: Optional[Dict] = None) -> int:
        """
        Add a concept to the database
        
        Args:
            model_name: Name of the model (e.g., "gpt2-small")
            layer: Layer number
            neuron_id: Neuron index within the layer
            description: Human-readable description of the concept
            embedding: Vector embedding of the description
            metadata: Optional additional metadata
            
        Returns:
            The database ID of the inserted concept
        """
        embedding_blob = pickle.dumps(embedding)
        metadata_json = json.dumps(metadata) if metadata else None
        
        cursor = self.conn.execute("""
            INSERT OR REPLACE INTO concepts 
            (model_name, layer, neuron_id, description, embedding, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (model_name, layer, neuron_id, description, embedding_blob, metadata_json))
        
        self.conn.commit()
        return cursor.lastrowid
    
    def get_concept(self, model_name: str, layer: int, neuron_id: int) -> Optional[Dict]:
        """
        Retrieve a specific concept by model, layer, and neuron ID
        
        Returns:
            Dictionary with concept data or None if not found
        """
        cursor = self.conn.execute("""
            SELECT id, description, embedding, metadata, created_at
            FROM concepts 
            WHERE model_name = ? AND layer = ? AND neuron_id = ?
        """, (model_name, layer, neuron_id))
        
        row = cursor.fetchone()
        if row:
            return {
                'id': row[0],
                'model_name': model_name,
                'layer': layer,
                'neuron_id': neuron_id,
                'description': row[1],
                'embedding': pickle.loads(row[2]),
                'metadata': json.loads(row[3]) if row[3] else None,
                'created_at': row[4]
            }
        return None
    
    def search_similar_concepts(self, 
                              query_embedding: np.ndarray,
                              top_k: int = 10,
                              model_name: Optional[str] = None,
                              layer: Optional[int] = None) -> List[Dict]:
        """
        Find concepts most similar to the query embedding using cosine similarity
        
        Args:
            query_embedding: Vector to search for similar concepts
            top_k: Number of results to return
            model_name: Optional filter by model name
            layer: Optional filter by layer
            
        Returns:
            List of concepts sorted by similarity score (highest first)
        """
        # Build query with optional filters
        base_query = """
            SELECT id, model_name, layer, neuron_id, description, embedding, metadata
            FROM concepts
        """
        conditions = []
        params = []
        
        if model_name:
            conditions.append("model_name = ?")
            params.append(model_name)
        if layer is not None:
            conditions.append("layer = ?")
            params.append(layer)
        
        if conditions:
            base_query += " WHERE " + " AND ".join(conditions)
        
        cursor = self.conn.execute(base_query, params)
        
        results = []
        for row in cursor.fetchall():
            stored_embedding = pickle.loads(row[5])
            
            # Calculate cosine similarity
            similarity = self._cosine_similarity(query_embedding, stored_embedding)
            
            results.append({
                'id': row[0],
                'model_name': row[1],
                'layer': row[2],
                'neuron_id': row[3],
                'description': row[4],
                'similarity': similarity,
                'metadata': json.loads(row[6]) if row[6] else None
            })
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results[:top_k]
    
    def search_by_text(self, 
                      query_text: str,
                      embedding_func,
                      top_k: int = 10,
                      model_name: Optional[str] = None,
                      layer: Optional[int] = None) -> List[Dict]:
        """
        Search for concepts similar to a text query
        
        Args:
            query_text: Text to search for
            embedding_func: Function to convert text to embedding
            top_k: Number of results to return
            model_name: Optional filter by model name
            layer: Optional filter by layer
            
        Returns:
            List of similar concepts
        """
        query_embedding = embedding_func(query_text)
        return self.search_similar_concepts(
            query_embedding, top_k, model_name, layer
        )
    
    def get_all_concepts(self, 
                        model_name: Optional[str] = None,
                        layer: Optional[int] = None) -> List[Dict]:
        """
        Get all concepts, optionally filtered by model and/or layer
        """
        base_query = """
            SELECT id, model_name, layer, neuron_id, description, metadata, created_at
            FROM concepts
        """
        conditions = []
        params = []
        
        if model_name:
            conditions.append("model_name = ?")
            params.append(model_name)
        if layer is not None:
            conditions.append("layer = ?")
            params.append(layer)
        
        if conditions:
            base_query += " WHERE " + " AND ".join(conditions)
        
        base_query += " ORDER BY model_name, layer, neuron_id"
        
        cursor = self.conn.execute(base_query, params)
        
        results = []
        for row in cursor.fetchall():
            results.append({
                'id': row[0],
                'model_name': row[1],
                'layer': row[2],
                'neuron_id': row[3],
                'description': row[4],
                'metadata': json.loads(row[5]) if row[5] else None,
                'created_at': row[6]
            })
        
        return results
    
    def delete_concept(self, model_name: str, layer: int, neuron_id: int) -> bool:
        """
        Delete a concept from the database
        
        Returns:
            True if concept was deleted, False if not found
        """
        cursor = self.conn.execute("""
            DELETE FROM concepts 
            WHERE model_name = ? AND layer = ? AND neuron_id = ?
        """, (model_name, layer, neuron_id))
        
        self.conn.commit()
        return cursor.rowcount > 0
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the concept database
        """
        cursor = self.conn.execute("""
            SELECT 
                COUNT(*) as total_concepts,
                COUNT(DISTINCT model_name) as unique_models,
                COUNT(DISTINCT layer) as unique_layers
            FROM concepts
        """)
        
        row = cursor.fetchone()
        
        # Get model-specific stats
        model_cursor = self.conn.execute("""
            SELECT model_name, COUNT(*) as count
            FROM concepts
            GROUP BY model_name
            ORDER BY count DESC
        """)
        
        model_stats = {}
        for model_row in model_cursor.fetchall():
            model_stats[model_row[0]] = model_row[1]
        
        return {
            'total_concepts': row[0],
            'unique_models': row[1],
            'unique_layers': row[2],
            'concepts_per_model': model_stats
        }
    
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def close(self):
        """Close the database connection"""
        if self.conn:
            self.conn.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()