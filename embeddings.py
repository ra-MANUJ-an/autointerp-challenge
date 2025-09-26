#!/usr/bin/env python3
import openai
import numpy as np
from typing import List, Optional, Union
import os
from sentence_transformers import SentenceTransformer
import time

class OpenAIEmbeddings:
    """
    Wrapper for OpenAI embedding API
    """
    
    def __init__(self, model: str = "text-embedding-3-small", api_key: str = ""):
        self.model = model
        if api_key:
            openai.api_key = api_key
        elif "OPENAI_API_KEY" in os.environ:
            openai.api_key = os.environ["OPENAI_API_KEY"]
        else:
            raise ValueError("OpenAI API key not provided")
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Convert text to embedding vector
        
        Args:
            text: Input text to embed
            
        Returns:
            Numpy array containing the embedding
        """
        response = openai.embeddings.create(
            model=self.model,
            input=text
        )
        return np.array(response.data[0].embedding)
    
    def embed_batch(self, texts: List[str], batch_size: int = 100) -> List[np.ndarray]:
        """
        Convert multiple texts to embeddings in batches
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process at once
            
        Returns:
            List of embedding arrays
        """
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            response = openai.embeddings.create(
                model=self.model,
                input=batch
            )
            
            batch_embeddings = [np.array(data.embedding) for data in response.data]
            embeddings.extend(batch_embeddings)
            
            # Rate limiting
            time.sleep(0.1)
        
        return embeddings


class LocalEmbeddings:
    """
    Local embedding model using SentenceTransformers
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Convert text to embedding vector
        
        Args:
            text: Input text to embed
            
        Returns:
            Numpy array containing the embedding
        """
        return self.model.encode(text)
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """
        Convert multiple texts to embeddings
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding arrays
        """
        embeddings = self.model.encode(texts)
        return [embedding for embedding in embeddings]


# Convenience function
def get_embedder(provider: str = "local", **kwargs):
    """
    Get an embedding provider
    
    Args:
        provider: "openai" or "local"
        **kwargs: Additional arguments for the embedding class
    """
    if provider == "openai":
        return OpenAIEmbeddings(**kwargs)
    elif provider == "local":
        return LocalEmbeddings(**kwargs)
    else:
        raise ValueError(f"Unknown provider: {provider}")