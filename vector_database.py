import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional, Any, Union
import logging
import os
from pathlib import Path
import numpy as np
from PIL import Image
import base64
import io
from datetime import datetime

# Import configuration
from config import get_config

class VectorDB:
    """
    Vector database class for managing text and image embeddings using ChromaDB
    """
    
    def __init__(self, persist_directory: str = None, log_level: str = None, 
                 text_model: str = None, image_model: str = None):
        """
        Initialize the Vector Database with ChromaDB and embedding models
        
        Args:
            persist_directory (str): Directory to persist the database (from config if None)
            log_level (str): Logging level (from config if None) 
            text_model (str): Text embedding model name (from config if None)
            image_model (str): Image embedding model name (from config if None)
        """
        # Get configuration
        config = get_config()
        
        # Use provided values or fall back to config
        self.persist_directory = Path(persist_directory or config.get('database.vector_db_path'))
        self.persist_directory.mkdir(exist_ok=True)
        
        log_level = log_level or config.get('logging.level')
        self.text_model_name = text_model or config.get('models.text_embedding_model')
        self.image_model_name = image_model or config.get('models.image_embedding_model')
        
        # Setup logging
        logging.basicConfig(level=getattr(logging, log_level.upper()))
        self.logger = logging.getLogger(__name__)
        
        self.logger.info(f"Initializing VectorDB with persist_directory: {self.persist_directory}")
        
        try:
            # Initialize ChromaDB client with persistence
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            self.logger.info(" ChromaDB client initialized successfully")
            
            # Initialize embedding models
            self.logger.info("Loading embedding models...")
            
            # Text embedding model
            self.text_model = SentenceTransformer(self.text_model_name)
            self.logger.info(f"✓ Text embedding model ({self.text_model_name}) loaded")
            
            # Image embedding model - CLIP for multimodal embeddings
            self.image_model = SentenceTransformer(self.image_model_name)
            self.logger.info(f"✓ Image embedding model ({self.image_model_name}) loaded")
            
            # Store collection references
            self.text_collection = None
            self.image_collection = None
            
        except Exception as e:
            self.logger.error(f"Failed to initialize VectorDB: {str(e)}")
            raise
    
    def create_collections(self) -> bool:
        """
        Create text and image embedding collections
        
        Returns:
            bool: True if collections created successfully
        """
        self.logger.info("Creating ChromaDB collections...")
        
        try:
            # Create text embeddings collection
            try:
                self.text_collection = self.client.create_collection(
                    name="text_embeddings",
                    metadata={"description": "Text chunks from video transcriptions"}
                )
                self.logger.info("✓ Created 'text_embeddings' collection")
            except Exception as e:
                if "already exists" in str(e).lower():
                    self.text_collection = self.client.get_collection("text_embeddings")
                    self.logger.info("✓ Retrieved existing 'text_embeddings' collection")
                else:
                    raise e
            
            # Create image embeddings collection
            try:
                self.image_collection = self.client.create_collection(
                    name="image_embeddings",
                    metadata={"description": "Frame embeddings from video frames"}
                )
                self.logger.info("✓ Created 'image_embeddings' collection")
            except Exception as e:
                if "already exists" in str(e).lower():
                    self.image_collection = self.client.get_collection("image_embeddings")
                    self.logger.info("✓ Retrieved existing 'image_embeddings' collection")
                else:
                    raise e
            
            # Log collection info
            text_count = self.text_collection.count()
            image_count = self.image_collection.count()
            self.logger.info(f"Collections ready - Text: {text_count} items, Images: {image_count} items")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to create collections: {str(e)}")
            return False
    
    def add_text_embeddings(self, texts: List[str], metadatas: List[Dict], ids: List[str]) -> bool:
        """
        Add text embeddings to the text collection
        
        Args:
            texts (List[str]): List of text chunks
            metadatas (List[Dict]): List of metadata dictionaries
            ids (List[str]): List of unique IDs
            
        Returns:
            bool: True if embeddings added successfully
        """
        self.logger.info(f"Adding {len(texts)} text embeddings to collection")
        
        if not self.text_collection:
            if not self.create_collections():
                self.logger.error("Failed to create collections")
                return False
        
        if len(texts) != len(metadatas) or len(texts) != len(ids):
            self.logger.error("Texts, metadatas, and ids must have the same length")
            return False
        
        try:
            # Generate embeddings for all texts
            self.logger.debug("Generating text embeddings...")
            embeddings = self.text_model.encode(texts).tolist()
            self.logger.debug(f"Generated {len(embeddings)} embeddings of dimension {len(embeddings[0])}")
            
            # Add to collection
            self.text_collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            self.logger.info(f"✓ Successfully added {len(texts)} text embeddings")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add text embeddings: {str(e)}")
            return False
    
    def add_image_embeddings(self, image_paths: List[str], metadatas: List[Dict], ids: List[str]) -> bool:
        """
        Add image embeddings to the image collection
        
        Args:
            image_paths (List[str]): List of image file paths
            metadatas (List[Dict]): List of metadata dictionaries
            ids (List[str]): List of unique IDs
            
        Returns:
            bool: True if embeddings added successfully
        """
        self.logger.info(f"Adding {len(image_paths)} image embeddings to collection")
        
        if not self.image_collection:
            if not self.create_collections():
                self.logger.error("Failed to create collections")
                return False
        
        if len(image_paths) != len(metadatas) or len(image_paths) != len(ids):
            self.logger.error("Image paths, metadatas, and ids must have the same length")
            return False
        
        try:
            # Load and process images
            images = []
            valid_paths = []
            valid_metadatas = []
            valid_ids = []
            
            for i, image_path in enumerate(image_paths):
                try:
                    if not os.path.exists(image_path):
                        self.logger.warning(f"Image file not found: {image_path}")
                        continue
                    
                    # Load image
                    image = Image.open(image_path)
                    if image.mode != 'RGB':
                        image = image.convert('RGB')
                    
                    images.append(image)
                    valid_paths.append(image_path)
                    valid_metadatas.append(metadatas[i])
                    valid_ids.append(ids[i])
                    
                except Exception as e:
                    self.logger.warning(f"Failed to load image {image_path}: {str(e)}")
                    continue
            
            if not images:
                self.logger.error("No valid images found")
                return False
            
            # Generate embeddings for all images
            self.logger.debug(f"Generating embeddings for {len(images)} images...")
            embeddings = self.image_model.encode(images).tolist()
            self.logger.debug(f"Generated {len(embeddings)} embeddings of dimension {len(embeddings[0])}")
            
            # Convert images to base64 for storage (optional - you might want to store just paths)
            image_documents = []
            for path in valid_paths:
                image_documents.append(path)  # Store the path as document
            
            # Add to collection
            self.image_collection.add(
                embeddings=embeddings,
                documents=image_documents,
                metadatas=valid_metadatas,
                ids=valid_ids
            )
            
            self.logger.info(f"✓ Successfully added {len(embeddings)} image embeddings")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add image embeddings: {str(e)}")
            return False
    
    def query_text_embeddings(self, query_text: str, n_results: int = 5, 
                             where: Optional[Dict] = None) -> Dict:
        """
        Query text embeddings collection
        
        Args:
            query_text (str): Text query
            n_results (int): Number of results to return
            where (Optional[Dict]): Metadata filter conditions
            
        Returns:
            Dict: Query results with documents, metadatas, distances, and ids
        """
        self.logger.info(f"Querying text embeddings for: '{query_text}' (n_results={n_results})")
        
        if not self.text_collection:
            if not self.create_collections():
                self.logger.error("Failed to create collections")
                return {}
        
        try:
            # Generate query embedding
            query_embedding = self.text_model.encode([query_text]).tolist()
            
            # Query the collection
            query_params = {
                'query_embeddings': query_embedding,
                'n_results': n_results,
                'include': ['documents', 'metadatas', 'distances']
            }
            
            # Only add where clause if it's not None
            if where is not None:
                query_params['where'] = where
                
            results = self.text_collection.query(**query_params)
            
            self.logger.info(f"✓ Found {len(results['ids'][0])} text results")
            
            # Format results
            formatted_results = {
                'ids': results['ids'][0],
                'documents': results['documents'][0],
                'metadatas': results['metadatas'][0],
                'distances': results['distances'][0]
            }
            
            return formatted_results
            
        except Exception as e:
            self.logger.error(f"Failed to query text embeddings: {str(e)}")
            return {}
    
    def query_image_embeddings(self, query_image_path: str, n_results: int = 5,
                              where: Optional[Dict] = None) -> Dict:
        """
        Query image embeddings collection using an image
        
        Args:
            query_image_path (str): Path to query image
            n_results (int): Number of results to return
            where (Optional[Dict]): Metadata filter conditions
            
        Returns:
            Dict: Query results with documents, metadatas, distances, and ids
        """
        self.logger.info(f"Querying image embeddings with image: {query_image_path} (n_results={n_results})")
        
        if not self.image_collection:
            if not self.create_collections():
                self.logger.error("Failed to create collections")
                return {}
        
        try:
            # Load and process query image
            if not os.path.exists(query_image_path):
                self.logger.error(f"Query image not found: {query_image_path}")
                return {}
            
            query_image = Image.open(query_image_path)
            if query_image.mode != 'RGB':
                query_image = query_image.convert('RGB')
            
            # Generate query embedding
            query_embedding = self.image_model.encode([query_image]).tolist()
            
            # Query the collection
            results = self.image_collection.query(
                query_embeddings=query_embedding,
                n_results=n_results,
                where=where,
                include=['documents', 'metadatas', 'distances']
            )
            
            self.logger.info(f"✓ Found {len(results['ids'][0])} image results")
            
            # Format results
            formatted_results = {
                'ids': results['ids'][0],
                'documents': results['documents'][0],
                'metadatas': results['metadatas'][0],
                'distances': results['distances'][0]
            }
            
            return formatted_results
            
        except Exception as e:
            self.logger.error(f"Failed to query image embeddings: {str(e)}")
            return {}
    
    def query_text_with_text(self, query_text: str, n_results: int = 5,
                            where: Optional[Dict] = None) -> Dict:
        """
        Alias for query_text_embeddings for consistency
        """
        return self.query_text_embeddings(query_text, n_results, where)
    
    def query_images_with_text(self, query_text: str, n_results: int = 5,
                              where: Optional[Dict] = None) -> Dict:
        """
        Query image embeddings using text (cross-modal search)
        
        Args:
            query_text (str): Text query to search for similar images
            n_results (int): Number of results to return
            where (Optional[Dict]): Metadata filter conditions
            
        Returns:
            Dict: Query results with image documents, metadatas, distances, and ids
        """
        self.logger.info(f"Cross-modal query: searching images with text '{query_text}'")
        
        if not self.image_collection:
            if not self.create_collections():
                self.logger.error("Failed to create collections")
                return {}
        
        try:
            # Generate text embedding using the image model (CLIP supports cross-modal)
            query_embedding = self.image_model.encode([query_text]).tolist()
            
            # Query the image collection
            results = self.image_collection.query(
                query_embeddings=query_embedding,
                n_results=n_results,
                where=where,
                include=['documents', 'metadatas', 'distances']
            )
            
            self.logger.info(f"✓ Found {len(results['ids'][0])} cross-modal results")
            
            # Format results
            formatted_results = {
                'ids': results['ids'][0],
                'documents': results['documents'][0],
                'metadatas': results['metadatas'][0],
                'distances': results['distances'][0]
            }
            
            return formatted_results
            
        except Exception as e:
            self.logger.error(f"Failed to perform cross-modal query: {str(e)}")
            return {}
    
    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete a collection from the database
        
        Args:
            collection_name (str): Name of collection to delete
            
        Returns:
            bool: True if collection deleted successfully
        """
        self.logger.info(f"Deleting collection: {collection_name}")
        
        try:
            self.client.delete_collection(collection_name)
            
            # Clear local references
            if collection_name == "text_embeddings":
                self.text_collection = None
            elif collection_name == "image_embeddings":
                self.image_collection = None
            
            self.logger.info(f"✓ Collection '{collection_name}' deleted successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to delete collection '{collection_name}': {str(e)}")
            return False
    
    def get_collection_info(self) -> Dict:
        """
        Get information about all collections
        
        Returns:
            Dict: Information about collections
        """
        try:
            info = {}
            
            # Get text collection info
            if self.text_collection:
                text_count = self.text_collection.count()
                info['text_embeddings'] = {
                    'count': text_count,
                    'name': 'text_embeddings'
                }
            
            # Get image collection info
            if self.image_collection:
                image_count = self.image_collection.count()
                info['image_embeddings'] = {
                    'count': image_count,
                    'name': 'image_embeddings'
                }
            
            self.logger.info(f"Collection info: {info}")
            return info
            
        except Exception as e:
            self.logger.error(f"Failed to get collection info: {str(e)}")
            return {}
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the vector database
        
        Returns:
            Dict: Health status information
        """
        try:
            # Check if client is responsive
            heartbeat = self.client.heartbeat()
            
            # Get collection counts
            text_count = 0
            image_count = 0
            
            if self.text_collection:
                text_count = self.text_collection.count()
            if self.image_collection:
                image_count = self.image_collection.count()
            
            return {
                'status': 'healthy',
                'heartbeat': heartbeat,
                'collections': {
                    'text_embeddings': text_count,
                    'image_embeddings': image_count
                },
                'embedding_models': {
                    'text_model': self.text_model_name,
                    'image_model': self.image_model_name
                }
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def reset_database(self) -> bool:
        """
        Reset the entire database (delete all collections)
        
        Returns:
            bool: True if reset successful
        """
        self.logger.warning("Resetting entire database - this will delete all data!")
        
        try:
            self.client.reset()
            self.text_collection = None
            self.image_collection = None
            
            self.logger.info("✓ Database reset successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to reset database: {str(e)}")
            return False
    
    def add_text_embeddings_with_transaction(self, embeddings: List[Dict[str, Any]], transaction_id: str = None) -> bool:
        """
        Add text embeddings with transaction support
        
        Args:
            embeddings: List of embedding data with text, metadata, etc.
            transaction_id: Optional transaction ID for tracking
            
        Returns:
            bool: Success status
        """
        try:
            if not self.text_collection:
                self.create_collections()
            
            documents = []
            metadatas = []
            ids = []
            
            for i, embedding_data in enumerate(embeddings):
                # Generate unique ID
                embed_id = f"{embedding_data.get('video_id', 'unknown')}_{embedding_data.get('chunk_index', i)}"
                if transaction_id:
                    embed_id += f"_tx_{transaction_id}"
                
                ids.append(embed_id)
                documents.append(embedding_data.get('text', ''))
                
                # Add transaction info to metadata
                metadata = embedding_data.get('metadata', {}).copy()
                if transaction_id:
                    metadata['transaction_id'] = transaction_id
                metadata['added_at'] = str(datetime.utcnow())
                metadatas.append(metadata)
            
            # Add to collection
            self.text_collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            
            self.logger.debug(f" Added {len(embeddings)} text embeddings (tx: {transaction_id})")
            return True
            
        except Exception as e:
            self.logger.error(f" Failed to add text embeddings: {e}")
            return False
    
    def add_image_embeddings_with_transaction(self, embeddings: List[Dict[str, Any]], transaction_id: str = None) -> bool:
        """
        Add image embeddings with transaction support
        
        Args:
            embeddings: List of embedding data with image paths, metadata, etc.
            transaction_id: Optional transaction ID for tracking
            
        Returns:
            bool: Success status
        """
        try:
            if not self.image_collection:
                self.create_collections()
            
            documents = []
            metadatas = []
            ids = []
            
            for i, embedding_data in enumerate(embeddings):
                # Generate unique ID
                embed_id = f"{embedding_data.get('video_id', 'unknown')}_frame_{embedding_data.get('timestamp', i)}"
                if transaction_id:
                    embed_id += f"_tx_{transaction_id}"
                
                ids.append(embed_id)
                
                # Use file path or description as document
                document = embedding_data.get('file_path', embedding_data.get('description', ''))
                documents.append(document)
                
                # Add transaction info to metadata
                metadata = embedding_data.get('metadata', {}).copy()
                if transaction_id:
                    metadata['transaction_id'] = transaction_id
                metadata['added_at'] = str(datetime.utcnow())
                metadatas.append(metadata)
            
            # Add to collection  
            self.image_collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            
            self.logger.debug(f" Added {len(embeddings)} image embeddings (tx: {transaction_id})")
            return True
            
        except Exception as e:
            self.logger.error(f" Failed to add image embeddings: {e}")
            return False
    
    def validate_collection_integrity(self) -> Dict[str, Any]:
        """
        Validate the integrity of vector collections
        
        Returns:
            Dict containing validation results
        """
        validation_result = {
            'timestamp': datetime.utcnow().isoformat(),
            'text_collection': {'status': 'unknown', 'count': 0},
            'image_collection': {'status': 'unknown', 'count': 0},
            'overall_status': 'unknown'
        }
        
        try:
            # Check text collection
            if self.text_collection:
                try:
                    text_count = self.text_collection.count()
                    validation_result['text_collection'] = {
                        'status': 'healthy',
                        'count': text_count
                    }
                except Exception as e:
                    validation_result['text_collection'] = {
                        'status': 'error',
                        'error': str(e),
                        'count': 0
                    }
            
            # Check image collection
            if self.image_collection:
                try:
                    image_count = self.image_collection.count()
                    validation_result['image_collection'] = {
                        'status': 'healthy', 
                        'count': image_count
                    }
                except Exception as e:
                    validation_result['image_collection'] = {
                        'status': 'error',
                        'error': str(e),
                        'count': 0
                    }
            
            # Determine overall status
            text_ok = validation_result['text_collection']['status'] == 'healthy'
            image_ok = validation_result['image_collection']['status'] == 'healthy'
            
            if text_ok and image_ok:
                validation_result['overall_status'] = 'healthy'
            elif text_ok or image_ok:
                validation_result['overall_status'] = 'partial'
            else:
                validation_result['overall_status'] = 'degraded'
                
        except Exception as e:
            validation_result['overall_status'] = 'error'
            validation_result['error'] = str(e)
        
        return validation_result

# Example usage and testing
# Main function commented out - this module should be imported only
if __name__ == "__main__":
    print("This module should be imported, not run directly")
    print("Use process_video.py for video processing and Q_and_A.py for queries")
