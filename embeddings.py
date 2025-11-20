import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import os


class TextEmbedder:
    """
    Text embedding handler that works with VectorDB
    """
    
    def __init__(self, log_level: str = "INFO"):
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
    def embed_and_store_chunks(self, chunks: List[Dict], video_id: str, 
                              vector_db, batch_size: int = 32) -> bool:
        """
        Embed and store text chunks using the VectorDB
        
        Args:
            chunks: List of text chunks with metadata
            video_id: Video identifier
            vector_db: VectorDB instance
            batch_size: Batch size for processing
            
        Returns:
            bool: Success status
        """
        try:
            if not chunks or not vector_db:
                self.logger.warning("No chunks or vector_db provided")
                return False
                
            # Prepare data for VectorDB
            texts = []
            metadatas = []
            ids = []
            
            for i, chunk in enumerate(chunks):
                # Extract text content
                if isinstance(chunk, dict):
                    text = chunk.get('text', chunk.get('content', str(chunk)))
                    metadata = {
                        'video_id': video_id,
                        'chunk_index': i,
                        'type': 'transcribed_speech',
                        **{k: v for k, v in chunk.items() if k not in ['text', 'content']}
                    }
                else:
                    text = str(chunk)
                    metadata = {
                        'video_id': video_id,
                        'chunk_index': i,
                        'type': 'transcribed_speech'
                    }
                
                texts.append(text)
                metadatas.append(metadata)
                ids.append(f"{video_id}_text_{i}")
            
            # Process in batches
            success_count = 0
            total_batches = (len(texts) + batch_size - 1) // batch_size
            
            for batch_idx in range(total_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(texts))
                
                batch_texts = texts[start_idx:end_idx]
                batch_metadatas = metadatas[start_idx:end_idx]
                batch_ids = ids[start_idx:end_idx]
                
                if vector_db.add_text_embeddings(batch_texts, batch_metadatas, batch_ids):
                    success_count += 1
                    self.logger.debug(f"Batch {batch_idx + 1}/{total_batches} processed successfully")
                else:
                    self.logger.warning(f"Batch {batch_idx + 1}/{total_batches} failed")
            
            success = success_count == total_batches
            if success:
                self.logger.info(f" Successfully embedded {len(texts)} text chunks in {total_batches} batches")
            else:
                self.logger.warning(f" Embedded with issues: {success_count}/{total_batches} batches succeeded")
                
            return success
            
        except Exception as e:
            self.logger.error(f" Error in embed_and_store_chunks: {str(e)}")
            return False


class ImageEmbedder:
    """
    Image embedding handler that works with VectorDB
    """
    
    def __init__(self, log_level: str = "INFO"):
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
    def embed_and_store_frames(self, frames: List[Dict], video_id: str, 
                              vector_db, batch_size: int = 8) -> bool:
        """
        Embed and store frame images using the VectorDB
        
        Args:
            frames: List of frame dicts with image paths and metadata
            video_id: Video identifier
            vector_db: VectorDB instance
            batch_size: Batch size for processing
            
        Returns:
            bool: Success status
        """
        try:
            if not frames or not vector_db:
                self.logger.warning("No frames or vector_db provided")
                return False
                
            # Extract image paths and prepare metadata
            image_paths = []
            metadatas = []
            ids = []
            
            for i, frame in enumerate(frames):
                # Extract image path - try different possible keys
                image_path = None
                for path_key in ['file_path', 'image_path', 'path']:
                    if path_key in frame and frame[path_key]:
                        image_path = frame[path_key]
                        break
                
                if not image_path:
                    self.logger.warning(f"No image_path found in frame {i}")
                    continue
                
                # Check if file exists
                if not os.path.exists(image_path):
                    self.logger.warning(f"Image file not found: {image_path}")
                    continue
                    
                image_paths.append(image_path)
                
                # Create metadata (ensure no None values for ChromaDB validation)
                timestamp = frame.get('timestamp', 0.0)
                chunk_index = frame.get('chunk_index')
                chunk_id = frame.get('chunk_id')
                filename = frame.get('filename')
                
                metadata = {
                    'video_id': str(video_id),  # Ensure string
                    'timestamp': float(timestamp) if timestamp is not None else 0.0,
                    'chunk_index': int(chunk_index) if chunk_index is not None else -1,
                    'chunk_id': str(chunk_id) if chunk_id is not None else '',
                    'type': 'frame',
                    'filename': str(filename) if filename is not None else os.path.basename(image_path)
                }
                metadatas.append(metadata)
                
                # Create unique ID
                frame_id = f"frame_{video_id}_{frame.get('timestamp', i):.1f}s"
                ids.append(frame_id)
            
            if not image_paths:
                self.logger.warning("No valid image paths found")
                return False
                
            self.logger.info(f"Processing {len(image_paths)} valid image paths")
            
            # Add to vector database in batches
            success = vector_db.add_image_embeddings(image_paths, metadatas, ids)
            
            if success:
                self.logger.info(f"Successfully stored {len(image_paths)} image embeddings")
                return True
            else:
                self.logger.error("Failed to store image embeddings")
                return False
                
        except Exception as e:
            self.logger.error(f"Frame embedding failed: {str(e)}")
            return False


# For backward compatibility, provide direct access to the classes
__all__ = ['TextEmbedder', 'ImageEmbedder']
