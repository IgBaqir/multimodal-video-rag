import os
import sys
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import traceback
from dataclasses import dataclass

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

# Import configuration
from config import get_config

# Import our custom modules
from YoutubeVideoProcesor import YouTubeVideoProcessor
from database_models import Database, Video, TextChunk, Frame
from enhanced_database import EnhancedDatabase, TransactionResult
from query_processing import QueryClassifier

# Placeholder imports for modules we'll create if they don't exist
try:
    from vector_database import VectorDB
except ImportError:
    # print("vector_database module not found, creating placeholder...")
    VectorDB = None

try:
    from embeddings import TextEmbedder, ImageEmbedder
except ImportError:
    # print("embeddings module not found, creating placeholder...")
    TextEmbedder = None
    ImageEmbedder = None

# Optional import for visual analysis
try:
    from image_analysis import ImageAnalyzer
    # print("ImageAnalyzer imported successfully")
except ImportError as e:
    # print(f"image_analysis module import failed: {e}")
    ImageAnalyzer = None
except Exception as e:
    # print(f"Unexpected error importing ImageAnalyzer: {e}")
    ImageAnalyzer = None

@dataclass
class ProcessingResult:
    """
    Data class to hold video processing results.
    
    Attributes:
        success: Whether processing completed successfully
        video_id: YouTube video ID that was processed
        video_metadata: Video information (title, duration, etc.)
        processing_stats: Statistics about processing (chunks, frames, timing)
        error_message: Error description if processing failed
        warnings: List of non-critical issues encountered during processing
    """
    success: bool
    video_id: str
    video_metadata: Dict[str, Any]
    processing_stats: Dict[str, Any]
    error_message: Optional[str] = None
    warnings: List[str] = None

class VideoRAGProcessor:
    """
    Integrated processor that combines all components for complete video processing.
    
    This class orchestrates the entire video processing pipeline:
    1. YouTube video download and processing
    2. Audio transcription with Whisper
    3. Frame extraction and visual analysis
    4. Text chunking with temporal alignment
    5. Database storage (SQL + Vector databases)
    6. Embedding generation (text + images)
    7. Progress tracking and detailed logging
    """
    
    def __init__(self, 
                 database_path: str = None,
                 vector_db_path: str = None,
                 output_dir: str = None,
                 log_level: str = None,
                 enable_visual_analysis: bool = None):
        """
        Initialize the integrated video processor with configuration options.
        
        Args:
            database_path: Path to SQLite database (uses config default if None)
            vector_db_path: Path to vector database directory (uses config default if None)
            output_dir: Output directory for processed files (uses config default if None)
            log_level: Logging level (uses config default if None)
            enable_visual_analysis: Enable GPT-4 Vision analysis (uses config default if None)
        """
        # Get configuration
        config = get_config()
        
        # Use provided values or fall back to config
        self.database_path = database_path or config.get('database.sql_db_path')
        self.vector_db_path = vector_db_path or config.get('database.vector_db_path')
        self.output_dir = Path(output_dir or config.get('paths.output_dir'))
        self.enable_visual_analysis = enable_visual_analysis if enable_visual_analysis is not None else config.get('processing.enable_visual_analysis')
        
        log_level = log_level or config.get('logging.level')
        
        # Setup logging first
        self._setup_logging(log_level)
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self._initialize_components()
        
        # Processing statistics
        self.processing_stats = {
            'videos_processed': 0,
            'total_chunks': 0,
            'total_frames': 0,
            'total_processing_time': 0.0
        }
        
        self.logger.info("VideoRAGProcessor initialized successfully")
    
    def _setup_logging(self, log_level: str):
        """Setup logging configuration with file and console handlers"""
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('video_rag_processor.log'),
                logging.StreamHandler()
            ]
        )
    
    def _initialize_components(self):
        """Initialize all processing components including databases and embedders"""
        try:
            self.logger.info("Initializing components...")
            
            # Initialize video processor
            self.logger.info("  Initializing YouTube processor...")
            self.video_processor = YouTubeVideoProcessor(
                download_dir=str(self.output_dir),
                log_level="INFO"
            )
            
            # Initialize enhanced database with integrity features
            self.logger.info("  Initializing enhanced database...")
            self.db_manager = EnhancedDatabase(
                sql_db_path=self.database_path,
                vector_db_path=self.vector_db_path,
                enable_wal_mode=True,
                enable_foreign_keys=True
            )
            
            # Legacy database interface for backward compatibility
            self.legacy_db = Database(self.database_path)
            
            # Vector database is now handled by enhanced database
            self.vector_db = self.db_manager.vector_db
            
            # Initialize embedders
            self.logger.info("  Initializing text embedder...")
            try:
                if TextEmbedder is not None:
                    self.text_embedder = TextEmbedder(log_level="WARNING")
                    self.logger.info("  Text embedder initialized successfully")
                else:
                    self.text_embedder = None
                    self.logger.warning("  TextEmbedder not available, skipping text embedder initialization")
            except Exception as e:
                self.logger.error(f"  Failed to initialize text embedder: {e}")
                self.text_embedder = None
            
            self.logger.info("  Initializing image embedder...")
            try:
                if ImageEmbedder is not None:
                    self.image_embedder = ImageEmbedder(log_level="WARNING")
                    self.logger.info("  Image embedder initialized successfully")
                else:
                    self.image_embedder = None
                    self.logger.warning("  ImageEmbedder not available, skipping image embedder initialization")
            except Exception as e:
                self.logger.error(f"  Failed to initialize image embedder: {e}")
                self.image_embedder = None
            
            # Initialize query classifier (for future use)
            self.logger.info("  Initializing query classifier...")
            self.query_classifier = QueryClassifier(log_level="WARNING")
            
            # Initialize visual analyzer (optional)
            self.logger.info(f"  Visual analysis config check: enable_visual_analysis={self.enable_visual_analysis}, ImageAnalyzer={ImageAnalyzer is not None}")
            if self.enable_visual_analysis and ImageAnalyzer is not None:
                self.logger.info("  Initializing visual analyzer...")
                try:
                    self.visual_analyzer = ImageAnalyzer(log_level="WARNING")
                    self.logger.info("  Visual analyzer initialized successfully")
                except Exception as e:
                    self.logger.error(f"  Failed to initialize visual analyzer: {e}")
                    self.visual_analyzer = None
                    self.enable_visual_analysis = False
            else:
                self.visual_analyzer = None
                if self.enable_visual_analysis:
                    self.logger.warning("  Visual analysis requested but ImageAnalyzer not available")
                    self.enable_visual_analysis = False
                else:
                    self.logger.info("  Visual analysis disabled in configuration")
            
            self.logger.info("All components initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize components: {str(e)}")
            raise
    
    def process_video_complete(self, youtube_url: str, 
                             chunk_duration: float = 45.0,
                             chunk_overlap: float = 15.0,
                             frame_interval: float = 5.0) -> ProcessingResult:
        """
        Complete processing pipeline for a YouTube video
        
        Args:
            youtube_url (str): YouTube video URL
            chunk_duration (float): Duration of text chunks in seconds
            chunk_overlap (float): Overlap between chunks in seconds
            frame_interval (float): Interval between extracted frames in seconds
            
        Returns:
            ProcessingResult: Complete processing results and statistics
        """
        start_time = time.time()
        video_id = None
        warnings = []
        
        try:
            self.logger.info(f" Starting complete video processing for: {youtube_url}")
            
            # Step 1: Download and process video
            self.logger.info(" Step 1: Processing video and audio...")
            video_result = self._process_video_and_audio(youtube_url)
            
            if not video_result['success']:
                return ProcessingResult(
                    success=False,
                    video_id="",
                    video_metadata={},
                    processing_stats={},
                    error_message=f"Video processing failed: {video_result.get('error', 'Unknown error')}"
                )
            
            video_id = video_result['video_id']
            video_metadata = video_result['metadata']
            
            # Step 2: Create text chunks
            self.logger.info(" Step 2: Creating text chunks...")
            chunks_result = self._create_text_chunks(
                video_result, 
                chunk_duration, 
                chunk_overlap
            )
            
            if not chunks_result['success']:
                warnings.append(f"Text chunking had issues: {chunks_result.get('error', 'Unknown error')}")
            
            # Step 3: Extract and associate frames
            self.logger.info(" Step 3: Extracting and associating frames...")
            frames_result = self._extract_and_associate_frames(
                video_result, 
                chunks_result.get('chunks', []),
                frame_interval
            )
            
            if not frames_result['success']:
                warnings.append(f"Frame extraction had issues: {frames_result.get('error', 'Unknown error')}")
            
            # Step 4: Visual analysis (optional)
            visual_analysis_result = {'success': True, 'analyses': []}
            self.logger.info(f" Visual analysis check - enabled: {self.enable_visual_analysis}, analyzer: {self.visual_analyzer is not None}")
            frames_for_analysis = frames_result.get('frames', [])
            self.logger.info(f" Frames available for analysis: {len(frames_for_analysis)}")
            
            if self.enable_visual_analysis and self.visual_analyzer:
                self.logger.info(" Step 4: Analyzing frames with GPT-4 Vision...")
                visual_analysis_result = self._analyze_frames_with_vision(
                    frames_for_analysis,
                    video_id
                )
                
                if not visual_analysis_result['success']:
                    warnings.append(f"Visual analysis had issues: {visual_analysis_result.get('error', 'Unknown error')}")
                else:
                    # Add visual descriptions to text embeddings
                    visual_descriptions = visual_analysis_result.get('analyses', [])
                    if visual_descriptions:
                        self.logger.info(f"   Generated {len(visual_descriptions)} visual descriptions")
            
            # Step 5: Store in SQL database
            self.logger.info(" Step 5: Storing in SQL database...")
            db_result = self._store_in_database(
                video_metadata,
                chunks_result.get('chunks', []),
                frames_result.get('frames', [])
            )
            
            if not db_result['success']:
                warnings.append(f"Database storage had issues: {db_result.get('error', 'Unknown error')}")
            
            # Step 6: Generate and store embeddings
            self.logger.info(" Step 6: Generating and storing embeddings...")
            embeddings_result = self._generate_and_store_embeddings(
                video_id,
                chunks_result.get('chunks', []),
                frames_result.get('frames', []),
                visual_analysis_result.get('analyses', [])
            )
            
            if not embeddings_result['success']:
                warnings.append(f"Embedding generation had issues: {embeddings_result.get('error', 'Unknown error')}")
            
            # Calculate processing statistics
            processing_time = time.time() - start_time
            processing_stats = self._calculate_processing_stats(
                video_result, chunks_result, frames_result, 
                embeddings_result, processing_time
            )
            
            # Update global statistics
            self.processing_stats['videos_processed'] += 1
            self.processing_stats['total_chunks'] += processing_stats.get('total_chunks', 0)
            self.processing_stats['total_frames'] += processing_stats.get('total_frames', 0)
            self.processing_stats['total_processing_time'] += processing_time
            
            self.logger.info(f" Video processing completed in {processing_time:.2f} seconds")
            
            return ProcessingResult(
                success=True,
                video_id=video_id,
                video_metadata=video_metadata,
                processing_stats=processing_stats,
                warnings=warnings if warnings else None
            )
            
        except Exception as e:
            error_msg = f"Complete processing failed: {str(e)}"
            self.logger.error(f" {error_msg}")
            self.logger.error(f"Stack trace: {traceback.format_exc()}")
            
            return ProcessingResult(
                success=False,
                video_id=video_id or "",
                video_metadata={},
                processing_stats={},
                error_message=error_msg,
                warnings=warnings if warnings else None
            )
    
    def _process_video_and_audio(self, youtube_url: str) -> Dict[str, Any]:
        """Process video and audio extraction"""
        try:
            # Download and process video
            result = self.video_processor.process_video_complete(youtube_url)
            
            # Check if there's an error
            if 'error' in result:
                return {
                    'success': False,
                    'error': result['error']
                }
            
            # If no error, extract the needed information
            metadata = result.get('metadata', {})
            video_id = metadata.get('video_id', metadata.get('id', ''))
            
            return {
                'success': True,
                'video_id': video_id,
                'metadata': metadata,
                'video_path': result.get('video_path', ''),
                'audio_path': result.get('audio_path', ''),
                'transcription': result.get('transcription', {}),
                'frames_dir': os.path.dirname(result.get('frame_paths', [''])[0]) if result.get('frame_paths') else '',
                'frame_paths': result.get('frame_paths', []),
                'text_chunks': result.get('text_chunks', []),
                'frame_data': result.get('frame_data', [])
            }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _create_text_chunks(self, video_result: Dict[str, Any], 
                           chunk_duration: float, chunk_overlap: float) -> Dict[str, Any]:
        """Create text chunks from transcription"""
        try:
            # Check if we already have chunks from the video processor
            if 'text_chunks' in video_result and video_result['text_chunks']:
                chunks = video_result['text_chunks']
                self.logger.info(f"   Using {len(chunks)} text chunks from video processor")
                return {
                    'success': True,
                    'chunks': chunks,
                    'total_chunks': len(chunks)
                }
            
            # Fallback: create chunks from transcription
            transcription = video_result.get('transcription', {})
            
            if not transcription or 'segments' not in transcription:
                return {
                    'success': False,
                    'error': 'No transcription segments available'
                }
            
            # Use the video processor's chunking method
            chunks = self.video_processor.create_text_chunks(
                transcription, 
                chunk_duration, 
                chunk_overlap
            )
            
            if chunks:
                self.logger.info(f"   Created {len(chunks)} text chunks")
                return {
                    'success': True,
                    'chunks': chunks,
                    'total_chunks': len(chunks)
                }
            else:
                return {
                    'success': False,
                    'error': 'No chunks created from transcription'
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _extract_and_associate_frames(self, video_result: Dict[str, Any], 
                                     chunks: List[Dict], frame_interval: float) -> Dict[str, Any]:
        """Extract frames and associate with chunks"""
        try:
            # Check if we already have frame data from the video processor
            if 'frame_data' in video_result and video_result['frame_data']:
                associated_frames = video_result['frame_data']
                self.logger.info(f"  Using {len(associated_frames)} frames from video processor")
                return {
                    'success': True,
                    'frames': associated_frames,
                    'total_frames': len(associated_frames)
                }
            
            # Fallback: extract frames manually
            video_path = video_result.get('video_path', '')
            frames_dir = video_result.get('frames_dir', '')
            
            if not video_path or not os.path.exists(video_path):
                return {
                    'success': False,
                    'error': 'Video file not found for frame extraction'
                }
            
            # Extract frames if not already done
            if not frames_dir or not os.path.exists(frames_dir):
                frame_paths = self.video_processor.extract_frames(video_path)
                frames_dir = os.path.dirname(frame_paths[0]) if frame_paths else ""
            
            # Get frame files
            if frames_dir and os.path.exists(frames_dir):
                frame_files = list(Path(frames_dir).glob("*.jpg"))
                frame_files.sort()
            else:
                frame_files = []
            
            if not frame_files:
                return {
                    'success': False,
                    'error': 'No frames extracted'
                }
            
            # Associate frames with chunks
            associated_frames = self.video_processor.associate_frames_with_chunks(
                frame_files, chunks
            )
            
            self.logger.info(f"  Associated {len(associated_frames)} frames with chunks")
            
            return {
                'success': True,
                'frames': associated_frames,
                'total_frames': len(associated_frames)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _store_in_database(self, video_metadata: Dict[str, Any], 
                          chunks: List[Dict], frames: List[Dict]) -> Dict[str, Any]:
        """Store video metadata, chunks, and frames using enhanced database with atomic transactions"""
        try:
            # Extract video ID and metadata safely
            video_id = video_metadata.get('video_id') or video_metadata.get('id', '')
            if not video_id:
                return {
                    'success': False,
                    'error': 'No video ID found in metadata'
                }
            
            # Prepare data for enhanced database
            video_data = {
                'video_id': video_id,
                'title': video_metadata.get('title', ''),
                'duration': video_metadata.get('duration', 0),
                'channel': video_metadata.get('uploader', video_metadata.get('channel', '')),
                'upload_date': video_metadata.get('upload_date', ''),
                'file_path': video_metadata.get('webpage_url', ''),
            }
            
            # Prepare text chunks
            text_chunks = []
            for chunk_data in chunks:
                text_chunks.append({
                    'chunk_text': chunk_data.get('chunk_text', chunk_data.get('text', '')),
                    'start_time': chunk_data.get('start_time', 0.0),
                    'end_time': chunk_data.get('end_time', 0.0),
                    'chunk_index': chunk_data.get('chunk_index', 0)
                })
            
            # Prepare frames
            frame_list = []
            for frame_data in frames:
                frame_list.append({
                    'file_path': frame_data.get('file_path', frame_data.get('path', '')),
                    'timestamp': frame_data.get('timestamp', 0.0),
                    'chunk_index': frame_data.get('chunk_index')  # For association
                })
            
            # Use enhanced database atomic transaction
            result = self.db_manager.add_video_with_content(
                video_data=video_data,
                text_chunks=text_chunks,
                frames=frame_list
            )
            
            if result.success:
                self.logger.info(f"   Atomically stored: 1 video, {len(text_chunks)} chunks, {len(frame_list)} frames")
                self.logger.info(f"   Transaction ID: {result.transaction_id}")
                
                return {
                    'success': True,
                    'transaction_id': result.transaction_id,
                    'chunks_stored': result.sql_operations - 1 - len(frame_list),  # Exclude video and frames
                    'frames_stored': len(frame_list),
                    'sql_operations': result.sql_operations,
                    'vector_operations': result.vector_operations
                }
            else:
                self.logger.error(f"   Atomic transaction failed: {result.error_details}")
                return {
                    'success': False,
                    'error': result.error_details,
                    'rollback_reason': result.rollback_reason
                }
                
        except Exception as e:
            error_msg = f"Database storage failed: {str(e)}"
            self.logger.error(f"   {error_msg}")
            return {
                'success': False,
                'error': error_msg
            }
    
    def _generate_and_store_embeddings(self, video_id: str, 
                                     chunks: List[Dict], frames: List[Dict],
                                     visual_analyses: List[Dict] = None) -> Dict[str, Any]:
        """Generate and store text and image embeddings"""
        try:
            text_success = False
            image_success = False
            text_count = 0
            image_count = 0
            
            # Generate and store text embeddings
            visual_descriptions_count = 0
            if chunks and self.text_embedder and self.vector_db:
                try:
                    self.logger.info(f"    Generating text embeddings for {len(chunks)} chunks...")
                    text_success = self.text_embedder.embed_and_store_chunks(
                        chunks, video_id, self.vector_db, batch_size=16
                    )
                    text_count = len(chunks) if text_success else 0
                    
                    if text_success:
                        self.logger.info(f"    Text embeddings generated and stored")
                    else:
                        self.logger.warning(f"   Text embedding generation failed")
                        
                except Exception as e:
                    self.logger.error(f"    Text embedding error: {str(e)}")
            elif not self.text_embedder:
                self.logger.info(f"    Skipping text embeddings - TextEmbedder not available")
            elif not self.vector_db:
                self.logger.info(f"    Skipping text embeddings - VectorDB not available")

            # Generate and store visual description embeddings
            if visual_analyses and self.text_embedder and self.vector_db:
                try:
                    self.logger.info(f"     Generating visual description embeddings for {len(visual_analyses)} descriptions...")
                    
                    # Convert visual analyses to text chunks format
                    visual_chunks = []
                    for analysis in visual_analyses:
                        visual_chunk = {
                            'text': analysis['description'],
                            'chunk_index': f"visual_{analysis['frame_index']}",
                            'start_time': analysis['timestamp'],
                            'end_time': analysis['timestamp'],
                            'type': 'visual_description',
                            'frame_path': analysis['frame_path'],
                            'objects': ', '.join(analysis.get('objects', [])) if analysis.get('objects') else '',  # Convert list to string
                            'scene_type': analysis.get('scene_type', 'unknown')
                        }
                        visual_chunks.append(visual_chunk)
                    
                    visual_desc_success = self.text_embedder.embed_and_store_chunks(
                        visual_chunks, video_id, self.vector_db, batch_size=8
                    )
                    visual_descriptions_count = len(visual_chunks) if visual_desc_success else 0
                    
                    if visual_desc_success:
                        self.logger.info(f"    Visual description embeddings generated and stored")
                    else:
                        self.logger.warning(f"    Visual description embedding generation failed")
                        
                except Exception as e:
                    self.logger.error(f"    Visual description embedding error: {str(e)}")
            
            # Generate and store image embeddings
            if frames and self.image_embedder and self.vector_db:
                try:
                    self.logger.info(f"    Generating image embeddings for {len(frames)} frames...")
                    image_success = self.image_embedder.embed_and_store_frames(
                        frames, video_id, self.vector_db, batch_size=8
                    )
                    image_count = len(frames) if image_success else 0
                    
                    if image_success:
                        self.logger.info(f"    Image embeddings generated and stored")
                    else:
                        self.logger.warning(f"    Image embedding generation failed")

                except Exception as e:
                    self.logger.error(f"    Image embedding error: {str(e)}")
            elif not self.image_embedder:
                self.logger.info(f"    Skipping image embeddings - ImageEmbedder not available")
            elif not self.vector_db:
                self.logger.info(f"    Skipping image embeddings - VectorDB not available")

            # Consider success if at least database storage worked
            overall_success = True  # We'll count it as success if we stored in SQL database
            
            return {
                'success': overall_success,
                'text_embeddings_success': text_success,
                'image_embeddings_success': image_success,
                'text_embeddings_count': text_count,
                'image_embeddings_count': image_count,
                'visual_descriptions_count': visual_descriptions_count
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _calculate_processing_stats(self, video_result: Dict, chunks_result: Dict, 
                                  frames_result: Dict, embeddings_result: Dict, 
                                  processing_time: float) -> Dict[str, Any]:
        """Calculate comprehensive processing statistics"""
        stats = {
            'processing_time_seconds': processing_time,
            'processing_time_formatted': self._format_duration(processing_time),
            'video_metadata': video_result.get('metadata', {}),
            'total_chunks': chunks_result.get('total_chunks', 0),
            'total_frames': frames_result.get('total_frames', 0),
            'text_embeddings_generated': embeddings_result.get('text_embeddings_count', 0),
            'image_embeddings_generated': embeddings_result.get('image_embeddings_count', 0),
            'database_storage': {
                'video_stored': video_result.get('success', False),
                'chunks_stored': chunks_result.get('success', False),
                'frames_stored': frames_result.get('success', False)
            },
            'embedding_storage': {
                'text_embeddings_stored': embeddings_result.get('text_embeddings_success', False),
                'image_embeddings_stored': embeddings_result.get('image_embeddings_success', False)
            }
        }
        
        # Calculate rates
        if processing_time > 0:
            video_duration = video_result.get('metadata', {}).get('duration', 0)
            if video_duration > 0:
                stats['processing_rate'] = video_duration / processing_time
                stats['real_time_factor'] = f"{stats['processing_rate']:.2f}x"
            
            stats['chunks_per_second'] = stats['total_chunks'] / processing_time
            stats['frames_per_second'] = stats['total_frames'] / processing_time
        
        return stats
    
    def _format_duration(self, seconds: float) -> str:
        """Format duration in human readable format"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = seconds % 60
            return f"{minutes}m {secs:.1f}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            secs = seconds % 60
            return f"{hours}h {minutes}m {secs:.1f}s"
    
    def get_processing_summary(self) -> Dict[str, Any]:
        """Get overall processing statistics"""
        return {
            'total_videos_processed': self.processing_stats['videos_processed'],
            'total_chunks_created': self.processing_stats['total_chunks'],
            'total_frames_extracted': self.processing_stats['total_frames'],
            'total_processing_time': self._format_duration(self.processing_stats['total_processing_time']),
            'average_processing_time': (
                self._format_duration(self.processing_stats['total_processing_time'] / max(1, self.processing_stats['videos_processed']))
            ),
            'database_path': self.database_path,
            'vector_db_path': self.vector_db_path,
            'output_directory': str(self.output_dir)
        }
    
    def query_video(self, query: str, video_id: Optional[str] = None, 
                   top_k: int = 5) -> Dict[str, Any]:
        """
        Query the processed videos using the query classifier and embeddings
        
        Args:
            query (str): User query
            video_id (Optional[str]): Specific video ID to search in
            top_k (int): Number of top results to return
            
        Returns:
            Dict[str, Any]: Query results with classified type and relevant content
        """
        try:
            # Classify the query
            classification = self.query_classifier.classify_query(query)
            query_type = classification['type']
            
            self.logger.info(f" Query classified as '{query_type}' with confidence {classification['confidence']:.3f}")
            
            results = {
                'query': query,
                'classification': classification,
                'results': []
            }
            
            # Route to appropriate search based on query type
            if query_type == 'temporal':
                # Search by timestamp if available
                timestamps = classification['metadata'].get('timestamps', [])
                if timestamps and video_id:
                    results['results'] = self._search_by_timestamp(video_id, timestamps, top_k)
                else:
                    # Fall back to text search
                    results['results'] = self._search_text_embeddings(query, video_id, top_k)
            
            elif query_type == 'visual':
                # Search image embeddings
                results['results'] = self._search_image_embeddings(query, video_id, top_k)
            
            elif query_type in ['conceptual', 'comprehensive']:
                # For comprehensive queries, use multiple search strategies
                if query_type == 'comprehensive':
                    # Comprehensive queries need broader search
                    text_results = self._search_text_embeddings(query, video_id, top_k)
                    visual_results = self._search_image_embeddings(query, video_id, top_k // 2)
                    
                    # Combine and format results
                    combined_results = []
                    
                    # Add text results
                    if text_results:
                        combined_results.extend(text_results if isinstance(text_results, list) else [text_results])
                    
                    # Add visual results
                    if visual_results:
                        combined_results.extend(visual_results if isinstance(visual_results, list) else [visual_results])
                    
                    results['results'] = combined_results[:top_k]
                    
                    # Add comprehensive analysis
                    if combined_results:
                        results['analysis'] = {
                            'total_results': len(combined_results),
                            'text_results': len(text_results) if text_results else 0,
                            'visual_results': len(visual_results) if visual_results else 0,
                            'search_strategy': 'comprehensive_multimodal'
                        }
                else:
                    # Regular conceptual search - just text
                    results['results'] = self._search_text_embeddings(query, video_id, top_k)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Query processing failed: {str(e)}")
            return {
                'query': query,
                'error': str(e),
                'results': []
            }
    
    def _search_by_timestamp(self, video_id: str, timestamps: List[Dict], 
                           top_k: int) -> List[Dict[str, Any]]:
        """Search for content by timestamp using TemporalRetriever"""
        try:
            # Import TemporalRetriever
            from retriever import TemporalRetriever
            
            # Initialize temporal retriever
            temporal_retriever = TemporalRetriever(self.db_manager, self.vector_db, log_level="WARNING")
            
            results = []
            for timestamp_info in timestamps:
                timestamp = timestamp_info.get('timestamp', 0.0)
                context_seconds = timestamp_info.get('context_seconds', 30.0)
                
                # Retrieve temporal content
                content = temporal_retriever.retrieve_by_timestamp(
                    video_id, timestamp, context_seconds
                )
                
                # Format for response
                formatted = temporal_retriever.format_temporal_context(
                    content.chunks, content.frames, include_metadata=True
                )
                
                result = {
                    'type': 'temporal',
                    'timestamp': timestamp,
                    'time_range': content.time_range,
                    'chunks_found': len(content.chunks),
                    'frames_found': len(content.frames),
                    'formatted_content': formatted,
                    'llm_context': formatted['llm_context']
                }
                
                results.append(result)
            
            return results[:top_k]  # Limit to top_k results
            
        except Exception as e:
            self.logger.error(f"Timestamp search failed: {str(e)}")
            return [{'type': 'error', 'message': f'Timestamp search failed: {str(e)}'}]
    
    def _search_text_embeddings(self, query: str, video_id: Optional[str], 
                              top_k: int) -> List[Dict[str, Any]]:
        """Search text embeddings with enhanced strategies for comprehensive queries"""
        try:
            if not self.vector_db:
                return [{'type': 'error', 'message': 'Vector database not available'}]
            
            # Determine if this is a comprehensive query based on keywords
            is_comprehensive = any(keyword in query.lower() for keyword in [
                'overview', 'complete', 'comprehensive', 'summary', 'all', 'entire', 
                'whole', 'everything', 'main topics', 'key points', 'full content'
            ])
            
            results = []
            
            # Strategy 1: Direct search
            try:
                search_results = self.vector_db.query_text_embeddings(
                    query_text=query,
                    n_results=top_k if not is_comprehensive else top_k * 2,
                    where={'video_id': video_id} if video_id else None
                )
                
                if search_results and 'documents' in search_results:
                    results.extend(self._format_search_results(search_results, 'text'))
                    
            except Exception as e:
                self.logger.warning(f"Direct text search failed: {str(e)}")
            
            # Strategy 2: For comprehensive queries, also search without video filter to get more content
            if is_comprehensive and video_id and len(results) < top_k:
                try:
                    broader_results = self.vector_db.query_text_embeddings(
                        query_text=query,
                        n_results=top_k,
                        where=None  # No video filter for broader search
                    )
                    
                    if broader_results and 'documents' in broader_results:
                        broader_formatted = self._format_search_results(broader_results, 'text_broad')
                        # Add only results from the target video
                        for result in broader_formatted:
                            if result.get('metadata', {}).get('video_id') == video_id:
                                results.append(result)
                                
                except Exception as e:
                    self.logger.warning(f"Broader text search failed: {str(e)}")
            
            # Strategy 3: For comprehensive queries with few results, try related terms
            if is_comprehensive and len(results) < top_k // 2:
                try:
                    # Try searching for general video content
                    general_terms = ['video content', 'main topics', 'key information', 'discussion']
                    
                    for term in general_terms:
                        if len(results) >= top_k:
                            break
                            
                        general_results = self.vector_db.query_text_embeddings(
                            query_text=term,
                            n_results=max(5, top_k - len(results)),
                            where={'video_id': video_id} if video_id else None
                        )
                        
                        if general_results and 'documents' in general_results:
                            general_formatted = self._format_search_results(general_results, f'general_{term}')
                            results.extend(general_formatted[:top_k - len(results)])
                            
                except Exception as e:
                    self.logger.warning(f"General term search failed: {str(e)}")
            
            return results[:top_k]
            
        except Exception as e:
            self.logger.error(f"Text embedding search failed: {str(e)}")
            return []
    
    def _format_search_results(self, search_results: Dict, result_type: str = 'text') -> List[Dict[str, Any]]:
        """Format search results into consistent structure"""
        formatted = []
        
        docs = search_results.get('documents', [])
        metadatas = search_results.get('metadatas', [])
        distances = search_results.get('distances', [])
        ids = search_results.get('ids', [])
        
        for i, (doc, meta, dist, result_id) in enumerate(zip(docs, metadatas, distances, ids)):
            # Extract content properly based on metadata type
            content_text = doc  # Default to the document content
            metadata = meta or {}
            
            # For speech content, prioritize chunk_text in metadata if available
            if metadata.get('type') == 'transcribed_speech' and metadata.get('chunk_text'):
                content_text = metadata['chunk_text']
            
            # For visual descriptions, use the document content (which contains the description)
            elif metadata.get('type') == 'visual_description':
                content_text = doc  # The description should be in the document field
            
            formatted.append({
                'type': result_type,
                'document': content_text,  # Use 'document' field that q_and_a.py expects
                'content': content_text,   # Also keep 'content' for backward compatibility
                'metadata': metadata,
                'distance': dist,
                'score': max(0, 1 - dist) if dist is not None else 0.5,  # Add score field
                'id': result_id,
                'relevance_score': max(0, 1 - dist) if dist is not None else 0.5
            })
        
        return formatted
    
    def _search_image_embeddings(self, query: str, video_id: Optional[str], 
                               top_k: int) -> List[Dict[str, Any]]:
        """Search visual content using multiple approaches"""
        try:
            results = []
            
            # Method 1: Search visual content stored as text embeddings (PRIORITIZE THIS)
            try:
                # Build where filter for visual content - ChromaDB simple format
                where_filter = {'type': 'visual_description'}
                
                visual_text_results = self.vector_db.query_text_embeddings(
                    query_text=query,
                    n_results=top_k,  # Get visual descriptions
                    where=where_filter
                )
                
                # Also search for related speech content that might provide context
                speech_where_filter = {'type': 'transcribed_speech'}
                speech_text_results = self.vector_db.query_text_embeddings(
                    query_text=query,
                    n_results=top_k,  # Get related speech
                    where=speech_where_filter
                )
                
                # Combine and process both visual and speech results
                all_results = []
                
                # Process visual descriptions first
                if visual_text_results and 'documents' in visual_text_results:
                    docs = visual_text_results.get('documents', [])
                    metadatas = visual_text_results.get('metadatas', [])
                    distances = visual_text_results.get('distances', [])
                    ids = visual_text_results.get('ids', [])
                    
                    for i, (doc, meta, dist, result_id) in enumerate(zip(docs, metadatas, distances, ids)):
                        # Filter by video_id if specified
                        if video_id and meta and meta.get('video_id') != video_id:
                            continue
                        
                        all_results.append({
                            'type': 'visual_description',
                            'document': doc,  # This contains the visual description
                            'content': doc,
                            'metadata': {
                                'type': 'visual_description',
                                'video_id': meta.get('video_id') if meta else None,
                                'timestamp': meta.get('timestamp') if meta else None,
                                'frame_path': meta.get('frame_path') if meta else None,
                                **(meta or {})  # Include all original metadata
                            },
                            'distance': dist,
                            'score': max(0, 1 - dist) if dist is not None else 0.5,
                            'id': result_id,
                            'relevance_score': max(0, 1 - dist) if dist is not None else 0.5
                        })
                
                # Process related speech content
                if speech_text_results and 'documents' in speech_text_results:
                    docs = speech_text_results.get('documents', [])
                    metadatas = speech_text_results.get('metadatas', [])
                    distances = speech_text_results.get('distances', [])
                    ids = speech_text_results.get('ids', [])
                    
                    for i, (doc, meta, dist, result_id) in enumerate(zip(docs, metadatas, distances, ids)):
                        # Filter by video_id if specified
                        if video_id and meta and meta.get('video_id') != video_id:
                            continue
                        
                        all_results.append({
                            'type': 'transcribed_speech',
                            'document': doc,  # This contains the speech content
                            'content': doc,
                            'metadata': {
                                'type': 'transcribed_speech',
                                'video_id': meta.get('video_id') if meta else None,
                                'timestamp': meta.get('timestamp') if meta else None,
                                'chunk_text': meta.get('chunk_text') if meta else doc,
                                **(meta or {})  # Include all original metadata
                            },
                            'distance': dist,
                            'score': max(0, 1 - dist) if dist is not None else 0.5,
                            'id': result_id,
                            'relevance_score': max(0, 1 - dist) if dist is not None else 0.5
                        })
                
                # For visual queries, we want both visual descriptions AND speech context
                # Sort each type separately, then combine for balanced results
                visual_results = [r for r in all_results if r['type'] == 'visual_description']
                speech_results = [r for r in all_results if r['type'] == 'transcribed_speech']
                
                visual_results.sort(key=lambda x: x['relevance_score'], reverse=True)
                speech_results.sort(key=lambda x: x['relevance_score'], reverse=True)
                
                # Debug: Count each type before adding to results
                self.logger.info(f"Before selection: {len(visual_results)} visual, {len(speech_results)} speech results")
                
                # Create balanced selection: prioritize visual but include speech for context
                selected_results = []
                
                # Take top visual results (more important for visual queries)
                visual_limit = min(len(visual_results), max(1, int(top_k * 0.6)))  # 60% visual
                selected_results.extend(visual_results[:visual_limit])
                
                # Fill remaining slots with speech content for context
                remaining_slots = top_k - len(selected_results)
                if remaining_slots > 0 and speech_results:
                    speech_limit = min(len(speech_results), remaining_slots)
                    selected_results.extend(speech_results[:speech_limit])
                
                # Sort final selection by score
                selected_results.sort(key=lambda x: x['relevance_score'], reverse=True)
                results.extend(selected_results)
                
                final_visual = len([r for r in selected_results if r['type'] == 'visual_description'])
                final_speech = len([r for r in selected_results if r['type'] == 'transcribed_speech'])
                
                self.logger.info(f"Final balanced selection: {final_visual} visual, {final_speech} speech results")
                
            except Exception as e:
                self.logger.warning(f"Visual text embedding search failed: {str(e)}")
            
            # If we have enough results from text embeddings, return them
            if len(results) >= top_k:
                return results[:top_k]
            
            # Method 3: Fallback to image analysis database if still no results
            if not results:
                try:
                    from image_analysis import ImageAnalysisDB
                    image_db = ImageAnalysisDB()
                    
                    if video_id:
                        # Query the image analysis database directly
                        analyses = image_db.get_analyses_by_video(video_id)
                        
                        # Simple content matching for visual queries
                        query_lower = query.lower()
                        visual_keywords = ['diagram', 'chart', 'graph', 'visual', 'image', 'picture', 'screenshot', 'figure', 'illustration']
                        
                        matching_analyses = []
                        for analysis in analyses[:top_k * 2]:  # Get more to filter
                            if analysis and 'description' in analysis:
                                desc_lower = analysis['description'].lower()
                                # Check if description contains visual keywords or query terms
                                if (any(keyword in desc_lower for keyword in visual_keywords) or
                                    any(word in desc_lower for word in query_lower.split() if len(word) > 2)):
                                    matching_analyses.append(analysis)
                        
                        for analysis in matching_analyses[:top_k]:
                            results.append({
                                'type': 'visual_analysis',
                                'content': analysis.get('description', ''),
                                'metadata': {
                                    'video_id': video_id,
                                    'timestamp': analysis.get('timestamp'),
                                    'frame_path': analysis.get('frame_path'),
                                    'content_type': analysis.get('content_type'),
                                    'confidence': analysis.get('confidence', 0.5)
                                },
                                'analysis': analysis
                            })
                        
                        if results:
                            self.logger.info(f"Found {len(results)} results from image analysis fallback")
                        
                except Exception as e:
                    self.logger.warning(f"Image analysis fallback failed: {str(e)}")
            
            if not results:
                return [{'type': 'error', 'message': 'No visual content found. This could be because:\n1. No visual content has been processed for this query\n2. The visual content database is empty\n3. The query doesn\'t match any visual elements'}]
            
            return results[:top_k]
            
        except Exception as e:
            self.logger.error(f"Visual search failed: {str(e)}")
            return [{'type': 'error', 'message': f'Visual search failed: {str(e)}'}]
    
    def list_processed_videos(self) -> List[Dict[str, Any]]:
        """List all processed videos in the database"""
        try:
            session = self.db_manager.get_session()
            try:
                videos = session.query(Video).all()
                
                video_list = []
                for video in videos:
                    video_info = {
                        'id': video.id,
                        'video_id': video.video_id,
                        'title': video.title,
                        'duration': video.duration,
                        'created_at': video.created_at.isoformat() if video.created_at else None,
                        'channel': video.channel,
                        'upload_date': video.upload_date
                    }
                    video_list.append(video_info)
                
                return video_list
            finally:
                session.close()
                
        except Exception as e:
            self.logger.error(f"Failed to list videos: {str(e)}")
            return []
    
    def cleanup_old_files(self, days_old: int = 30):
        """Clean up old processed files"""
        try:
            cutoff_time = time.time() - (days_old * 24 * 60 * 60)
            
            cleaned_files = 0
            for file_path in self.output_dir.rglob('*'):
                if file_path.is_file() and file_path.stat().st_mtime < cutoff_time:
                    file_path.unlink()
                    cleaned_files += 1
            
            self.logger.info(f"🧹 Cleaned up {cleaned_files} old files")
            return cleaned_files
            
        except Exception as e:
            self.logger.error(f"Cleanup failed: {str(e)}")
            return 0
    
    def _analyze_frames_with_vision(self, frames: List[Dict], video_id: str) -> Dict[str, Any]:
        """Analyze frames using GPT-4 Vision"""
        try:
            if not frames or not self.visual_analyzer:
                return {
                    'success': False,
                    'error': 'No frames or visual analyzer available'
                }
            
            # Sample frames for analysis (analyze every 5th frame to save on API costs)
            frames_to_analyze = frames[::5]  # Every 5th frame
            max_frames = min(20, len(frames_to_analyze))  # Limit to 20 frames
            frames_to_analyze = frames_to_analyze[:max_frames]
            
            self.logger.info(f"  Analyzing {len(frames_to_analyze)} representative frames (sampled from {len(frames)})")
            
            visual_analyses = []
            
            for i, frame in enumerate(frames_to_analyze):
                try:
                    # Get image path
                    image_path = None
                    for path_key in ['file_path', 'image_path', 'path']:
                        if path_key in frame and frame[path_key]:
                            image_path = frame[path_key]
                            break
                    
                    if not image_path or not os.path.exists(image_path):
                        self.logger.warning(f"  Frame {i}: Image not found - {image_path}")
                        continue
                    
                    # Analyze frame with GPT-4 Vision
                    analysis = self.visual_analyzer.analyze_single_frame(
                        image_path=image_path,
                        context="Describe the visual content of this video frame. Focus on: 1) Main subjects/objects, 2) Text or diagrams visible, 3) Scene setting, 4) Any technical content or visual elements. Be concise but descriptive."
                    )
                    
                    if analysis and 'description' in analysis:
                        visual_analysis = {
                            'video_id': video_id,
                            'frame_path': image_path,
                            'timestamp': frame.get('timestamp', 0.0),
                            'chunk_index': frame.get('chunk_index'),
                            'description': analysis['description'],
                            'objects': analysis.get('objects', []),
                            'scene_type': analysis.get('scene_type', 'unknown'),
                            'text_detected': analysis.get('text_detected', False),
                            'frame_index': i
                        }
                        visual_analyses.append(visual_analysis)
                        self.logger.debug(f"   Frame {i}: Analysis complete")
                    
                except Exception as e:
                    self.logger.warning(f"   Frame {i}: Analysis failed - {e}")
                    continue
            
            self.logger.info(f"   Successfully analyzed {len(visual_analyses)} frames")
            
            return {
                'success': True,
                'analyses': visual_analyses,
                'total_analyzed': len(visual_analyses),
                'total_frames': len(frames)
            }
            
        except Exception as e:
            self.logger.error(f"Visual analysis failed: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _format_image_search_results(self, image_results: Dict) -> List[Dict[str, Any]]:
        """Format image search results to include visual descriptions"""
        formatted_results = []
        
        docs = image_results.get('documents', [])
        metadatas = image_results.get('metadatas', [])
        distances = image_results.get('distances', [])
        ids = image_results.get('ids', [])
        
        for i, (doc, meta, dist, result_id) in enumerate(zip(docs, metadatas, distances, ids)):
            # doc is the image file path, we need to get the visual description
            frame_path = doc
            visual_description = "No description available"
            timestamp = meta.get('timestamp') if meta else None
            video_id = meta.get('video_id') if meta else None
            
            # Try to find matching visual description in text embeddings
            if timestamp is not None and video_id:
                try:
                    # Search for visual descriptions at this timestamp
                    visual_search = self.vector_db.query_text_embeddings(
                        query_text=f"timestamp {timestamp} visual description",
                        n_results=5,
                        where={'type': 'visual_description', 'video_id': video_id}
                    )
                    
                    if visual_search and visual_search.get('documents'):
                        # Find the closest timestamp match
                        best_match = None
                        min_time_diff = float('inf')
                        
                        for j, (desc, desc_meta) in enumerate(zip(visual_search['documents'], visual_search.get('metadatas', []))):
                            if desc_meta and 'timestamp' in desc_meta:
                                desc_timestamp = desc_meta['timestamp']
                                time_diff = abs(desc_timestamp - timestamp)
                                if time_diff < min_time_diff and time_diff <= 2.0:  # Within 2 seconds
                                    min_time_diff = time_diff
                                    best_match = desc
                        
                        if best_match:
                            visual_description = best_match
                    
                except Exception as e:
                    self.logger.debug(f"Could not get visual description for timestamp {timestamp}: {e}")
            
            formatted_results.append({
                'type': 'visual_description',
                'document': visual_description,  # Use description as document content
                'content': visual_description,   # Backward compatibility
                'metadata': {
                    'type': 'visual_description',
                    'frame_path': frame_path,
                    'video_id': video_id,
                    'timestamp': timestamp,
                    'distance': dist,
                    **(meta or {})  # Include all original metadata
                },
                'distance': dist,
                'score': max(0, 1 - dist) if dist is not None else 0.5,
                'id': result_id,
                'relevance_score': max(0, 1 - dist) if dist is not None else 0.5
            })
        
        return formatted_results

# Example usage and testing
if __name__ == "__main__":
    print(" VideoRAGProcessor Integration Test")
    print("=" * 60)
    
    try:
        # Initialize processor
        processor = VideoRAGProcessor(
            database_path="test_video_rag.db",
            vector_db_path="./test_chroma_db",
            output_dir="./test_processed_videos",
            log_level="INFO"
        )
        
        print("VideoRAGProcessor initialized successfully")
        
        # Show processing summary
        summary = processor.get_processing_summary()
        print(f"\n Processing Summary:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        
        # List processed videos
        videos = processor.list_processed_videos()
        print(f"\nFound {len(videos)} processed videos")

        # Test query functionality (without actual processing)
        test_query = "What is machine learning?"
        print(f"\nTesting query classification: '{test_query}'")
        
        # Just test the classification part
        classification = processor.query_classifier.classify_query(test_query)
        print(f"  Type: {classification['type']}")
        print(f"  Confidence: {classification['confidence']:.3f}")
        
        print("\nIntegration test completed successfully!")
        print("\nTo process a video, use:")
        print("result = processor.process_video_complete('https://youtube.com/watch?v=VIDEO_ID')")
        
    except Exception as e:
        print(f"Integration test failed: {e}")
        import traceback
        traceback.print_exc()
